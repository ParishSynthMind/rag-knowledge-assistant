"""The knowledge-base store.

One SQLite file holds:
    docs        one row per document, with its metadata (type, date, authors, working group...)
    chunks      the searchable pieces of each document, with the section they came from
    chunks_fts  a full-text keyword index over the chunks (SQLite FTS5, BM25 ranking)

A NumPy file holds one meaning vector (embedding) per chunk, row i = chunk id i + 1.
Everything is local files: no database server, no vector-database account.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (
    doc_id TEXT PRIMARY KEY,
    title TEXT, doc_type TEXT, year INTEGER, month INTEGER,
    authors TEXT, wg TEXT, area TEXT, stream TEXT, pages INTEGER,
    obsoletes TEXT, obsoleted_by TEXT, updates TEXT, updated_by TEXT,
    source TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES docs(doc_id),
    section TEXT, text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS docs_type_year ON docs(doc_type, year);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title, section, text, content='', tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""

DOC_FIELDS = ["doc_id", "title", "doc_type", "year", "month", "authors", "wg", "area", "stream",
              "pages", "obsoletes", "obsoleted_by", "updates", "updated_by", "source"]


class Store:
    def __init__(self, index_dir: str | Path):
        self.dir = Path(index_dir)
        self.db_path = self.dir / "kb.sqlite"
        self.vec_path = self.dir / "vectors.npy"
        self._db = None
        self._vecs = None

    @property
    def db(self) -> sqlite3.Connection:
        if self._db is None:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.db_path)
            self._db.row_factory = sqlite3.Row
        return self._db

    @property
    def vectors(self) -> np.ndarray:
        if self._vecs is None:
            # stored as float16 on disk (half the size), searched as float32
            self._vecs = np.load(self.vec_path).astype(np.float32)
        return self._vecs

    # ---------- building ----------

    def build(self, documents, embedder, batch_size: int = 512, log=print) -> dict:
        """documents: iterable of (doc_meta: dict, chunks: list[{"section", "text"}])."""
        if self.db_path.exists():
            self.db_path.unlink()
        self._db = None
        db = self.db
        db.executescript(SCHEMA)
        t0 = time.time()
        n_docs = n_chunks = 0
        pending_texts: list[str] = []
        vec_parts: list[np.ndarray] = []

        def flush():
            if pending_texts:
                vec_parts.append(embedder.encode(pending_texts).astype(np.float16))
                pending_texts.clear()

        for meta, chunks in documents:
            row = {k: meta.get(k) for k in DOC_FIELDS}
            for k in ("authors", "obsoletes", "obsoleted_by", "updates", "updated_by"):
                if isinstance(row[k], (list, tuple)):
                    row[k] = ", ".join(row[k])
            db.execute(f"INSERT INTO docs ({','.join(DOC_FIELDS)}) VALUES ({','.join('?' * len(DOC_FIELDS))})",
                       [row[k] for k in DOC_FIELDS])
            for ch in chunks:
                n_chunks += 1
                db.execute("INSERT INTO chunks (id, doc_id, section, text) VALUES (?,?,?,?)",
                           (n_chunks, row["doc_id"], ch["section"], ch["text"]))
                db.execute("INSERT INTO chunks_fts (rowid, title, section, text) VALUES (?,?,?,?)",
                           (n_chunks, row["title"] or "", ch["section"] or "", ch["text"]))
                # the meaning vector sees the title and section too, so a bare paragraph keeps its context
                pending_texts.append(f"{row['title']}. {ch['section']}. {ch['text']}")
                if len(pending_texts) >= batch_size:
                    flush()
            n_docs += 1
            if n_docs % 500 == 0:
                db.commit()
                log(f"  {n_docs} documents, {n_chunks} chunks, {time.time() - t0:.0f}s")
        flush()
        db.commit()
        vecs = np.concatenate(vec_parts) if vec_parts else np.zeros((0, embedder.dim), np.float16)
        np.save(self.vec_path, vecs)
        self._vecs = None
        stats = {"documents": n_docs, "chunks": n_chunks, "index_seconds": round(time.time() - t0, 1),
                 "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "embedding_model": embedder.name}
        db.execute("INSERT OR REPLACE INTO meta VALUES ('stats', ?)", (json.dumps(stats),))
        db.commit()
        return stats

    # ---------- reading ----------

    def stats(self) -> dict:
        row = self.db.execute("SELECT value FROM meta WHERE key='stats'").fetchone()
        return json.loads(row[0]) if row else {}

    def chunk(self, chunk_id: int) -> dict:
        r = self.db.execute(
            "SELECT c.id, c.doc_id, c.section, c.text, d.title, d.doc_type, d.year, d.month, d.authors "
            "FROM chunks c JOIN docs d ON d.doc_id = c.doc_id WHERE c.id = ?", (chunk_id,)).fetchone()
        return dict(r) if r else {}

    def doc(self, doc_id: str) -> dict:
        r = self.db.execute("SELECT * FROM docs WHERE doc_id = ?", (doc_id,)).fetchone()
        return dict(r) if r else {}

    def allowed_chunk_ids(self, where: str, args: list) -> np.ndarray:
        rows = self.db.execute(
            f"SELECT c.id FROM chunks c JOIN docs d ON d.doc_id = c.doc_id WHERE {where}", args).fetchall()
        return np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))

    def find_docs(self, where: str, args: list, limit: int = 50) -> list[dict]:
        """Exact metadata lookup: the 'database' half of the build. No search, no AI."""
        rows = self.db.execute(
            f"SELECT * FROM docs d WHERE {where} ORDER BY d.year, CAST(substr(d.doc_id, 4) AS INTEGER) LIMIT ?",
            args + [limit]).fetchall()
        return [dict(r) for r in rows]

    def count_docs(self, where: str, args: list) -> int:
        return self.db.execute(f"SELECT count(*) FROM docs d WHERE {where}", args).fetchone()[0]
