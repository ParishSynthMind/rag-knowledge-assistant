"""Hybrid search: keyword (BM25) + meaning (embeddings), fused, filtered, then re-ranked.

    keyword search   finds the exact words: names, numbers, error codes, field names
    meaning search   finds the same idea in different words
    fusion           Reciprocal Rank Fusion: each list votes 1 / (60 + rank); no score tuning needed
    filters          applied inside BOTH searches (SQL), so nothing outside the filter can sneak in
    re-rank          a cross-encoder reads the question and each candidate together and re-orders them
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np

from .filters import Filter
from .store import Store

RRF_K = 60
STOPWORDS = set("""a an and are as at be by can do does for from has have how i in is it its me of on or
that the this to was what when where which who why will with does did should would could about into
there their they them than then so if not no yes you your we our tell explain describe""".split())


class Embedder:
    """Local sentence-transformers model. Free, runs on this machine, no account."""

    def __init__(self, name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        import torch

        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.name = name
        self.model = SentenceTransformer(name, device=device)
        if device != "cpu":
            self.model.half()  # half precision on the GPU: ~2.5x faster, vectors agree with full precision to 0.9995 cosine
        dim_fn = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = dim_fn()

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=256, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True)


class Reranker:
    """Local cross-encoder: scores (question, passage) pairs together. Higher = more relevant."""

    def __init__(self, name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.name = name
        self.model = CrossEncoder(name)

    def score(self, question: str, passages: list[str]) -> np.ndarray:
        return np.asarray(self.model.predict([(question, p) for p in passages], show_progress_bar=False))


@dataclass
class Hit:
    chunk_id: int
    doc_id: str
    title: str
    section: str
    text: str
    doc_type: str
    year: int | None
    keyword_rank: int | None = None
    meaning_rank: int | None = None
    fused: float = 0.0
    rerank: float | None = None

    def cite(self) -> str:
        return f"{self.doc_id.replace('RFC', 'RFC ')} § {self.section}"


def fts_query(text: str) -> str:
    toks = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", text)]
    toks = [t for t in toks if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(toks))


def diversify(hits: list[Hit], k: int, per_doc: int) -> list[Hit]:
    """Keep the ranked order, but no more than per_doc passages from any one document.
    If that leaves fewer than k (a filter narrowed the search to one or two documents), the
    remaining slots are filled with the next-best passages, so the AI never gets less context."""
    out, seen, spare = [], {}, []
    for h in hits:
        if seen.get(h.doc_id, 0) < per_doc:
            out.append(h)
            seen[h.doc_id] = seen.get(h.doc_id, 0) + 1
        else:
            spare.append(h)
        if len(out) == k:
            return out
    out += spare[: k - len(out)]
    order = {id(h): i for i, h in enumerate(hits)}
    return sorted(out, key=lambda h: order[id(h)])


class HybridSearcher:
    def __init__(self, store: Store, embedder=None, reranker=None):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker

    def keyword(self, query: str, filt: Filter, n: int = 50) -> list[int]:
        q = fts_query(query)
        if not q:
            return []
        where, args = filt.to_sql("d")
        if filt.is_empty():
            sql = ("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? "
                   "ORDER BY bm25(chunks_fts, 2.0, 1.5, 1.0) LIMIT ?")
            rows = self.store.db.execute(sql, [q, n]).fetchall()
        else:
            sql = ("SELECT f.rowid FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
                   f"JOIN docs d ON d.doc_id = c.doc_id WHERE chunks_fts MATCH ? AND {where} "
                   "ORDER BY bm25(chunks_fts, 2.0, 1.5, 1.0) LIMIT ?")
            rows = self.store.db.execute(sql, [q] + args + [n]).fetchall()
        return [r[0] for r in rows]

    def meaning(self, query: str, filt: Filter, n: int = 50) -> list[int]:
        qv = self.embedder.encode([query])[0].astype(np.float32)
        vecs = self.store.vectors
        if filt.is_empty():
            scores = vecs @ qv
            ids = np.arange(1, len(vecs) + 1)
        else:
            ids = self.store.allowed_chunk_ids(*filt.to_sql("d"))
            if len(ids) == 0:
                return []
            scores = vecs[ids - 1] @ qv
        top = np.argpartition(-scores, min(n, len(scores) - 1))[:n]
        top = top[np.argsort(-scores[top])]
        return [int(ids[i]) for i in top]

    def search(self, query: str, filt: Filter | None = None, k: int = 5, mode: str = "hybrid+rerank",
               candidates: int = 40, per_doc: int = 2) -> tuple[list[Hit], dict]:
        """mode: 'keyword', 'meaning', 'hybrid' or 'hybrid+rerank'.
        per_doc: at most this many passages from one document in the final k, so one long document
        cannot crowd out the others (the AI still gets its two best passages)."""
        filt = filt or Filter()
        timing = {}
        t = time.perf_counter()
        kw = self.keyword(query, filt) if mode != "meaning" else []
        timing["keyword_ms"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        mn = self.meaning(query, filt) if mode != "keyword" else []
        timing["meaning_ms"] = (time.perf_counter() - t) * 1000

        fused: dict[int, float] = {}
        ranks: dict[int, list] = {}
        for lst, slot in ((kw, 0), (mn, 1)):
            for r, cid in enumerate(lst):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r + 1)
                ranks.setdefault(cid, [None, None])[slot] = r + 1
        order = sorted(fused, key=fused.get, reverse=True)

        hits = []
        for cid in order[: (candidates if mode == "hybrid+rerank" else max(candidates, k))]:
            c = self.store.chunk(cid)
            hits.append(Hit(cid, c["doc_id"], c["title"], c["section"], c["text"], c["doc_type"], c["year"],
                            ranks[cid][0], ranks[cid][1], fused[cid]))

        t = time.perf_counter()
        if mode == "hybrid+rerank" and hits and self.reranker is not None:
            scores = self.reranker.score(query, [f"{h.title}. {h.section}. {h.text}" for h in hits])
            for h, s in zip(hits, scores):
                h.rerank = float(s)
            hits.sort(key=lambda h: h.rerank, reverse=True)
        timing["rerank_ms"] = (time.perf_counter() - t) * 1000
        return diversify(hits, k, per_doc), timing
