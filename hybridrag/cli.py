"""Command line for the hybrid engine (called from rag.py)."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX = os.environ.get("RAG_INDEX", str(ROOT / "index-rfc"))
RESULTS = ROOT / "evals" / "results"


def _searcher(index, rerank=True):
    from .search import Embedder, HybridSearcher, Reranker
    from .store import Store

    return HybridSearcher(Store(index), Embedder(), Reranker() if rerank else None)


def cmd_build(a):
    from .corpus_rfc import iter_corpus
    from .search import Embedder
    from .store import Store

    corpus = Path(a.corpus)
    stats = Store(a.index).build(iter_corpus(corpus / "rfc", corpus / "rfc-index.xml", limit=a.limit), Embedder())
    print(json.dumps(stats, indent=2))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "build-stats.json").write_text(json.dumps(stats, indent=2) + "\n")


def cmd_search(a):
    from .filters import parse_question

    s = _searcher(a.index, rerank=a.mode == "hybrid+rerank")
    filt, cleaned = parse_question(a.question)
    print(f"Filters: {filt.describe()}")
    hits, timing = s.search(cleaned or a.question, filt, k=a.k, mode=a.mode)
    for h in hits:
        score = f"{h.rerank:6.2f}" if h.rerank is not None else f"{h.fused:.4f}"
        print(f"  {score}  {h.cite()}  ({h.doc_type}, {h.year})  kw#{h.keyword_rank} meaning#{h.meaning_rank}")
        print(f"          {h.text[:160]}")
    print("  " + ", ".join(f"{k} {v:.0f}" for k, v in timing.items()))


def cmd_answer(a):
    from .answer import answer
    from .search import HybridSearcher

    s = _searcher(a.index)
    r = answer(s, a.question, backend=a.backend)
    print(f"Filters: {r['filters']}")
    for h in r["hits"]:
        print(f"  {h.rerank:6.2f}  {h.cite()}")
    if r["gated"]:
        print(f"Gate: {r['gated']}")
    print("\n" + r["answer"])


def cmd_find(a):
    from .filters import Filter
    from .store import Store

    f = Filter(doc_types={t.upper() for t in a.type}, year_from=a.year_from, year_to=a.year_to,
               month=a.month, author=a.author, wg=a.wg, current_only=a.current)
    st = Store(a.index)
    where, args = f.to_sql("d")
    total = st.count_docs(where, args)
    print(f"{total} documents match ({f.describe()})")
    for d in st.find_docs(where, args, limit=a.limit):
        print(f"  {d['doc_id']:8} {d['year']}-{(d['month'] or 0):02d}  {d['doc_type']:20} {d['title'][:70]}")


def cmd_eval(a):
    from .evaluate import load, run_retrieval, run_traps

    s = _searcher(a.index)
    s.search("warm up the models", k=1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    items = load(ROOT / "evals" / "questions.jsonl")
    stamp = time.strftime("%Y-%m-%d")
    out = {"date": stamp, "backend": a.backend, "index": s.store.stats()}
    if not a.skip_retrieval:
        out["retrieval"] = run_retrieval(s, items)
        print(json.dumps(out["retrieval"], indent=2))
    save = RESULTS / f"trap-test-{a.backend}-{stamp}.jsonl"
    summary = run_traps(s, items, backend=a.backend, save_path=save)
    rows = summary.pop("rows")
    out["trap_test"] = summary
    out["trap_test"]["median_seconds_per_answer"] = sorted(r["seconds"] for r in rows)[len(rows) // 2]
    print(json.dumps(out["trap_test"], indent=2))
    (RESULTS / f"summary-{a.backend}-{stamp}.json").write_text(json.dumps(out, indent=2) + "\n")


def main(argv):
    p = argparse.ArgumentParser(prog="rag.py")
    p.add_argument("--index", default=DEFAULT_INDEX)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-rfc")
    b.add_argument("corpus", help="folder with rfc/ (the .txt files) and rfc-index.xml")
    b.add_argument("--limit", type=int)
    b.set_defaults(fn=cmd_build)

    s = sub.add_parser("search")
    s.add_argument("question")
    s.add_argument("--mode", default="hybrid+rerank", choices=["hybrid+rerank", "hybrid", "keyword", "meaning"])
    s.add_argument("-k", type=int, default=5)
    s.set_defaults(fn=cmd_search)

    an = sub.add_parser("answer")
    an.add_argument("question")
    an.add_argument("--backend", default="ollama", choices=["ollama", "api"])
    an.set_defaults(fn=cmd_answer)

    f = sub.add_parser("find")
    f.add_argument("--type", action="append", default=[])
    f.add_argument("--from", dest="year_from", type=int)
    f.add_argument("--to", dest="year_to", type=int)
    f.add_argument("--month", type=int)
    f.add_argument("--author")
    f.add_argument("--wg")
    f.add_argument("--current", action="store_true")
    f.add_argument("--limit", type=int, default=25)
    f.set_defaults(fn=cmd_find)

    e = sub.add_parser("eval")
    e.add_argument("--backend", default="ollama", choices=["ollama", "api"])
    e.add_argument("--skip-retrieval", action="store_true")
    e.set_defaults(fn=cmd_eval)

    # global --index may also come after the sub-command
    for sp in (b, s, an, f, e):
        sp.add_argument("--index", default=argparse.SUPPRESS)
    a = p.parse_args(argv)
    a.fn(a)
    return 0
