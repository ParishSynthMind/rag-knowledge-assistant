"""Record real search traces from the full index (used for the README examples and the demo video).

Every number in the output comes from the live index: document and chunk counts, real file
names, the keyword and meaning ranks of each result, the re-rank order, the gate decisions
and an exact metadata lookup. Nothing is typed in by hand.

Run: python evals/demo_trace.py [--index DIR]  ->  evals/results/demo-trace.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hybridrag.answer import answer  # noqa: E402
from hybridrag.cli import DEFAULT_INDEX, _searcher  # noqa: E402
from hybridrag.filters import Filter, parse_question  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--index", default=DEFAULT_INDEX)
a = ap.parse_args()
s = _searcher(a.index)
db = s.store.db
s.search("warm up", k=1)

out = {"stats": s.store.stats()}
out["sources_meta"] = [{"file": r[0], "type": r[1].title(), "year": r[2]} for r in
                       db.execute("SELECT source, doc_type, year FROM docs ORDER BY random() LIMIT 400")]
out["doc_types"] = dict(db.execute("SELECT doc_type, count(*) FROM docs GROUP BY doc_type ORDER BY 2 DESC"))
out["years"] = list(db.execute("SELECT min(year), max(year) FROM docs").fetchone())


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def chips(f):
    c = [f"type: {t.title()}" for t in sorted(f.doc_types)]
    if f.month:
        c.append(f"month: {MONTHS[f.month - 1]}")
    if f.year_from is not None or f.year_to is not None:
        c.append(f"year: {f.year_from}" if f.year_from == f.year_to else f"years: {f.year_from or '...'} to {f.year_to or '...'}")
    if f.wg:
        c.append(f"working group: {f.wg}")
    return c


def trace(q, mode_compare=True):
    filt, cleaned = parse_question(q)
    t = time.perf_counter()
    hits, timing = s.search(cleaned or q, filt, k=5)
    row = {"q": q, "filters": filt.describe(), "chips": chips(filt),
           "filter_count": s.store.count_docs(*filt.to_sql("d")) if not filt.is_empty() else None, "ms": round((time.perf_counter() - t) * 1000),
           "timing": {k: round(v) for k, v in timing.items()},
           "hits": [{"chunk": h.chunk_id, "cite": h.cite(), "title": h.title, "type": h.doc_type, "year": h.year,
                     "kw_rank": h.keyword_rank, "meaning_rank": h.meaning_rank, "rerank": round(h.rerank, 2),
                     "text": h.text[:220]} for h in hits]}
    hy, _ = s.search(cleaned or q, filt, k=40, mode="hybrid", per_doc=99)
    row["hybrid_order"] = [h.chunk_id for h in hy]
    row["hybrid_order_cites"] = [h.cite() for h in hy]
    if mode_compare:
        for m in ("keyword", "meaning"):
            hh, _ = s.search(cleaned or q, filt, k=5, mode=m)
            row[f"{m}_only"] = [h.cite() for h in hh]
        hh, _ = s.search(q, None, k=5, mode="meaning")
        row["old_build_meaning_no_filters"] = [f"{h.cite()} ({h.doc_type}, {h.year})" for h in hh]
    return row


out["traces"] = [trace(q) for q in [
    "Which response header field does HTTP Strict Transport Security use?",  # keyword finds what meaning misses
    "Which Internet Standard published in June 2022 covers HTTP caching?",  # filters
    "What is the ICMP echo message used for?",  # re-rank lifts the right passage from #9 to #1
    "Which HTTP status code means Unavailable For Legal Reasons?",
    "Best Current Practice documents from 2014 about pervasive monitoring",
]]

f = Filter(doc_types={"PROPOSED STANDARD"}, year_from=2022, year_to=2022, wg="httpbis")
out["exact_lookup"] = {"filter": f.describe(), "count": s.store.count_docs(*f.to_sql("d")),
                       "docs": [{k: d[k] for k in ("doc_id", "title", "doc_type", "year", "month")}
                                for d in s.store.find_docs(*f.to_sql("d"))]}

never = lambda *_: "(the AI was not called)"  # noqa: E731
out["gate_examples"] = []
for q in ["Summarize RFC 12000 on quantum-safe email.", "Who won the 2022 FIFA World Cup?",
          "Which Proposed Standard written by Taylor Swift defines HTTP?"]:
    r = answer(s, q, generate_fn=never)
    out["gate_examples"].append({"q": q, "gated": r["gated"], "answer": r["answer"]})

(ROOT / "evals" / "results").mkdir(parents=True, exist_ok=True)
(ROOT / "evals" / "results" / "demo-trace.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "sources_meta"}, indent=2)[:8000])
