"""Pick the refusal-gate threshold on the TUNING questions only (never on the scored test set).

For each tuning question, take the best re-rank score after hybrid search. The gate is set
halfway between the lowest-scoring answerable question and the highest-scoring off-topic one,
leaning towards answering (a gate that is too strict refuses real questions; the AI's own
instructions are the second line of defence).

Run: python evals/tune_gate.py [--index DIR]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hybridrag.cli import DEFAULT_INDEX, _searcher  # noqa: E402
from hybridrag.evaluate import load  # noqa: E402
from hybridrag.filters import parse_question  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--index", default=DEFAULT_INDEX)
a = ap.parse_args()

s = _searcher(a.index)
rows = []
for item in load(ROOT / "evals" / "tuning.jsonl"):
    filt, cleaned = parse_question(item["q"])
    hits, _ = s.search(cleaned or item["q"], filt, k=1)
    top = hits[0].rerank if hits else float("-inf")
    rows.append({"kind": item["kind"], "q": item["q"], "top": round(top, 2), "doc": hits[0].doc_id if hits else None})
    print(f"{item['kind']:10} {top:7.2f}  {item['q']}")

real = min(r["top"] for r in rows if r["kind"] != "trap")
off = max(r["top"] for r in rows if r["kind"] == "trap")
gate = round(min((real + off) / 2, real - 1.0), 1)
print(f"\nlowest answerable {real}, highest off-topic {off}, gate {gate}")
out = {"lowest_answerable": real, "highest_off_topic": off, "gate": gate, "rows": rows}
(ROOT / "evals" / "results").mkdir(parents=True, exist_ok=True)
(ROOT / "evals" / "results" / "gate-tuning.json").write_text(json.dumps(out, indent=2) + "\n")
