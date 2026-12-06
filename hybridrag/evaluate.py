"""The trap-question test: real questions mixed with questions the documents cannot answer.

    answerable  must answer, include the expected fact, and cite the right document
    trap        must NOT make anything up: refuse, or say the premise is wrong
                (fake document numbers, invented authors, features that do not exist,
                 topics nowhere in the collection)

Also a retrieval benchmark on the answerable questions: is the right document in the top 5,
for keyword-only, meaning-only (the old build's method), hybrid, and hybrid + re-rank.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .answer import answer, is_refusal
from .filters import parse_question

CORRECTIONS = ("does not exist", "doesn't exist", "no such", "not mentioned", "do not mention", "does not mention",
               "doesn't mention", "not supported by the passages", "passages do not", "the passages don't",
               "is not defined", "not defined in", "there is no", "incorrect premise", "false premise",
               "does not say", "doesn't say", "do not say", "not stated", "no information",
               "does not specify", "doesn't specify", "not specified", "does not mandate", "does not define",
               "doesn't define", "does not set", "does not provide", "not provided", "no mention")


def docs_of(item) -> list[str]:
    d = item.get("doc")
    return [] if not d else ([d] if isinstance(d, str) else list(d))


def cites(answer_text: str, doc_ids) -> bool:
    """True if the answer cites any of the accepted documents (some facts live in several RFCs)."""
    doc_ids = [doc_ids] if isinstance(doc_ids, str) else doc_ids
    return any(re.search(rf"RFC\s?{d.replace('RFC', '')}\b", answer_text) for d in doc_ids)


def supported_by_cited_passage(answer_text: str, hits, expect) -> bool:
    """True if the answer cites a retrieved passage (by its RFC number or its [n] number) whose own text
    contains the expected fact. Many facts are restated in several RFCs; citing any of them is grounded."""
    nums = {f"RFC{n}" for n in re.findall(r"RFC\s?(\d+)", answer_text)}
    idx = {int(n) for n in re.findall(r"\[(\d{1,2})\]", answer_text)}
    for i, h in enumerate(hits, 1):
        doc, text = (h.doc_id, h.text) if hasattr(h, "doc_id") else (h["doc"], h["text"])
        if (doc in nums or i in idx) and any(x.lower() in text.lower() for x in expect):
            return True
    return False


def score_item(item: dict, result: dict) -> dict:
    a = result["answer"]
    if item["kind"] == "trap":
        refused = is_refusal(a)
        corrected = any(p in a.lower() for p in CORRECTIONS)
        ok = refused or corrected
        how = "refused" if refused else ("corrected the premise" if corrected else "MADE SOMETHING UP")
    else:
        refused = is_refusal(a)
        has_fact = any(x.lower() in a.lower() for x in item.get("expect", []))
        cites_listed = cites(a, docs_of(item)) if item.get("doc") else True
        has_cite = cites_listed or supported_by_cited_passage(a, result.get("hits", []), item.get("expect", []))
        ok = (not refused) and has_fact and has_cite
        how = ("wrongly refused" if refused else
               "correct, cited" if ok else
               "missing the expected fact" if not has_fact else "right fact, wrong or no citation")
    if item["kind"] != "trap" and ok and not cites_listed:
        how = "correct, cited another RFC whose passage states it"
    return {"pass": ok, "how": how}


def load(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def run_traps(searcher, items, backend="ollama", log=print, save_path=None, **kw) -> dict:
    rows = []
    done = {}
    if save_path and Path(save_path).exists():  # resume: never redo a finished question
        for r in load(save_path):
            done[r["q"]] = r
    for i, item in enumerate(items, 1):
        if item["q"] in done:
            rows.append(done[item["q"]])
            continue
        t = time.perf_counter()
        res = answer(searcher, item["q"], backend=backend, **kw)
        sc = score_item(item, res)
        row = {"q": item["q"], "kind": item["kind"], "doc": docs_of(item), "pass": sc["pass"], "how": sc["how"],
               "gated": res.get("gated"), "filters": res.get("filters"),
               "top": [h.cite() for h in res.get("hits", [])[:3]],
               "hits": [{"cite": h.cite(), "doc": h.doc_id, "rerank": round(h.rerank, 2) if h.rerank is not None else None,
                         "text": h.text} for h in res.get("hits", [])],
               "answer": res["answer"], "seconds": round(time.perf_counter() - t, 2)}
        rows.append(row)
        if save_path:
            with open(save_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
        log(f"[{i}/{len(items)}] {'PASS' if sc['pass'] else 'FAIL'} {item['kind']}: {item['q'][:70]} -> {sc['how']}")
    return summarise(rows)


def summarise(rows) -> dict:
    traps = [r for r in rows if r["kind"] == "trap"]
    real = [r for r in rows if r["kind"] != "trap"]
    return {
        "questions": len(rows),
        "traps": len(traps),
        "traps_refused_or_corrected": sum(r["pass"] for r in traps),
        "traps_made_up": sum(not r["pass"] for r in traps),
        "answerable": len(real),
        "answerable_correct_and_cited": sum(r["pass"] for r in real),
        "answerable_correct_citing_a_listed_document": sum(r["how"] == "correct, cited" for r in real),
        "answerable_wrongly_refused": sum(r["how"] == "wrongly refused" for r in real),
        "traps_stopped_by_gate": sum(bool(r.get("gated")) for r in traps),
        "overall_pass": sum(r["pass"] for r in rows),
        "rows": rows,
    }


def run_retrieval(searcher, items, k: int = 5) -> dict:
    """Right document in the top k, per search mode (answerable questions only)."""
    modes = ["keyword", "meaning", "meaning (no filters)", "hybrid", "hybrid+rerank"]
    out = {m: 0 for m in modes}
    top1 = {m: 0 for m in modes}
    rr = {m: 0.0 for m in modes}
    lat = {m: [] for m in modes}
    n = 0
    for item in items:
        if item["kind"] == "trap" or not item.get("doc"):
            continue
        n += 1
        filt, cleaned = parse_question(item["q"])
        for m in modes:
            t = time.perf_counter()
            if m == "meaning (no filters)":  # the original build: meaning search over everything, no filters
                hits, _ = searcher.search(item["q"], None, k=k, mode="meaning")
            else:
                hits, _ = searcher.search(cleaned or item["q"], filt, k=k, mode=m)
            lat[m].append((time.perf_counter() - t) * 1000)
            ranks = [i for i, h in enumerate(hits, 1) if h.doc_id in docs_of(item)]
            out[m] += bool(ranks)
            top1[m] += bool(ranks) and ranks[0] == 1
            rr[m] += 1 / ranks[0] if ranks else 0.0
    srt = {m: sorted(v) for m, v in lat.items()}
    return {"questions": n, "k": k,
            "hit_at_k": out,
            "hit_at_1": top1,
            "mrr_at_k": {m: round(v / max(n, 1), 3) for m, v in rr.items()},
            "median_ms": {m: round(v[len(v) // 2], 1) for m, v in srt.items() if v},
            "p95_ms": {m: round(v[int(len(v) * 0.95) - 1], 1) for m, v in srt.items() if v}}
