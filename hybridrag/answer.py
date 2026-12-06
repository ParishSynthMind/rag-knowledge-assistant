"""Grounded answers: cite the source for every claim, or say plainly it is not in the knowledge base.

Two layers stop made-up answers:
    1. The gate (before the AI sees anything): if the filters match no document, or the best
       re-rank score is below a threshold, the build answers "I don't have that in the knowledge
       base" without calling the AI at all.
    2. The prompt: the AI may only use the passages it is given, must cite each claim, and must
       give the same refusal when the passages do not answer the question.

Answer backends:
    ollama  a local open model through Ollama (default; free, nothing leaves the machine)
    api     a hosted AI model through its API (optional; needs a key, metered)
"""
from __future__ import annotations

import json
import os
import urllib.request

from .filters import Filter, parse_question
from .search import HybridSearcher

REFUSAL = "I don't have that in the knowledge base."
# Chosen on the separate tuning questions (evals/tuning.jsonl), never on the scored test set.
DEFAULT_GATE = float(os.environ.get("RAG_GATE", "2.1"))  # evals/results/gate-tuning.json

SYSTEM = f"""You answer questions about a document collection using ONLY the numbered passages given.
Rules:
- Use only facts stated in the passages. No outside knowledge, no guessing, no filling gaps.
- After each claim, cite the passage's source in square brackets exactly as given, e.g. [RFC 9110 § 15.5.5 404 Not Found].
- If the question assumes something the passages do not support (a document, number, author or feature that is not there), say so.
- If the passages do not contain the answer, reply with exactly: {REFUSAL}
- Be short and direct."""


def build_prompt(question: str, hits) -> str:
    parts = [f"[{i}] Source: {h.cite()} | {h.title} | {h.doc_type}, {h.year}\n{h.text}"
             for i, h in enumerate(hits, 1)]
    return "Passages:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}"


def ollama_generate(system: str, user: str, model: str | None = None) -> str:
    model = model or os.environ.get("RAG_OLLAMA_MODEL", "qwen3:8b")
    body = {"model": model, "stream": False, "think": False,
            "options": {"temperature": 0, "num_ctx": 8192},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/chat",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["message"]["content"].strip()


def api_generate(system: str, user: str, model: str | None = None) -> str:
    import anthropic

    client = anthropic.Anthropic()  # reads the API key from the environment
    resp = client.messages.create(model=model or os.environ.get("RAG_API_MODEL", "claude-haiku-5-5"),
                                  max_tokens=600, system=system,
                                  messages=[{"role": "user", "content": user}])
    return next(b.text for b in resp.content if b.type == "text").strip()


BACKENDS = {"ollama": ollama_generate, "api": api_generate}


def answer(searcher: HybridSearcher, question: str, k: int = 5, gate: float = DEFAULT_GATE,
           backend: str = "ollama", generate_fn=None, use_gate: bool = True) -> dict:
    filt, cleaned = parse_question(question)
    result = {"question": question, "filters": filt.describe(), "hits": [], "gated": None}
    if not filt.is_empty() and searcher.store.count_docs(*filt.to_sql("d")) == 0:
        result.update(answer=f"{REFUSAL} No document matches those details ({filt.describe()}).",
                      gated="no document matches the filters")
        return result
    hits, timing = searcher.search(cleaned or question, filt, k=k)
    result["hits"], result["timing"] = hits, timing
    if not hits:
        result.update(answer=REFUSAL, gated="no passages found")
        return result
    if use_gate and hits[0].rerank is not None and hits[0].rerank < gate:
        result.update(answer=REFUSAL, gated=f"best match scored {hits[0].rerank:.2f}, below the gate {gate}")
        return result
    gen = generate_fn or BACKENDS[backend]
    result["answer"] = gen(SYSTEM, build_prompt(question, hits))
    return result


def is_refusal(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in ("don't have that in the knowledge base", "do not have that in the knowledge base",
                                "not in the knowledge base", "no document matches"))
