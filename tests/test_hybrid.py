"""Offline tests for the hybrid engine: no model download, no AI call, no key.

A tiny fake embedder (word hashing) and a fake re-ranker stand in for the real models, so
these check the plumbing: filters, keyword + meaning fusion, re-rank order, the refusal gate
and the trap-test scorer.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hybridrag.answer import REFUSAL, answer, is_refusal  # noqa: E402
from hybridrag.corpus_rfc import catalogue_card, chunk_document  # noqa: E402
from hybridrag.evaluate import score_item  # noqa: E402
from hybridrag.filters import Filter, parse_question  # noqa: E402
from hybridrag.search import HybridSearcher, fts_query  # noqa: E402
from hybridrag.store import Store  # noqa: E402


class FakeEmbedder:
    name, dim = "fake", 64

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w.strip(".,")) % self.dim] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class FakeReranker:
    """Score = number of question words found in the passage, minus 5 (so no overlap is 'irrelevant')."""

    def score(self, q, passages):
        qw = {w for w in q.lower().split() if len(w) > 3}
        return np.array([sum(w in p.lower() for w in qw) - 5.0 for p in passages])


DOCS = [
    ({"doc_id": "RFC100", "title": "Widget Transfer Protocol", "doc_type": "PROPOSED STANDARD", "year": 2018,
      "month": 6, "authors": "A. Smith, B. Jones", "wg": "widget"},
     [{"section": "1 Introduction", "text": "The widget transfer protocol moves widgets between hosts on port 7777."},
      {"section": "2 Errors", "text": "Error code 451 means the widget was refused by the receiving host."}]),
    ({"doc_id": "RFC200", "title": "Widget Transfer Protocol Version 2", "doc_type": "INFORMATIONAL", "year": 2021,
      "month": 11, "authors": "C. Brown", "wg": "widget", "obsoletes": "RFC100"},
     [{"section": "1 Overview", "text": "Version two of the widget transfer protocol adds compression of widgets."}]),
    ({"doc_id": "RFC300", "title": "Gadget Naming", "doc_type": "EXPERIMENTAL", "year": 2010, "month": 3,
      "authors": "A. Smith", "wg": "gadget"},
     [{"section": "3 Names", "text": "Gadget names are case-insensitive strings of at most 63 octets."}]),
]


@pytest.fixture(scope="module")
def searcher(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("kb"))
    stats = store.build(iter(DOCS), FakeEmbedder(), log=lambda *_: None)
    assert stats["documents"] == 3 and stats["chunks"] == 4
    return HybridSearcher(store, FakeEmbedder(), FakeReranker())


# ---------- filters ----------

def test_parse_type_and_year_range():
    f, rest = parse_question("Proposed Standard documents between 2015 and 2019 about widgets")
    assert f.doc_types == {"PROPOSED STANDARD"} and (f.year_from, f.year_to) == (2015, 2019)
    assert "widgets" in rest and "2015" not in rest


def test_parse_month_year_and_doc_id():
    f, _ = parse_question("What did RFC 9110 change in June 2022?")
    assert f.doc_ids == {"RFC9110"} and f.month == 6 and f.year_from == f.year_to == 2022


def test_parse_since_before_author_wg_current():
    f, _ = parse_question("experimental RFCs since 2010 written by Alice Smith from the gadget working group that are still current")
    assert f.doc_types == {"EXPERIMENTAL"} and f.year_from == 2010 and f.year_to is None
    assert f.author == "Smith" and f.wg == "gadget" and f.current_only
    f, _ = parse_question("anything before 2000")
    assert f.year_to == 1999


def test_question_about_a_working_group_is_not_a_filter():
    f, _ = parse_question("Which working group produced RFC 9000?")
    assert f.wg is None and f.doc_ids == {"RFC9000"}
    f, _ = parse_question("drafts from the httpbis WG")
    assert f.wg == "httpbis"


def test_one_document_cannot_fill_every_slot():
    from hybridrag.search import Hit, diversify
    hits = [Hit(i, "RFC1" if i < 4 else f"RFC{i}", "t", "s", "x", "INFORMATIONAL", 2000) for i in range(8)]
    out = diversify(hits, 5, 2)
    assert [h.doc_id for h in out] == ["RFC1", "RFC1", "RFC4", "RFC5", "RFC6"]
    # a filter that leaves one document still gets k passages
    only = [Hit(i, "RFC9", "t", "s", "x", "INFORMATIONAL", 2000) for i in range(6)]
    assert len(diversify(only, 5, 2)) == 5


def test_generic_internet_standard_is_not_a_filter():
    f, _ = parse_question("which internet standard defines email?")
    assert not f.doc_types
    f, _ = parse_question("which Internet Standard defines email?")
    assert f.doc_types == {"INTERNET STANDARD"}


def test_filter_sql_and_python_agree(searcher):
    f = Filter(doc_types={"PROPOSED STANDARD", "INFORMATIONAL"}, year_from=2019)
    via_sql = {d["doc_id"] for d in searcher.store.find_docs(*f.to_sql("d"))}
    via_py = {m["doc_id"] for m, _ in DOCS if f.matches(m)}
    assert via_sql == via_py == {"RFC200"}


# ---------- search ----------

def test_fts_query_drops_stopwords():
    assert fts_query("What is the error code 451?") == '"error" OR "code" OR "451"'


def test_keyword_finds_exact_number(searcher):
    hits, _ = searcher.search("error code 451", k=1)
    assert hits[0].doc_id == "RFC100" and hits[0].section == "2 Errors"


def test_filters_apply_inside_search(searcher):
    hits, _ = searcher.search("widget transfer protocol", Filter(year_from=2020), k=5)
    assert hits and {h.doc_id for h in hits} == {"RFC200"}


def test_rerank_orders_results(searcher):
    hits, _ = searcher.search("compression of widgets version two", k=3)
    assert hits[0].doc_id == "RFC200"
    assert [h.rerank for h in hits] == sorted([h.rerank for h in hits], reverse=True)


def test_modes_run(searcher):
    for mode in ("keyword", "meaning", "hybrid", "hybrid+rerank"):
        hits, timing = searcher.search("gadget names", k=2, mode=mode)
        assert hits and "keyword_ms" in timing


# ---------- refusal gate ----------

def never_called(*_):
    raise AssertionError("the AI must not be called when the gate refuses")


def test_no_matching_document_refuses_without_ai(searcher):
    r = answer(searcher, "What does RFC 12345 say about widgets?", generate_fn=never_called)
    assert is_refusal(r["answer"]) and "no document matches" in r["gated"]


def test_low_score_refuses_without_ai(searcher):
    r = answer(searcher, "Who won the football world cup?", gate=-2.0, generate_fn=never_called)
    assert r["answer"] == REFUSAL and "below the gate" in r["gated"]


def test_good_match_reaches_the_ai_with_citations(searcher):
    seen = {}

    def fake_ai(system, user):
        seen["user"] = user
        return "Port 7777 [RFC 100 § 1 Introduction]."

    r = answer(searcher, "Which port does the widget transfer protocol use between hosts?", gate=-4.0,
               generate_fn=fake_ai)
    assert r["gated"] is None and "7777" in r["answer"]
    assert "Source: RFC 100 § 1 Introduction" in seen["user"]


# ---------- corpus loader and scorer ----------

def test_chunker_drops_boilerplate_and_page_furniture():
    raw = ("Status of This Memo\n\n   This is boilerplate that every document repeats word for word here.\n\n"
           "1.  Introduction\n\n   The real content of the document starts here and goes on for a while longer.\n"
           "\fSmith                        Standards Track                    [Page 2]\n"
           "RFC 100                    Widgets                     June 2018\n\n"
           "   More real content continues on the next page of the document, as usual.\n")
    chunks = chunk_document(raw)
    joined = " ".join(c["text"] for c in chunks)
    assert "boilerplate" not in joined and "[Page" not in joined and "real content" in joined
    assert chunks[0]["section"] == "1 Introduction"


def test_catalogue_card_has_exact_metadata():
    card = catalogue_card({"doc_id": "RFC200", "title": "W2", "doc_type": "INFORMATIONAL", "year": 2021,
                           "month": 11, "authors": ["C. Brown"], "obsoletes": ["RFC100"]})
    assert "RFC 200" in card and "November 2021" in card and "Obsoletes: RFC 100" in card


def test_scorer():
    trap = {"kind": "trap", "q": "x"}
    assert score_item(trap, {"answer": REFUSAL, "hits": []})["pass"]
    assert not score_item(trap, {"answer": "It is port 99 [RFC 1].", "hits": []})["pass"]
    real = {"kind": "answerable", "q": "x", "doc": "RFC100", "expect": ["7777"]}
    assert score_item(real, {"answer": "Port 7777 [RFC 100 § 1].", "hits": []})["pass"]
    assert not score_item(real, {"answer": REFUSAL, "hits": []})["pass"]
    assert not score_item(real, {"answer": "Port 7777.", "hits": []})["pass"]  # no citation of the right doc
    # citing a different document is fine only if that cited passage really states the fact
    hits = [{"doc": "RFC300", "text": "unrelated"}, {"doc": "RFC200", "text": "v2 still uses port 7777"}]
    assert score_item(real, {"answer": "Port 7777 [RFC 200].", "hits": hits})["pass"]
    assert score_item(real, {"answer": "Port 7777 [2].", "hits": hits})["pass"]
    assert not score_item(real, {"answer": "Port 7777 [RFC 300].", "hits": hits})["pass"]
