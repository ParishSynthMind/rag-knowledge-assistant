# RAG Knowledge Assistant

Answers questions from your own documents, cites the exact section for every claim, and says **"I don't have that in the knowledge base"** instead of making something up.

**Status (6 December 2026):** run for real on **9,871 real public documents** (the full RFC series, the Internet's technical standards, 1968 to 2026), split into **478,205 searchable pieces**, on one laptop (Apple M4, 24 GB) with free local models. Scored on a 100-question trap test (60 real questions, 40 traps): **40 of 40 traps refused, nothing made up; 54 of 60 real questions answered correctly with a citation.** All numbers below come from that run; the raw results are in [`evals/results/`](evals/results/). The original 3-document demo is still here and unchanged.

## Watch it work

[Watch the demo (MP4, opens in GitHub's player)](docs/media/rag-knowledge-assistant-demo.mp4): the assistant answering from 9,871 real documents, citing the section, and refusing when the answer is not there.

## What it does

| Part | What it does | Why it matters |
|---|---|---|
| **Hybrid search** | Keyword search (BM25 over SQLite full-text) and meaning search (local embeddings) run together, then merge with Reciprocal Rank Fusion | Keyword search catches exact names, numbers and error codes; meaning search catches the same idea in other words. Each covers the other's blind spot |
| **Metadata filters** | Every document carries its type, publication month and year, authors, working group and what replaced it. Phrases like "Proposed Standard", "June 2022", "since 2019", "written by Fielding" become exact filters, applied inside both searches | "Contracts from November" returns November, not December. Meaning search alone cannot tell them apart |
| **Exact lookups** | `find` answers "which documents match these details?" straight from the metadata, no AI involved | A precise answer to a precise question, like a database query |
| **Re-rank** | A local cross-encoder reads the question and each candidate together and re-orders the top 40 | The best match goes first, so the AI sees the right passage |
| **Refusal gate** | If no document matches the filters, or the best match scores below a threshold, it answers "I don't have that in the knowledge base" **without calling the AI at all** | Nothing to invent from, so nothing gets invented |
| **Grounded answers** | The AI may only use the passages it is given, cites each claim as `[RFC 9110 § 15.5.5 404 Not Found]`, and must refuse or correct a false premise | Every claim is traceable to a section |
| **Trap test** | 100 questions: 60 real ones with a known answer and source, 40 traps (made-up documents, made-up authors, features that do not exist, off-topic questions) | Proves it does not make things up, with a score, not a promise |

## Results (real run, 6 December 2026)

**Scale**

| | |
|---|---|
| Documents | 9,871 (every RFC with a text file; official metadata from the RFC Editor's index) |
| Searchable pieces | 478,205 (about 170 words each, inside section boundaries, plus one catalogue card per document) |
| Words indexed | about 57.7 million |
| Index build | 56 minutes, one time, on an Apple M4 laptop (embeddings on the laptop's GPU) |
| Index size on disk | about 1.0 GB (SQLite 0.70 GB, vectors 0.37 GB) |
| Search time (hybrid + re-rank, warm) | median 328 ms, 95th percentile 403 ms |

**Finding the right document** (the 60 real questions; is the right document in the top 5?)

| Method | Right document in top 5 |
|---|---|
| Meaning search only, no filters (how this repo worked before) | 49 / 60 (top 1: 38) |
| Keyword only (with filters) | 49 / 60 (top 1: 42) |
| Meaning only (with filters) | 55 / 60 (top 1: 46) |
| Hybrid (with filters) | 55 / 60 (top 1: 45) |
| **Hybrid + re-rank (with filters)** | **54 / 60 (top 1: 45)** |

What this shows, plainly: the **filters** are what lifted the right document into the top 5 (49 to 54 of 60) and into first place (38 to 45). On these 60 questions, adding keyword search and the re-ranker on top of filtered meaning search did not move the score further (meaning with filters alone found 55). Keyword search still matters for exact strings (in the trace for "Unavailable For Legal Reasons", keyword search ranked RFC 7725's own section first while meaning search led with a catalogue card), and the re-rank score is what the refusal gate reads: it stopped 34 of the 40 traps before the AI was called. Search time is the cost: about a third of a second with re-ranking against about 20 ms for meaning search alone.

Of the 54 passes, 47 cite a document on the question's answer list; 7 cite another RFC whose retrieved passage states the same fact (many facts are repeated across RFCs). The scorer accepts those only when the cited passage really contains the fact.

**Trap test** (answers written by a free local model, qwen3:8b through Ollama; nothing left the laptop)

| | Score |
|---|---|
| Traps where nothing was made up (refused, or corrected the false premise) | **40 / 40** |
| &nbsp;&nbsp;stopped by the gate before the AI was called | 34 |
| &nbsp;&nbsp;refused or corrected by the AI itself | 6 |
| Real questions answered correctly **and** citing the right document | **54 / 60** |
| Real questions wrongly refused | 1 |
| Median time per answer (search + local AI) | 2.22 s |

**The 6 real questions that did not pass, as scored (nothing re-scored by hand):**
- NTP port: the right passage was not found, so the AI said it did not have it (a wrong refusal, not a made-up answer).
- Largest DNS label: said "63 octets" (correct) but cited a passage that does not contain the number.
- SYN bit: answered "used at the start of a connection to show where sequence numbering starts", cited RFC 9293. Correct in substance, but the scorer looks for the word "synchronize".
- IPv6 loopback: answered "0:0:0:0:0:0:0:1", which is the same address as "::1", but the scorer looks for "::1".
- The MUST keyword: the defining document (RFC 2119, one page) was not in the top 5, and the answer was vague.
- Avian carriers: a vague answer from the catalogue card; the expected detail (the paper scroll) was not given.

None of the 6 is a made-up fact. Two are scored strictly (SYN, loopback); four are real misses: three retrieval or citation slips and one wrong refusal.

**How these numbers were reached (nothing hidden):** the first scored run exposed three defects, which were fixed before the final run: (1) the filter parser read "which working group produced RFC 9000?" as a filter for a working group called "produced"; (2) one long document could fill all five result slots; (3) the scorer failed correct answers that cited a different RFC stating the same fact, and passage numbers like "[3]". The questions, expected facts and refusal threshold were not changed between runs. The earlier runs' output is kept with the project notes; the final run's every answer is in `evals/results/`.

**What "correct" means here:** a real question passes only if the answer contains the expected fact (checked against the document text before the run) and cites one of the documents that state it. A trap passes only if the answer refuses or says the premise is wrong. Every row, with the full answer, is in [`evals/results/`](evals/results/). The refusal threshold was set on a separate set of 24 tuning questions ([`evals/tuning.jsonl`](evals/tuning.jsonl)), never on the scored questions.

## Example: exact details, exactly

```
$ python rag.py find --type "proposed standard" --from 2022 --to 2022 --wg httpbis
7 documents match (type=PROPOSED STANDARD, years=2022-2022, wg=httpbis)
  RFC9113  2022-06  PROPOSED STANDARD    HTTP/2
  RFC9209  2022-06  PROPOSED STANDARD    The Proxy-Status HTTP Response Header Field
  RFC9211  2022-06  PROPOSED STANDARD    The Cache-Status HTTP Response Header Field
  RFC9213  2022-06  PROPOSED STANDARD    Targeted HTTP Cache Control
  RFC9218  2022-06  PROPOSED STANDARD    Extensible Prioritization Scheme for HTTP
  RFC9220  2022-06  PROPOSED STANDARD    Bootstrapping WebSockets with HTTP/3
  RFC9292  2022-08  PROPOSED STANDARD    Binary Representation of HTTP Messages
```

```
$ python rag.py search "Which Internet Standard published in June 2022 covers HTTP caching?"
Filters: type=INTERNET STANDARD, years=2022-2022, month=6
    4.99  RFC 9111 § Abstract  (INTERNET STANDARD, 2022)  kw#7 meaning#6
          The Hypertext Transfer Protocol (HTTP) is a stateless application- level protocol for distributed, collaborative, hypertext information systems. This document d
    3.56  RFC 9111 § 3.3 Storing Incomplete Responses  (INTERNET STANDARD, 2022)  kw#31 meaning#11
          to a client without explicitly marking it using the 206 (Partial Content) status code.
    2.86  RFC 9110 § 9.2.3 Methods and Caching  (INTERNET STANDARD, 2022)  kw#34 meaning#10
          For a cache to store and use a response, the associated method needs to explicitly allow caching and to detail under what conditions a response can be used to s
  keyword_ms 35, meaning_ms 115, rerank_ms 278
```

## What is proven, and what is not

- **Proven:** hybrid search, filters, re-rank and the refusal gate on 9,871 real documents; the trap-test scores above; the search speed above on one laptop.
- **Demo data:** the corpus is public (RFCs), not a client's documents. Client documents (PDFs, Word, contracts, tickets) need their own loader and their own metadata fields; the store and search do not change.
- **Not proven:** a multi-user server, permissions per user, PDF/OCR ingestion, or a hosted deployment. The scored answers came from a small free local model; the optional hosted AI backend (`--backend api`) was not part of the scored run.
- **Metadata extraction:** filters are read from the question by rules (fast, free, predictable), not by an AI. It understands the phrasings in [`hybridrag/filters.py`](hybridrag/filters.py) and leaves everything else to the search.

## Usage

```bash
pip install -r requirements.txt
ollama pull qwen3:8b                        # free local model for answers (or use --backend api)

./scripts/fetch_rfc_corpus.sh corpus           # about 540 MB of public RFC text + the official index
python rag.py --index index-rfc build-rfc corpus
python rag.py --index index-rfc search "What does the HTTP 404 status code mean?"
python rag.py --index index-rfc answer "Which HTTP status code means Unavailable For Legal Reasons?"
python rag.py --index index-rfc find --type "best current practice" --from 2014 --to 2014
python rag.py --index index-rfc eval           # trap test + retrieval benchmark, results to evals/results/
```

The small original demo (3 fictional help-centre documents) still works: `python rag.py ingest`, then `python rag.py ask "..."`.

## How it is built

```
question ──► filter parser ──► exact filters (type, date, author, working group, document number)
                │
                ├──► keyword search (SQLite FTS5, BM25) ─┐
                │                                         ├──► fusion (RRF) ──► re-rank (cross-encoder) ──► gate ──► the AI ──► cited answer
                └──► meaning search (embeddings)  ───────┘                                                   │
                                                                                                             └──► "I don't have that in the knowledge base"
```

- `hybridrag/store.py`: one SQLite file (documents with metadata, chunks, full-text index) plus one NumPy file of embeddings. No database server, no vector-database account.
- `hybridrag/search.py`: keyword, meaning, fusion, re-rank.
- `hybridrag/filters.py`: the question parser and the exact filters.
- `hybridrag/answer.py`: the gate and the grounded answer (local Ollama by default, a hosted AI API optional).
- `hybridrag/corpus_rfc.py`: the RFC loader (page furniture and boilerplate removed, section-aware chunks, a catalogue card per document from the official index).
- `hybridrag/evaluate.py`: the trap test and the retrieval benchmark.
- Models (all free, run locally): `all-MiniLM-L6-v2` embeddings, `ms-marco-MiniLM-L-6-v2` re-ranker, qwen3:8b for answers.

## Tests

`pip install numpy pytest && pytest`: 24 offline tests (filters, keyword + meaning fusion, re-rank order, the refusal gate never calling the AI, chunking, the scorer, the AI disclosure). They use tiny stand-in models, so no download, no key and no account are needed. CI runs them on every push.

## AI disclosure (EU AI Act Article 50)

Every answer from the original demo opens with "I'm an AI assistant for Orbitly." Each `ask` run is a conversation of its own, so the line appears once per reply, before the answer. The text is set with the `AI_DISCLOSURE` environment variable (`{business}` is filled from `BUSINESS_NAME`); leaving it blank keeps the default. It is only switched off when `AI_DISCLOSURE_REMOVED_BY_WRITTEN_REQUEST` records the client's written request (date and who asked).

## Licence of the test corpus

The RFCs are not stored in this repo; `scripts/fetch_rfc_corpus.sh` downloads them from the RFC Editor. RFCs may be copied and distributed in full under the IETF Trust Legal Provisions.

## Want this on your documents?

Contracts, policies, manuals, tickets, research: we can build this for your business, on your documents and your metadata, with the same trap test run on your own questions before anyone relies on it. This repo is one of a growing set of tested builds; see [ParishSynthMind](https://github.com/ParishSynthMind) for the others.
