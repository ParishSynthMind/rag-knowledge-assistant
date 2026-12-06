"""Loader for the public RFC series: the Internet's technical standards, about 9,800 real documents.

Why this corpus: it is large, real, and every document comes with official metadata
(type/status, publication month and year, authors, working group, which documents it
replaces) in the RFC Editor's own index. That makes it a fair test of both halves of
the build: meaning search over messy real text, and exact filters over real metadata.

Licence: RFCs may be copied and distributed in full (IETF Trust Legal Provisions). This
repo does not ship the documents; `scripts/fetch_rfc_corpus.sh` downloads them from the
RFC Editor.

What the loader does to each document:
    - joins it to its row in rfc-index.xml (type, date, authors, working group, replaces/replaced by)
    - strips page headers/footers and the contents page
    - drops boilerplate sections every RFC repeats (status of this memo, copyright notice...)
      so they do not crowd the keyword search
    - splits the rest into ~170-word chunks inside section boundaries, keeping the section title
    - adds one "catalogue card" chunk built from the official metadata, so questions like
      "what replaced RFC 2616?" are answered from the index itself
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

CHUNK_WORDS = 170
BOILERPLATE = re.compile(
    r"(status of (this|the) memo|copyright notice|full copyright statement|intellectual property( rights)?"
    r"|table of contents|contents|acknowledge?ments?|authors?'? addresses?|contributors"
    r"|requirements (language|notation)|conventions used in this document"
    r"|(normative |informative )?references)\W*", re.I)
HEADING = re.compile(r"^((?:\d{1,2}(?:\.\d{1,2})*\.?)|(?:Appendix [A-Z](?:\.\d+)*\.?)|(?:[A-Z]\.(?:\d+\.?)*))\s{1,4}(\S.{0,75})$")
PAGE_FOOTER = re.compile(r"\[Page \d+\]\s*$")
PAGE_HEADER = re.compile(r"^RFC \d+\s{2,}.*\s{2,}(?:%s|\w+) \d{4}\s*$" % "|".join(MONTHS))
TOC_LINE = re.compile(r"(\.\s?){4,}\s*\d+\s*$")
FRONT_HEADINGS = re.compile(r"^(Abstract|Status of [Tt]his Memo|Copyright Notice|Table of Contents|"
                            r"Introduction|Overview|Summary|Background|Scope|Terminology)\s*$")


def _txt(el, tag, ns):
    x = el.find(f"r:{tag}", ns)
    return x.text.strip() if x is not None and x.text else None


def parse_index(xml_path: str | Path) -> dict[str, dict]:
    """rfc-index.xml -> {"RFC9110": {...metadata...}}"""
    ns = {"r": "https://www.rfc-editor.org/rfc-index"}
    root = ET.parse(xml_path).getroot()
    out = {}
    for e in root.findall("r:rfc-entry", ns):
        doc_id = _txt(e, "doc-id", ns)
        date = e.find("r:date", ns)
        month_name = _txt(date, "month", ns) if date is not None else None
        year = _txt(date, "year", ns) if date is not None else None

        def ids(tag):
            box = e.find(f"r:{tag}", ns)
            return [d.text for d in box.findall("r:doc-id", ns)] if box is not None else []

        abstract = e.find("r:abstract", ns)
        out[doc_id] = {
            "doc_id": doc_id,
            "title": _txt(e, "title", ns),
            "doc_type": _txt(e, "current-status", ns),
            "year": int(year) if year else None,
            "month": MONTHS.index(month_name) + 1 if month_name in MONTHS else None,
            "authors": [_txt(a, "name", ns) for a in e.findall("r:author", ns) if _txt(a, "name", ns)],
            "wg": _txt(e, "wg_acronym", ns),
            "area": _txt(e, "area", ns),
            "stream": _txt(e, "stream", ns),
            "pages": int(_txt(e, "page-count", ns) or 0) or None,
            "obsoletes": ids("obsoletes"),
            "obsoleted_by": ids("obsoleted-by"),
            "updates": ids("updates"),
            "updated_by": ids("updated-by"),
            "abstract": " ".join("".join(abstract.itertext()).split()) if abstract is not None else "",
        }
    return out


def catalogue_card(m: dict) -> str:
    num = m["doc_id"].replace("RFC", "RFC ")
    when = f"{MONTHS[m['month'] - 1]} {m['year']}" if m.get("month") else str(m.get("year"))
    lines = [f"{num}: \"{m['title']}\". Status: {m['doc_type']}. Published {when}."]
    if m.get("authors"):
        lines.append("Authors: " + ", ".join(m["authors"]) + ".")
    if m.get("wg") and m["wg"] != "NON WORKING GROUP":
        lines.append(f"Working group: {m['wg']}.")
    if m.get("stream"):
        lines.append(f"Stream: {m['stream']}.")
    if m.get("pages"):
        lines.append(f"Pages: {m['pages']}.")
    for key, label in (("obsoletes", "Obsoletes"), ("obsoleted_by", "Obsoleted by (replaced by)"),
                       ("updates", "Updates"), ("updated_by", "Updated by")):
        if m.get(key):
            lines.append(f"{label}: " + ", ".join(x.replace("RFC", "RFC ") for x in m[key]) + ".")
    if m.get("abstract"):
        lines.append("Abstract: " + m["abstract"])
    return " ".join(lines)


def clean_text(raw: str) -> list[str]:
    """Raw RFC text -> lines without page furniture or contents-page lines."""
    lines = []
    for line in raw.replace("\ufeff", "").replace("\r", "").replace("\f", "\n").split("\n"):
        if PAGE_FOOTER.search(line) or PAGE_HEADER.match(line) or TOC_LINE.search(line):
            continue
        lines.append(line.rstrip())
    return lines


def _paragraphs(lines: list[str]):
    """Yield (section_title, paragraph_text) with boilerplate sections dropped."""
    section, skipping, buf = "Front matter", False, []

    def emit():
        if buf and not skipping:
            text = " ".join(" ".join(buf).split())
            if text:
                yield section, text
        buf.clear()

    for line in lines:
        m = HEADING.match(line)
        fm = FRONT_HEADINGS.match(line) if not m else None
        if m or fm:
            yield from emit()
            title = (m.group(2) if m else fm.group(1)).strip()
            section = f"{m.group(1).rstrip('.')} {title}" if m else title
            skipping = bool(BOILERPLATE.fullmatch(title))
            continue
        if not line.strip():
            yield from emit()
        else:
            buf.append(line.strip())
    yield from emit()


def chunk_document(raw: str, words: int = CHUNK_WORDS) -> list[dict]:
    chunks, cur_sec, cur = [], None, []

    def close():
        if cur:
            chunks.append({"section": cur_sec, "text": " ".join(cur)})
            cur.clear()

    for section, para in _paragraphs(clean_text(raw)):
        if section != cur_sec:
            close()
            cur_sec = section
        pw = para.split()
        while pw:
            room = words - sum(len(x.split()) for x in cur)
            if room <= 20 and cur:
                close()
                continue
            take, pw = pw[:max(room, 1)], pw[max(room, 1):]
            cur.append(" ".join(take))
    close()
    # drop near-empty scraps (lone ASCII-art lines and the like)
    return [c for c in chunks if len(c["text"].split()) >= 12]


def iter_corpus(rfc_dir: str | Path, index_xml: str | Path, limit: int | None = None, log=print):
    """Yield (metadata, chunks) for every RFC text file that has an index entry."""
    meta = parse_index(index_xml)
    # only rfcNNNN.txt (skips odd extras such as rfc17a.txt, which would clash with rfc17.txt)
    files = sorted((p for p in Path(rfc_dir).glob("rfc*.txt") if re.fullmatch(r"rfc\d+", p.stem)),
                   key=lambda p: int(p.stem[3:]))
    n = 0
    for p in files:
        doc_id = "RFC" + str(int(p.stem[3:]))
        m = meta.get(doc_id)
        if not m:
            continue
        raw = p.read_text(encoding="utf-8", errors="replace")
        chunks = [{"section": "Catalogue card (official RFC index)", "text": catalogue_card(m)}]
        chunks += chunk_document(raw)
        m = dict(m, source=p.name)
        yield m, chunks
        n += 1
        if limit and n >= limit:
            return
