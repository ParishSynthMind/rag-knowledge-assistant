"""Metadata filters, and a rule-based parser that pulls them out of a plain-English question.

Meaning search alone treats "contracts from November" and "contracts from December" as the
same thing. Filters make the exact parts exact: document type, date range, author, working
group, a specific document number, and whether the document is still current.

The parser is deterministic (no model call), so it is free, fast and testable. It only picks
up phrasings it is sure about; anything else stays in the question text for the search.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Document types as they appear in the official RFC index ("current-status").
DOC_TYPES = {
    "INTERNET STANDARD", "DRAFT STANDARD", "PROPOSED STANDARD", "BEST CURRENT PRACTICE",
    "INFORMATIONAL", "EXPERIMENTAL", "HISTORIC", "UNKNOWN",
}
STANDARDS_TRACK = {"INTERNET STANDARD", "DRAFT STANDARD", "PROPOSED STANDARD"}

# Longest phrases first so "proposed standard" wins over "standard".
_TYPE_PHRASES = [
    (r"standards?[- ]track", STANDARDS_TRACK),
    (r"proposed standards?", {"PROPOSED STANDARD"}),
    (r"draft standards?", {"DRAFT STANDARD"}),
    # case-sensitive on purpose: "an internet standard for email" is generic, "Internet Standard" is the status
    (r"(?-i:Internet Standards?)|full standards?", {"INTERNET STANDARD"}),
    (r"best current practices?|\bBCPs?\b", {"BEST CURRENT PRACTICE"}),
    (r"informational", {"INFORMATIONAL"}),
    (r"experimental", {"EXPERIMENTAL"}),
    (r"historic(?:al)?", {"HISTORIC"}),
]

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}

_YEAR = r"(19[6-9]\d|20[0-4]\d)"


@dataclass
class Filter:
    doc_types: set[str] = field(default_factory=set)
    year_from: int | None = None
    year_to: int | None = None
    month: int | None = None
    doc_ids: set[str] = field(default_factory=set)
    author: str | None = None
    wg: str | None = None
    current_only: bool = False

    def is_empty(self) -> bool:
        return not (self.doc_types or self.year_from or self.year_to or self.month or self.doc_ids
                    or self.author or self.wg or self.current_only)

    def to_sql(self, alias: str = "d") -> tuple[str, list]:
        """A WHERE fragment over the docs table (always valid SQL; '1=1' when empty)."""
        parts, args = [], []
        if self.doc_types:
            parts.append(f"{alias}.doc_type IN ({','.join('?' * len(self.doc_types))})")
            args += sorted(self.doc_types)
        if self.year_from is not None:
            parts.append(f"{alias}.year >= ?")
            args.append(self.year_from)
        if self.year_to is not None:
            parts.append(f"{alias}.year <= ?")
            args.append(self.year_to)
        if self.month is not None:
            parts.append(f"{alias}.month = ?")
            args.append(self.month)
        if self.doc_ids:
            parts.append(f"{alias}.doc_id IN ({','.join('?' * len(self.doc_ids))})")
            args += sorted(self.doc_ids)
        if self.author:
            parts.append(f"{alias}.authors LIKE ?")
            args.append(f"%{self.author}%")
        if self.wg:
            parts.append(f"lower({alias}.wg) = ?")
            args.append(self.wg.lower())
        if self.current_only:
            parts.append(f"({alias}.obsoleted_by IS NULL OR {alias}.obsoleted_by = '')")
        return (" AND ".join(parts) or "1=1"), args

    def matches(self, doc: dict) -> bool:
        """Same rules as to_sql, in Python (used by tests and the evaluator)."""
        if self.doc_types and doc.get("doc_type") not in self.doc_types:
            return False
        y = doc.get("year")
        if self.year_from is not None and (y is None or y < self.year_from):
            return False
        if self.year_to is not None and (y is None or y > self.year_to):
            return False
        if self.month is not None and doc.get("month") != self.month:
            return False
        if self.doc_ids and doc.get("doc_id") not in self.doc_ids:
            return False
        if self.author and self.author.lower() not in (doc.get("authors") or "").lower():
            return False
        if self.wg and (doc.get("wg") or "").lower() != self.wg.lower():
            return False
        if self.current_only and doc.get("obsoleted_by"):
            return False
        return True

    def describe(self) -> str:
        bits = []
        if self.doc_types:
            bits.append("type=" + "|".join(sorted(self.doc_types)))
        if self.year_from is not None or self.year_to is not None:
            bits.append(f"years={self.year_from or '...'}-{self.year_to or '...'}")
        if self.month:
            bits.append(f"month={self.month}")
        if self.doc_ids:
            bits.append("doc=" + ",".join(sorted(self.doc_ids)))
        if self.author:
            bits.append(f"author~{self.author}")
        if self.wg:
            bits.append(f"wg={self.wg}")
        if self.current_only:
            bits.append("current only")
        return ", ".join(bits) or "none"


def parse_question(q: str) -> tuple[Filter, str]:
    """Pull exact filters out of a question. Returns (filter, the question with those phrases removed)."""
    f = Filter()
    text = q

    def cut(m):
        nonlocal text
        text = text.replace(m.group(0), " ", 1)

    for m in re.finditer(r"\bRFC[\s-]?(\d{1,5})\b", q, re.I):
        f.doc_ids.add(f"RFC{int(m.group(1))}")

    for pat, types in _TYPE_PHRASES:
        m = re.search(rf"\b(?:{pat})\b", text, re.I)
        if m:
            f.doc_types |= types
            cut(m)

    m = re.search(rf"\b(?:between|from)\s+{_YEAR}\s+(?:and|to|-)\s+{_YEAR}\b", text, re.I)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        f.year_from, f.year_to = min(a, b), max(a, b)
        cut(m)
    else:
        m = re.search(rf"\b(?:since|after)\s+{_YEAR}\b", text, re.I)
        if m:
            f.year_from = int(m.group(1)) + (1 if m.group(0).lower().startswith("after") else 0)
            cut(m)
        m = re.search(rf"\b(?:before|until|up to)\s+{_YEAR}\b", text, re.I)
        if m:
            f.year_to = int(m.group(1)) - (1 if m.group(0).lower().startswith("before") else 0)
            cut(m)
        m = re.search(rf"\b(?:in|during|published in|of)\s+({'|'.join(MONTHS)})\s+{_YEAR}\b", text, re.I)
        if m:
            f.month = MONTHS[m.group(1).lower()]
            f.year_from = f.year_to = int(m.group(2))
            cut(m)
        elif f.year_from is None and f.year_to is None:
            m = re.search(rf"\b(?:in|during|published in|from|of)\s+{_YEAR}\b", text, re.I)
            if m:
                f.year_from = f.year_to = int(m.group(1))
                cut(m)

    m = re.search(r"\b(?:written|authored|co-authored|edited)\s+by\s+([A-Z][\w.'-]*(?:\s+[A-Z][\w'-]+)?)", text)
    if m:
        # match on the surname, the way the official index stores names ("R. Fielding")
        f.author = m.group(1).split()[-1]
        cut(m)

    # only "from/by/in the X working group" or "the X WG": "which working group produced..." is a question, not a filter
    m = re.search(r"\b(?:from|by|in)\s+the\s+([a-z0-9-]{2,20})\s+(?:working\s+group|WG)\b", text, re.I)
    if m:
        f.wg = m.group(1).lower()
        cut(m)

    m = re.search(r"\b(?:still current|currently valid|not obsoleted|not been obsoleted|non-obsolete)\b", text, re.I)
    if m:
        f.current_only = True
        cut(m)

    return f, re.sub(r"\s+", " ", text).strip()
