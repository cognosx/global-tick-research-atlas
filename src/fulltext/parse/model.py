"""
The parsed-document model every parser returns (plain dicts, so they go straight into parquet).

Document
    work_id, parser, parser_version, language, title, abstract, keywords
    sections   [Section]            reading order
    references [Reference]
    objects    [Object]             tables and figures (caption, and table text as TSV)
    funders    [{name, award}]      structured funding (JATS funding-group, TEI funder)

Section
    order, level, heading, canonical, inherited, text, n_chars, n_words, source ("body" | "back" | "front" | "inline")

Reference
    order, text, doi, pmid, year, title

Object
    kind ("table" | "figure" | "supplementary"), label, caption, text
"""
from __future__ import annotations

import re

from ..util import S
from . import taxonomy as TX

PARSER_VERSION = "1.0"


def norm_space(t: str) -> str:
    return re.sub(r"[ \t ]+", " ", re.sub(r"\s*\n\s*", "\n", S(t))).strip()


def section(order, heading, text, level=1, canonical=None, source="body") -> dict:
    text = norm_space(text)
    return {"order": order, "level": level, "heading": norm_space(heading)[:300],
            "canonical": canonical if canonical is not None else TX.classify(heading),
            "inherited": False, "text": text, "n_chars": len(text), "n_words": len(text.split()),
            "source": source}


def document(work_id, parser, title="", abstract="", language="", keywords=None, sections=None,
             references=None, objects=None, funders=None) -> dict:
    secs = [s for s in TX.propagate(sections or []) if s["text"]]     # empty parents typed their children
    for i, s in enumerate(secs):
        s["order"] = i
    return {"work_id": work_id, "parser": parser, "parser_version": PARSER_VERSION, "language": S(language),
            "title": norm_space(title), "abstract": norm_space(abstract), "keywords": keywords or [],
            "sections": secs, "references": references or [], "objects": objects or [], "funders": funders or []}


CORE = ("introduction", "methods", "results", "discussion")


def quality(doc: dict) -> dict:
    """How well the document was split: which core parts exist, how much text is unlabelled."""
    if not doc:
        return {"q_score": 0.0}
    secs = doc["sections"]
    cats = {s["canonical"] for s in secs}
    body = [s for s in secs if s["source"] != "front"]
    chars = sum(s["n_chars"] for s in body)
    other = sum(s["n_chars"] for s in body if s["canonical"] == "other")
    has = {f"has_{c}": c in cats or (c in ("results", "discussion") and "results_discussion" in cats) for c in CORE}
    score = (sum(has.values()) / 4) * 0.7 + (1 - other / chars if chars else 0) * 0.2 + (0.1 if doc["references"] else 0)
    return {**has, "has_abstract": bool(doc["abstract"]), "has_funding": "funding" in cats or bool(doc["funders"]),
            "has_data_availability": "data_availability" in cats, "has_ethics": "ethics" in cats,
            "has_conflicts": "conflicts" in cats, "body_chars": chars, "other_share": round(other / chars, 3) if chars else None,
            "n_sections": len(secs), "n_references": len(doc["references"]), "n_tables":
            sum(o["kind"] == "table" for o in doc["objects"]), "n_figures": sum(o["kind"] == "figure" for o in doc["objects"]),
            "q_score": round(score, 3)}
