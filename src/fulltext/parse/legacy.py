"""Old section JSON (harvesters v1-v5: {"sections": [{type, title, text}], "refs": [...]}) -> Document.
Old types are mapped to the canonical ones; generic types ("section", "body", "back") are re-classified
from the heading, and subsections inherit through numbering."""
from __future__ import annotations

import json

from ..util import S, norm_doi
from . import taxonomy as TX
from .model import document, section

_OLD = {"software": "code_availability", "back": None, "section": None, "body": None, "title": "title"}


def parse(content: bytes, work_id: str = "") -> dict | None:
    try:
        d = json.loads(content)
    except Exception:
        return None
    secs, title, abstract = [], "", ""
    for s in d.get("sections", []):
        typ, head, text = S(s.get("type")), S(s.get("title")), S(s.get("text"))
        if typ == "title":
            title = text
            continue
        if typ == "abstract":
            abstract = text
            continue
        canon = _OLD.get(typ, typ if typ in TX.CANONICAL else None)
        canon = TX.classify(head) or canon
        secs.append(section(0, head, text, TX.heading_level(head) or 1, canon,
                            "back" if canon in TX.BACK else "body"))
    refs = [{"order": i, "text": S(r.get("text"))[:2000], "doi": norm_doi(r.get("doi")), "pmid": "", "year": None,
             "title": ""} for i, r in enumerate(d.get("refs", []))]
    return document(work_id, "legacy_json", title, abstract, S(d.get("language")), [], secs, refs, [], [])
