"""
JATS XML (PMC, Europe PMC, bioRxiv, many publishers) -> Document. The richest source: real section
tags, typed back matter, structured funding and references.

Read from the XML:
    front   article-title, abstract(s) (structured abstracts kept with their headings), kwd-group,
            funding-group (funder + award), author-notes footnotes (conflicts, contributions)
    body    every <sec>, nested, with @sec-type when present, else the heading; boxed text kept
    back    <ack>, <sec> (data availability, ethics...), <fn-group> typed footnotes, <notes>,
            <app-group>, <glossary> (abbreviations)
    other   <ref-list> (text, DOI, PMID, year, title), <table-wrap> (label, caption, table as TSV),
            <fig> (label, caption), <supplementary-material> (caption)
Tables and figures are removed from the section text and kept in objects, so methods text stays clean.
"""
from __future__ import annotations

import re

from lxml import etree

from ..util import S, norm_doi, norm_pmid
from . import taxonomy as TX
from .model import document, norm_space, section


def _ln(el) -> str:
    return etree.QName(el).localname if isinstance(el.tag, str) else ""


def _text(el) -> str:
    return re.sub(r"\s+", " ", " ".join(el.itertext())).strip() if el is not None else ""


def _kids(el, name):
    return [c for c in el if _ln(c) == name]


def _first(el, *path):
    cur = el
    for name in path:
        if cur is None:
            return None
        cur = next((c for c in cur.iter() if _ln(c) == name and c is not cur), None)
    return cur


def _table_tsv(tw) -> str:
    rows = []
    for tr in (e for e in tw.iter() if _ln(e) == "tr"):
        cells = [_text(c).replace("\t", " ") for c in tr if _ln(c) in ("td", "th")]
        if cells:
            rows.append("\t".join(cells))
    return "\n".join(rows)


def _sec_text(sec) -> str:
    """Paragraph-level text of a section without its subsections, tables or figures."""
    parts = []
    for c in sec:
        n = _ln(c)
        if n in ("sec", "title", "label", "table-wrap", "fig", "table-wrap-group", "fig-group",
                 "supplementary-material"):
            continue
        if n in ("p", "list", "disp-quote", "boxed-text", "def-list", "statement", "disp-formula", "speech"):
            parts.append(_text_no_objects(c))
    return "\n".join(p for p in parts if p)


def _text_no_objects(el) -> str:
    el = etree.fromstring(etree.tostring(el))
    for o in [e for e in el.iter() if _ln(e) in ("table-wrap", "fig", "supplementary-material")]:
        o.getparent().remove(o)
    return _text(el)


def _walk(sec, level, out, source):
    title = _first(sec, "title")
    title = title if title is not None and title.getparent() is sec else None
    head = _text(title) if title is not None else ""
    label = next((_text(c) for c in sec if _ln(c) == "label"), "")
    canon = TX.from_jats(sec.get("sec-type")) or TX.classify(head)
    out.append(section(len(out), f"{label} {head}".strip(), _sec_text(sec), level, canon, source))
    for sub in _kids(sec, "sec"):
        _walk(sub, level + 1, out, source)


def parse(content: bytes, work_id: str = "") -> dict | None:
    try:
        root = etree.fromstring(re.sub(rb"<!DOCTYPE[^>]*>", b"", content),
                                parser=etree.XMLParser(recover=True, resolve_entities=False, huge_tree=True))
    except Exception:
        return None
    if root is None:
        return None
    art = root if _ln(root) == "article" else next((e for e in root.iter() if _ln(e) == "article"), None)
    if art is None:
        return None
    front = next((c for c in art if _ln(c) == "front"), None)
    body = next((c for c in art if _ln(c) == "body"), None)
    back = next((c for c in art if _ln(c) == "back"), None)
    meta = _first(front, "article-meta") if front is not None else None
    secs, objects, funders, refs = [], [], [], []

    title = _text(_first(meta, "article-title")) if meta is not None else ""
    abstract = ""
    if meta is not None:
        abs_els = [a for a in meta.iter() if _ln(a) == "abstract" and not S(a.get("abstract-type")) in
                   ("graphical", "teaser", "toc")]
        main = next((a for a in abs_els if not a.get("abstract-type")), abs_els[0] if abs_els else None)
        if main is not None:
            sub = _kids(main, "sec")
            abstract = "\n".join(f"{_text(_first(s, 'title'))}: {_sec_text(s)}" for s in sub) if sub else _sec_text(main) or _text(main)
        for a in abs_els:
            if S(a.get("abstract-type")) in ("summary", "author-summary", "executive-summary", "precis"):
                secs.append(section(0, "Author summary", _text(a), 1, "highlights", "front"))
        for g in (e for e in meta.iter() if _ln(e) == "funding-group"):
            for ag in (e for e in g.iter() if _ln(e) == "award-group"):
                fs = _first(ag, "funding-source")
                fid = ""
                if fs is not None:
                    fs = etree.fromstring(etree.tostring(fs))
                    for iid in [e for e in fs.iter() if _ln(e) == "institution-id"]:
                        fid = fid or _text(iid)
                        iid.getparent().remove(iid)
                    fid = fid or S(fs.get("{http://www.w3.org/1999/xlink}href")) or S(fs.get("rid"))
                src = _text(fs) if fs is not None else ""
                m = re.search(r"10\.13039/\d+", src)
                if m:
                    fid, src = fid or m.group(0), src.replace(m.group(0), "").strip()
                aw = "; ".join(_text(e) for e in ag.iter() if _ln(e) == "award-id")
                if src or aw:
                    funders.append({"name": src[:300], "funder_id": fid[:120], "award": aw[:200]})
            stmt = next((e for e in g.iter() if _ln(e) == "funding-statement"), None)
            if stmt is not None:
                secs.append(section(0, "Funding", _text(stmt), 1, "funding", "front"))
        an = _first(meta, "author-notes")
        if an is not None:
            for fn in (e for e in an.iter() if _ln(e) == "fn"):
                c = TX.JATS_FN_TYPE.get(S(fn.get("fn-type")))
                if c:
                    secs.append(section(0, S(fn.get("fn-type")), _text(fn), 1, c, "front"))
    keywords = [_text(k) for k in (meta.iter() if meta is not None else []) if _ln(k) == "kwd"][:40]
    lang = S(art.get("{http://www.w3.org/XML/1998/namespace}lang"))

    if body is not None:
        top = _kids(body, "sec")
        loose = "\n".join(_text_no_objects(c) for c in body if _ln(c) in ("p", "list", "boxed-text"))
        if loose:
            secs.append(section(0, "", loose, 1, None if top else "other", "body"))
        for s in top:
            _walk(s, 1, secs, "body")
    if back is not None:
        for c in back:
            n = _ln(c)
            if n == "ack":
                secs.append(section(0, _text(_first(c, "title")) or "Acknowledgements", _text_no_objects(c), 1,
                                    "acknowledgements", "back"))
            elif n == "sec":
                _walk(c, 1, secs, "back")
            elif n in ("fn-group", "notes"):
                for fn in (e for e in c.iter() if _ln(e) in ("fn", "notes", "sec") and e is not c):
                    canon = (TX.JATS_FN_TYPE.get(S(fn.get("fn-type"))) or TX.from_jats(fn.get("notes-type") or
                             fn.get("sec-type")) or TX.classify(_text(_first(fn, "title"))) or
                             TX.classify_prefix(_text(fn)))
                    if canon:
                        secs.append(section(0, _text(_first(fn, "title")) or canon, _text(fn), 1, canon, "back"))
            elif n == "app-group":
                for app in _kids(c, "app"):
                    secs.append(section(0, _text(_first(app, "title")) or "Appendix", _text_no_objects(app), 1,
                                        "appendix", "back"))
            elif n == "glossary":
                secs.append(section(0, "Abbreviations", _text(c), 1, "abbreviations", "back"))
        for r in (e for e in back.iter() if _ln(e) == "ref"):
            doi = pmid = ""
            for pid in (e for e in r.iter() if _ln(e) == "pub-id"):
                t = S(pid.get("pub-id-type"))
                if t == "doi":
                    doi = norm_doi(_text(pid))
                elif t == "pmid":
                    pmid = norm_pmid(_text(pid))
            yr = (re.search(r"(1[6-9]\d\d|20\d\d)", _text(_first(r, "year"))) or
                  re.search(r"\b(1[89]\d\d|20[0-3]\d)\b", _text(r)))
            refs.append({"order": len(refs), "text": _text(r)[:2000], "doi": doi, "pmid": pmid,
                         "year": int(yr.group(1)) if yr else None,
                         "title": _text(_first(r, "article-title"))[:500]})
    for tw in (e for e in art.iter() if _ln(e) in ("table-wrap", "fig", "supplementary-material")):
        kind = {"table-wrap": "table", "fig": "figure"}.get(_ln(tw), "supplementary")
        objects.append({"kind": kind, "label": _text(_first(tw, "label"))[:80], "caption":
                        _text(_first(tw, "caption"))[:4000], "text": _table_tsv(tw)[:50000] if kind == "table" else ""})
    return document(work_id, "jats", title, norm_space(abstract), lang, keywords, secs, refs, objects, funders)
