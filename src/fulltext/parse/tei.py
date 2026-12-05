"""
GROBID TEI -> Document. GROBID turns a PDF into TEI with headings, numbering (@n), back-matter divs
(acknowledgement, funding, availability, annex), references (biblStruct) and figures/tables.

    grobid_pdf(pdf_bytes, url)   POST /api/processFulltextDocument -> TEI bytes (None on failure)
    parse(tei_bytes)             TEI -> Document
"""
from __future__ import annotations

import re

from lxml import etree

from ..util import S, norm_doi
from . import taxonomy as TX
from .model import document, section

NS = {"t": "http://www.tei-c.org/ns/1.0"}


LAST_ERROR = {"reason": ""}


def grobid_pdf(pdf: bytes, url: str, timeout: int = 180, session=None, token: str | None = None,
               tries: int = 3) -> bytes | None:
    """PDF -> TEI bytes, or None (reason in LAST_ERROR["reason"]: http_503, ConnectionError, ...).
    503 = GROBID busy (all its workers in use): waits and retries."""
    import time

    import requests
    s = session or requests
    reason = ""
    for i in range(tries):
        try:
            r = s.post(url.rstrip("/") + "/api/processFulltextDocument",
                       files={"input": ("paper.pdf", pdf, "application/pdf")},
                       data={"consolidateHeader": "0", "consolidateCitations": "0", "includeRawCitations": "1",
                             "segmentSentences": "0", "teiCoordinates": ""},
                       headers={"Accept": "application/xml", **({"Authorization": f"Bearer {token}"} if token else {})},
                       timeout=timeout)
            if r.status_code == 200 and b"<TEI" in r.content[:3000]:
                return r.content
            reason = f"http_{r.status_code}"
            if r.status_code in (204, 400, 500):     # 204: no content found; 400/500: this PDF cannot be read
                break
            time.sleep(2 * (i + 1))
        except requests.exceptions.RequestException as e:
            reason = type(e).__name__
            time.sleep(2 * (i + 1))
    LAST_ERROR["reason"] = reason
    return None


def _t(el) -> str:
    return re.sub(r"\s+", " ", " ".join(el.itertext())).strip() if el is not None else ""


def _x(el, path):
    return el.xpath(path, namespaces=NS)


def parse(content: bytes, work_id: str = "") -> dict | None:
    try:
        root = etree.fromstring(re.sub(rb"<\?xml[^>]*\?>", b"", content), parser=etree.XMLParser(recover=True, huge_tree=True))
    except Exception:
        return None
    if root is None:
        return None
    title = _t(next(iter(_x(root, "//t:teiHeader//t:titleStmt/t:title")), None))
    abs_el = next(iter(_x(root, "//t:profileDesc/t:abstract")), None)
    abstract = "\n".join(_t(p) for p in _x(abs_el, ".//t:p")) if abs_el is not None else ""
    keywords = [_t(k) for k in _x(root, "//t:profileDesc//t:keywords/t:term")][:40]
    lang = S(next(iter(_x(root, "//t:teiHeader/@xml:lang")), ""))
    funders = [{"name": _t(next(iter(_x(f, ".//t:orgName")), f))[:300], "funder_id": "",
                "award": "; ".join(_t(i) for i in _x(f, ".//t:idno"))[:200]} for f in _x(root, "//t:titleStmt/t:funder")]
    secs, objects, refs = [], [], []

    def add_div(div, source, default=None):
        head = next(iter(_x(div, "t:head")), None)
        h = _t(head)
        n = S(head.get("n")) if head is not None else ""
        lvl = (n.count(".") + 1) if re.fullmatch(r"\d+(\.\d+)*\.?", n.rstrip(".")) else (TX.heading_level(h) or 1)
        text = "\n".join(_t(p) for p in _x(div, "t:p | t:list | t:formula"))
        canon = TX.classify(h) or default
        if not h and text and source == "back":
            canon = canon or TX.classify_prefix(text)
        secs.append(section(0, f"{n} {h}".strip(), text, lvl, canon, source))

    for div in _x(root, "//t:text/t:body/t:div"):
        add_div(div, "body")
    back_types = {"acknowledgement": "acknowledgements", "funding": "funding", "availability": "data_availability",
                  "annex": None, "conflict": "conflicts", "contribution": "author_contrib"}
    for div in _x(root, "//t:text/t:back/t:div"):
        typ = S(div.get("type"))
        if typ == "references":
            continue
        inner = _x(div, "t:div")
        if inner:
            for d in inner:
                add_div(d, "back", back_types.get(typ))
        else:
            add_div(div, "back", back_types.get(typ, None))
    for b in _x(root, "//t:back//t:listBibl/t:biblStruct"):
        doi = norm_doi(_t(next(iter(_x(b, ".//t:idno[@type='DOI']")), None)))
        when = S(next(iter(_x(b, ".//t:imprint/t:date/@when")), ""))
        yr = re.match(r"(1[6-9]\d\d|20\d\d)", when)
        raw = _t(next(iter(_x(b, ".//t:note[@type='raw_reference']")), None))
        refs.append({"order": len(refs), "text": (raw or _t(b))[:2000], "doi": doi, "pmid": "",
                     "year": int(yr.group(1)) if yr else None,
                     "title": _t(next(iter(_x(b, "t:analytic/t:title")), None))[:500]})
    for f in _x(root, "//t:text//t:figure"):
        kind = "table" if S(f.get("type")) == "table" else "figure"
        rows = ["\t".join(_t(c) for c in _x(r, "t:cell")) for r in _x(f, ".//t:row")]
        objects.append({"kind": kind, "label": _t(next(iter(_x(f, "t:label")), None))[:80],
                        "caption": (_t(next(iter(_x(f, "t:head")), None)) + " " +
                                    _t(next(iter(_x(f, "t:figDesc")), None))).strip()[:4000],
                        "text": "\n".join(rows)[:50000]})
    return document(work_id, "grobid_tei", title, abstract, lang, keywords, secs, refs, objects, funders)
