"""
HTML full-text page -> Document.

1. trafilatura (main-content extraction) in XML mode keeps headings (<head rend="h2">), paragraphs,
   lists and tables, and drops menus, cookie banners and related-article boxes.
2. Without trafilatura, or when it finds no heading: BeautifulSoup over <article> / <main>, splitting at
   h1-h4. Citation meta tags give title, abstract and keywords when the page has them.
"""
from __future__ import annotations

import logging
import re

from ..util import S
from . import taxonomy as TX
from .model import document, section

logging.getLogger("trafilatura").setLevel(logging.CRITICAL)   # "discarding data", "empty HTML tree": harmless noise


def _meta(soup, *names):
    for n in names:
        m = soup.find("meta", attrs={"name": n}) or soup.find("meta", attrs={"property": n})
        if m and m.get("content"):
            return m["content"]
    return ""


def _from_trafilatura(html: str):
    try:
        import trafilatura
        from lxml import etree
        x = trafilatura.extract(html, output_format="xml", include_tables=True, include_comments=False,
                                favor_recall=True)
    except Exception:
        return None
    if not x:
        return None
    root = etree.fromstring(x.encode("utf-8"), parser=etree.XMLParser(recover=True))
    main = root.find(".//main") if root.find(".//main") is not None else root
    secs, cur = [], {"h": "", "lvl": 1, "buf": []}
    objects = []
    for el in main.iter():
        tag = el.tag if isinstance(el.tag, str) else ""
        if tag == "head":
            if cur["buf"] or cur["h"]:
                secs.append(section(0, cur["h"], "\n".join(cur["buf"]), cur["lvl"]))
            rend = S(el.get("rend"))
            lvl = int(rend[1]) - 1 if re.fullmatch(r"h[2-6]", rend) else 1
            cur = {"h": " ".join(el.itertext()).strip(), "lvl": TX.heading_level(" ".join(el.itertext())) or max(lvl, 1),
                   "buf": []}
        elif tag in ("p", "item", "quote"):
            t = " ".join(el.itertext()).strip()
            if t:
                cur["buf"].append(t)
        elif tag == "table":
            rows = ["\t".join(" ".join(c.itertext()).strip() for c in r if isinstance(c.tag, str))
                    for r in el.iter("row")]
            objects.append({"kind": "table", "label": "", "caption": "", "text": "\n".join(rows)[:50000]})
    if cur["buf"] or cur["h"]:
        secs.append(section(0, cur["h"], "\n".join(cur["buf"]), cur["lvl"]))
    return secs, objects


def _from_soup(soup):
    art = soup.find("article") or soup.find("main") or soup.body or soup
    for t in art(["script", "style", "nav", "header", "footer", "aside", "form", "button"]):
        t.decompose()
    secs, cur = [], {"h": "", "lvl": 1, "buf": []}
    for el in art.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        if el.name in ("h1", "h2", "h3", "h4"):
            if cur["buf"] or cur["h"]:
                secs.append(section(0, cur["h"], "\n".join(cur["buf"]), cur["lvl"]))
            h = el.get_text(" ", strip=True)
            cur = {"h": h, "lvl": TX.heading_level(h) or max(int(el.name[1]) - 1, 1), "buf": []}
        else:
            t = el.get_text(" ", strip=True)
            if t:
                cur["buf"].append(t)
    if cur["buf"] or cur["h"]:
        secs.append(section(0, cur["h"], "\n".join(cur["buf"]), cur["lvl"]))
    return secs


def parse(content: bytes, work_id: str = "") -> dict | None:
    html = content.decode("utf-8", "replace")
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        return None
    title = _meta(soup, "citation_title", "dc.title", "og:title") or (soup.title.get_text(strip=True) if soup.title else "")
    abstract = _meta(soup, "citation_abstract", "dc.description", "description")
    kw = [k.strip() for k in re.split(r"[;,]", _meta(soup, "citation_keywords", "keywords")) if k.strip()][:40]
    lang = _meta(soup, "citation_language", "dc.language") or S((soup.html or {}).get("lang") if soup.html else "")
    got = _from_trafilatura(html)
    secs, objects = (got if got and sum(1 for s in got[0] if s["canonical"]) >= 2 else (_from_soup(soup), []))
    abs_sec = next((s for s in secs if s["canonical"] == "abstract"), None)
    if abs_sec and len(abs_sec["text"]) > len(abstract):
        abstract = abs_sec["text"]
    refs = [{"order": i, "text": s, "doi": (re.search(r"10\.\d{4,9}/[^\s\"<>]+", s) or [""])[0].rstrip(".,;)").lower(),
             "pmid": "", "year": None, "title": ""}
            for i, s in enumerate(t for sec in secs if sec["canonical"] == "references" for t in sec["text"].split("\n")
                                  if len(t) > 30)]
    secs = [s for s in secs if s["canonical"] not in ("abstract", "references")]
    return document(work_id, "html", title, abstract, lang, kw, secs, refs, objects, [])
