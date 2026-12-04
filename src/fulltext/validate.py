"""
Is this file really the full text of this paper?

Every downloaded file goes through one of these checks before it is stored:

    jats(content, title)   XML with a <body> holding real paragraphs (PMC also serves "no body" shells)
    pdf(content, title)    opens, has pages, has a text layer (else flagged scanned), right paper
    html(content, title)   "fulltext" (long main text with section headings) vs "abstract_page" vs
                           "paywall" / "challenge" (login wall, captcha, cookie wall)

The identity check compares the expected title with the top of the document (util.title_match).
util.identity() turns it into confirmed / uncertain / mismatch (language-aware, DOI in the text confirms).
Only "mismatch" rejects the file ("wrong_doc"); "uncertain" is kept and flagged in the manifest.
"""
from __future__ import annotations

import logging
import re

from .util import S, identity

MIN_JATS_BODY = 1500          # characters of paragraph text
MIN_HTML_FULLTEXT = 5000
_PAYWALL = re.compile(r"(access through your institution|purchase (this )?article|buy (this )?article|"
                      r"rent (this )?article|subscribe to (this )?journal|log ?in to (view|access)|"
                      r"sign in to (view|access|read)|get access|access options|"
                      r"you do not have access|institutional login|pay ?per ?view)", re.I)
_CHALLENGE = re.compile(r"(just a moment|checking your browser|enable javascript and cookies|captcha|"
                        r"are you a robot|access denied|request unsuccessful|cf-browser-verification)", re.I)
_HEADINGS = re.compile(r"\b(introduction|background|methods?|materials and methods|results|discussion|"
                       r"conclusions?|references|acknowledg)", re.I)

logging.getLogger("trafilatura").setLevel(logging.CRITICAL)   # "discarding data", "empty HTML tree": harmless noise


def _verdict(ok, reason="", **kw):
    return {"ok": ok, "reason": reason, **kw}


def jats(content: bytes, title: str = "", doi: str = "") -> dict:
    from lxml import etree
    try:
        txt = re.sub(rb"<!DOCTYPE[^>]*>", b"", content)
        root = etree.fromstring(txt, parser=etree.XMLParser(recover=True, resolve_entities=False, huge_tree=True))
    except Exception:
        return _verdict(False, "xml_unreadable")
    if root is None:
        return _verdict(False, "xml_unreadable")
    art = root if etree.QName(root).localname == "article" else next(iter(root.iter("{*}article", "article")), None)
    if art is None:
        return _verdict(False, "no_article")
    body = next(iter(art.iter("{*}body", "body")), None)
    paras = " ".join(" ".join(p.itertext()) for p in body.iter("{*}p", "p")) if body is not None else ""
    n = len(re.sub(r"\s+", " ", paras))
    t = next(iter(art.iter("{*}article-title", "article-title")), None)
    doc_title = " ".join(t.itertext()) if t is not None else ""
    tm, ident = identity(title, doc_title + " " + paras[:6000], doi) if title else (None, "unknown")
    if n < MIN_JATS_BODY:
        return _verdict(False, "jats_no_body", body_chars=n, title_match=tm, identity=ident)
    if ident == "mismatch":
        return _verdict(False, "wrong_doc", body_chars=n, title_match=tm, identity=ident)
    return _verdict(True, body_chars=n, title_match=tm, identity=ident)


def pdf(content: bytes, title: str = "", doi: str = "") -> dict:
    if not content.lstrip()[:1024].count(b"%PDF"):
        return _verdict(False, "not_pdf")
    try:
        import pymupdf as fitz
        fitz.TOOLS.mupdf_display_errors(False)        # broken colour profiles etc.: harmless, very noisy
    except ImportError:
        # cannot look inside: accept a non-trivial PDF, flag it unchecked
        return _verdict(len(content) > 20_000, "" if len(content) > 20_000 else "pdf_too_small",
                        pdf_pages=None, pdf_chars=None, pdf_scanned=None, title_match=None)
    try:
        doc = fitz.open(stream=content, filetype="pdf")
        pages = doc.page_count
        sample = "".join(doc[i].get_text() for i in range(min(pages, 4)))
        chars = sum(len(doc[i].get_text()) for i in range(min(pages, 40)))
        doc.close()
    except Exception:
        return _verdict(False, "pdf_unreadable")
    if pages == 0:
        return _verdict(False, "pdf_empty")
    scanned = chars / max(min(pages, 40), 1) < 200
    tm, ident = (None, "unknown") if scanned or not title else identity(title, sample, doi)
    q = dict(pdf_pages=pages, pdf_chars=chars, pdf_scanned=scanned, title_match=tm, identity=ident)
    if ident == "mismatch":
        return _verdict(False, "wrong_doc", **q)
    if pages <= 1 and chars < 3000 and not scanned:
        return _verdict(False, "pdf_one_page_stub", **q)
    return _verdict(True, **q)


def html_main_text(content: bytes) -> str:
    html = content.decode("utf-8", "replace")
    try:
        import trafilatura
        t = trafilatura.extract(html, include_comments=False, include_tables=True, favor_recall=True)
        if t:
            return t
    except Exception:
        pass
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "lxml")
        for t in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
            t.decompose()
        art = soup.find("article") or soup.find("main") or soup.body or soup
        return re.sub(r"\n{3,}", "\n\n", art.get_text("\n"))
    except Exception:
        return re.sub(r"<[^>]+>", " ", html)


def html(content: bytes, title: str = "", doi: str = "") -> dict:
    raw = content[:300_000].decode("utf-8", "replace")
    text = html_main_text(content)
    n = len(text)
    heads = len(set(m.lower() for m in _HEADINGS.findall(text)))
    tm, ident = identity(title, text[:8000] + " " + raw[:20000], doi) if title else (None, "unknown")
    if _CHALLENGE.search(raw[:20000]) and n < MIN_HTML_FULLTEXT:
        return _verdict(False, "bot_challenge", html_chars=n, html_kind="challenge", title_match=tm)
    if not (n >= MIN_HTML_FULLTEXT and heads >= 3):
        kind = "paywall" if _PAYWALL.search(raw) else "abstract_page"
        return _verdict(False, kind, html_chars=n, html_kind=kind, title_match=tm)
    if ident == "mismatch":
        return _verdict(False, "wrong_doc", html_chars=n, html_kind="other", title_match=tm, identity=ident)
    return _verdict(True, html_chars=n, html_kind="fulltext", title_match=tm, identity=ident)


def check(kind: str, content: bytes, title: str = "", doi: str = "") -> dict:
    fn = {"jats": jats, "pdf": pdf, "html": html}.get(kind)
    return fn(content, S(title), S(doi)) if fn else _verdict(False, f"kind_{kind}")
