"""
PDF -> Document without GROBID: PyMuPDF with layout and font cues (the fallback, and the fast lane).

1. Lines with their font size, boldness, page and position (get_text("dict")).
2. Reading order for two-column pages: full-width blocks cut the page into bands; inside a band the
   left column is read before the right one.
3. Running headers / footers (same text at the top or bottom of many pages) and page numbers removed.
4. Body font size = the size carrying most characters. A line is a heading when it is short and
   (larger than the body, or bold, or numbered like "2.3 Tick collection", or in ALL CAPS) and either
   the taxonomy knows it or it looks like a heading (no final full stop, starts with a capital).
   A line the taxonomy knows ("Methods", "Results", "References") is a heading whatever its font.
5. Inline statements ("Funding: This work was ...", "Conflict of interest: none") start a back section.
6. Hyphenation at line ends is repaired. Levels come from numbering, else from font-size tiers.
"""
from __future__ import annotations

import collections
import re

from ..util import S
from . import taxonomy as TX
from .model import document, section

_NUMBERED = re.compile(r"^\s*(\d+(?:\.\d+){0,3})\.?\s+[A-ZÀ-ſ]")
_ROMAN = re.compile(r"^\s*([IVX]+)\.\s+[A-Z]")


def _lines(doc):
    out = []
    for pno, page in enumerate(doc):
        W, H = page.rect.width, page.rect.height
        d = page.get_text("dict")
        blocks = [b for b in d["blocks"] if b.get("type") == 0]
        full = [b for b in blocks if (b["bbox"][2] - b["bbox"][0]) > 0.6 * W]
        cuts = sorted(b["bbox"][1] for b in full)

        def band(b):
            return sum(c <= b["bbox"][1] + 1 for c in cuts)

        def col(b):
            return 0 if b in full else (0 if b["bbox"][0] < W * 0.45 else 1)

        for b in sorted(blocks, key=lambda b: (band(b), col(b), b["bbox"][1], b["bbox"][0])):
            for l in b["lines"]:
                spans = [s for s in l["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in l["spans"]).strip()
                size = max(s["size"] for s in spans)
                bold = all((s["flags"] & 16) or "bold" in s["font"].lower() for s in spans)
                out.append({"page": pno, "text": text, "size": round(size, 1), "bold": bold,
                            "y": l["bbox"][1] / H, "chars": len(text)})
    return out


def _drop_furniture(lines, n_pages):
    if n_pages < 3:
        return lines
    key = lambda t: re.sub(r"\d+", "#", t.lower())[:60]
    edge = [l for l in lines if l["y"] < 0.08 or l["y"] > 0.92]
    cnt = collections.Counter(key(l["text"]) for l in edge)
    rep = {k for k, c in cnt.items() if c >= max(3, 0.4 * n_pages)}
    return [l for l in lines if not ((l["y"] < 0.08 or l["y"] > 0.92) and (key(l["text"]) in rep or
                                     re.fullmatch(r"[\d\s\-–/]+|page \d+.*", l["text"].lower())))]


def _is_heading(l, body_size):
    t = l["text"]
    if len(t) > 120 or len(t.split()) > 16 or len(t) < 3:
        return None
    canon = TX.classify(t)
    if canon:
        return canon, True
    bigger = l["size"] >= body_size + 0.8
    numbered = bool(_NUMBERED.match(t) or _ROMAN.match(t))
    caps = t.isupper() and len(t) > 4 and len(t.split()) <= 8
    looks = not t.rstrip().endswith((".", ",", ";", ":")) and t[:1].isupper() or numbered
    if (bigger or l["bold"] or caps) and looks and (numbered or bigger or caps or (l["bold"] and len(t.split()) <= 10)):
        return None, True
    return None


def _is_cell(lines, i) -> bool:
    """Bold short lines inside tables: digits, %, units, or a run of other short lines around them."""
    t = lines[i]["text"]
    if re.search(r"%|\(\s*n\s*=|\b(mean|sd|total|n)\b\s*$|\d", t.lower()) and not _NUMBERED.match(t):
        return True
    near = [l for l in lines[max(0, i - 3):i + 4] if l is not lines[i]]
    return sum(len(l["text"]) < 25 for l in near) >= 5


def _merge_tiny(secs, min_chars: int = 80):
    """A 'section' of a few words under an unknown heading is a table cell or a label: fold it back."""
    out = []
    for s in secs:
        if out and not s["canonical"] and s["n_chars"] < min_chars:
            p = out[-1]
            p["text"] = (p["text"] + " " + s["heading"] + " " + s["text"]).strip()
            p["n_chars"], p["n_words"] = len(p["text"]), len(p["text"].split())
            continue
        out.append(s)
    return out


def parse(content: bytes, work_id: str = "") -> dict | None:
    try:
        import pymupdf as fitz
        fitz.TOOLS.mupdf_display_errors(False)        # broken colour profiles etc.: harmless, very noisy
    except ImportError:
        import fitz
    try:
        doc = fitz.open(stream=content, filetype="pdf")
    except Exception:
        return None
    lines = _drop_furniture(_lines(doc), doc.page_count)
    meta_title = S(doc.metadata.get("title")) if doc.metadata else ""
    doc.close()
    if not lines:
        return None
    sizes = collections.Counter()
    for l in lines:
        sizes[l["size"]] += l["chars"]
    body = sizes.most_common(1)[0][0]
    p0 = [l for l in lines if l["page"] == 0 and l["y"] < 0.5]
    big = max((l["size"] for l in p0), default=body)
    if re.match(r"(microsoft word|untitled)|.*\.(docx?|pdf|tex)$", meta_title.lower()):
        meta_title = ""
    title = " ".join(l["text"] for l in p0 if l["size"] == big and l["size"] > body)[:400] or meta_title
    head_sizes = sorted({l["size"] for l in lines if l["size"] >= body + 0.8}, reverse=True)

    def style(l):
        return (l["size"], l["bold"], l["text"].isupper())

    marks = []                                            # pass 1: heading candidates
    for i, l in enumerate(lines):
        h = _is_heading(l, body)
        if h and not h[0] and _is_cell(lines, i):
            h = None
        marks.append(h)
    top_styles = {style(l) for l, h in zip(lines, marks)
                  if h and h[0] in TX.BODY and TX.heading_level(l["text"]) in (None, 1)}

    secs, cur = [], {"heading": "", "canon": None, "level": 1, "buf": [], "source": "body"}

    def close():
        if cur["buf"] or cur["heading"]:
            txt = "\n".join(cur["buf"])
            txt = re.sub(r"(\w)-\n(\w)", r"\1\2", txt)
            secs.append(section(0, cur["heading"], txt.replace("\n", " "), cur["level"], cur["canon"], cur["source"]))

    last_top = None
    for l, h in zip(lines, marks):
        inline = None if h else TX.classify_prefix(l["text"])
        if h:
            close()
            canon = h[0]
            lvl = TX.heading_level(l["text"])
            if lvl is None:
                if canon:
                    lvl = 1
                elif style(l) in top_styles:
                    # a topic chapter of a review (after the introduction) is top level; a capitalised
                    # label inside results / discussion is a subsection
                    lvl = 2 if last_top in ("methods", "results", "results_discussion", "discussion",
                                            "case_report") else 1
                else:
                    lvl = head_sizes.index(l["size"]) + 1 if l["size"] in head_sizes[:3] else 2
            if lvl == 1 and canon:
                last_top = canon
            cur = {"heading": l["text"], "canon": canon, "level": lvl, "buf": [],
                   "source": "back" if canon in TX.BACK else "body"}
        elif inline:
            close()
            cur = {"heading": inline, "canon": inline, "level": 1, "buf": [l["text"]], "source": "back"}
        else:
            cur["buf"].append(l["text"])
    close()
    secs = _merge_tiny(secs)
    abstract = next((s["text"] for s in secs if s["canonical"] == "abstract"), "")
    refs_text = " ".join(s["text"] for s in secs if s["canonical"] == "references")
    refs = [{"order": i, "text": r.strip()[:2000], "doi": "", "pmid": "", "year": None, "title": ""}
            for i, r in enumerate(re.split(r"\s(?=\[\d+\]\s|\d{1,3}\.\s[A-Z])", refs_text)) if len(r.strip()) > 30]
    for r in refs:
        m = re.search(r"10\.\d{4,9}/[^\s\"<>]+", r["text"])
        r["doi"] = m.group(0).rstrip(".,;)").lower() if m else ""
        y = re.search(r"\b(19[5-9]\d|20[0-3]\d)\b", r["text"])
        r["year"] = int(y.group(1)) if y else None
    secs = [s for s in secs if s["canonical"] not in ("abstract", "references")]
    return document(work_id, "pymupdf", title, abstract, "", [], secs, refs, [], [])
