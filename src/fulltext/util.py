"""Identifiers, file keys and small text helpers shared by every module."""
from __future__ import annotations

import hashlib
import re
import unicodedata

import pandas as pd


def S(x) -> str:
    """Any value -> clean string ('' for None / NaN / NA)."""
    if x is None or x is pd.NA:
        return ""
    if isinstance(x, float) and x != x:
        return ""
    return str(x).strip()


def norm_doi(x) -> str:
    d = S(x).lower()
    d = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", d)
    d = re.sub(r"^doi:\s*", "", d)
    d = d.strip().rstrip(".,;")
    return d if d.startswith("10.") and "/" in d else ""


def norm_pmid(x) -> str:
    s = S(x)
    s = re.sub(r"^https?://pubmed\.ncbi\.nlm\.nih\.gov/", "", s).strip("/")
    s = re.sub(r"\.0$", "", s)
    return s if s.isdigit() and s != "0" else ""


def norm_pmcid(x) -> str:
    s = S(x).upper().replace("PMCID:", "").strip()
    if s.startswith("HTTP"):
        # .../PMC123/... anywhere, or OpenAlex style https://www.ncbi.nlm.nih.gov/pmc/articles/123 (no prefix);
        # only NCBI / Europe PMC links count, never a DOI or publisher URL
        if not re.match(r"^HTTPS?://([A-Z0-9.-]*\.)?(NCBI\.NLM\.NIH\.GOV|EUROPEPMC\.ORG)/", s):
            return ""
        m = re.search(r"/(PMC\d+)(?=[/?#]|$)", s) or re.search(r"/ARTICLES/(\d+)(?=[/?#]|$)", s)
        s = (m.group(1) if m else "")
    if s.isdigit():
        s = "PMC" + s
    return s if re.fullmatch(r"PMC\d+", s) else ""


def norm_openalex(x) -> str:
    s = S(x).rsplit("/", 1)[-1].upper()
    return s if re.fullmatch(r"W\d+", s) else ""


def file_key(work_id) -> str:
    """A file-system-safe key for a work id (keeps OpenAlex ids readable: W123 -> W123)."""
    k = re.sub(r"[^A-Za-z0-9._-]+", "_", S(work_id).rsplit("/", 1)[-1] if S(work_id).startswith("http")
               else S(work_id)).strip("_")
    return k[:150] or "unknown"


def shard(key: str) -> str:
    """Two hex characters -> 256 sub-folders, so no folder holds tens of thousands of files."""
    return hashlib.sha1(key.encode()).hexdigest()[:2]


def sha1(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


_STOP = set("""a an and are as at be by for from in into is of on or the to with without within
via its their this that these those using use new study analysis based""".split())


def content_words(text: str) -> list[str]:
    t = strip_accents(S(text).lower())
    return [w for w in re.findall(r"[a-z0-9]+", t) if len(w) > 2 and w not in _STOP]


def title_match(expected_title: str, document_text: str, window: int = 6000) -> float | None:
    """Share of the expected title's content words found near the top of the document (0-1).
    None when the title is too short to judge. Used to catch a wrong PDF behind a right link."""
    words = list(dict.fromkeys(content_words(expected_title)))
    if len(words) < 4:
        return None
    head = set(content_words(S(document_text)[:window]))
    return round(sum(w in head for w in words) / len(words), 3)


def host_of(url: str) -> str:
    m = re.match(r"https?://([^/:]+)", S(url).lower())
    h = m.group(1) if m else ""
    return h[4:] if h.startswith("www.") else h


def now_iso() -> str:
    return pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


_EN = set("the of and in to for with on is are was were by from this that an as at be".split())


def english_share(text: str) -> float:
    toks = re.findall(r"[a-z]+", S(text).lower())
    return sum(t in _EN for t in toks) / len(toks) if toks else 0.0


def identity(expected_title: str, document_text: str, doi: str = "", window: int = 15000) -> tuple[float | None, str]:
    """(title_match, verdict) with verdict confirmed | uncertain | mismatch | unknown.
    mismatch only when both the expected title and the document look English and almost no title word
    is found and the DOI is absent: a translated title (OpenAlex often stores the English one for a
    Spanish or Portuguese paper) is 'uncertain', never 'mismatch'."""
    head = S(document_text)[:window]
    if doi and doi.lower() in head.lower():
        return title_match(expected_title, head, window), "confirmed"
    tm = title_match(expected_title, head, window)
    if tm is None:
        return None, "unknown"
    if tm >= 0.5:
        return tm, "confirmed"
    title_en = english_share(expected_title) > 0 or bool(re.fullmatch(r"[\x00-\x7f]*", S(expected_title)))
    doc_en = english_share(head[:4000]) >= 0.06
    if tm < 0.2 and title_en and doc_en:
        return tm, "mismatch"
    return tm, "uncertain"
