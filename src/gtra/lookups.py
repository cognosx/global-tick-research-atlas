"""
External metadata lookups shared by 02b (document types) and 02c (abstracts).

Every fetcher returns a DataFrame and is cached per source in LOOKUP_DIR
(`<source>.parquet` = what was found, `<source>__asked.parquet` = every key asked,
found or not), so a re-run never asks the same thing twice and both notebooks
reuse each other's calls.

Free and fast (batch)            keys
  pubmed_efetch      PMID         NCBI_API_KEY (optional, 3 -> 10 req/s)
  ncbi_doi_to_pmid   DOI          NCBI_API_KEY (optional)
  s2_batch           DOI/PMID/MAG S2_API_KEY (optional, 1 -> more req/s)
  crossref_batch     DOI          none (polite pool with mailto)
  europepmc_doi      DOI          none
  datacite           DOI          none (Zenodo, figshare, Dryad...)
  openaire_doi       DOI          none
Keyed (free registration)
  lens_doi           DOI          LENS_TOKEN
  core_doi           DOI          CORE_API_KEY (works without, slowly)
  openalex_grobid    OpenAlex ID  OPENALEX_API_KEY, 100 credits per file (~1,000/day free)
Slow (one request per record, title search)
  europepmc_title, s2_title_match, crossref_title, core_title, cinii_title (experimental)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

LOOKUP_DIR: Path | None = None          # set in the notebook, e.g. PRE / "lookups"
EMAIL = "cognosxx@gmail.com"
UA = f"GTRA/1.0 (https://github.com/cognosx/global-tick-research-atlas; mailto:{EMAIL})"


def S(x) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except (TypeError, ValueError):
        pass
    return str(x)


def norm_doi(d) -> str:
    d = S(d).strip().lower()
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", d)
    return d if d.startswith("10.") else ""


def norm_pmid(p) -> str:
    m = re.search(r"(\d{4,9})\s*$", S(p))
    return m.group(1) if m else ""


_TAG = re.compile(r"<[^>]+>")


def clean_text(t) -> str:
    t = _TAG.sub(" ", S(t))
    t = re.sub(r"&lt;|&gt;|&amp;|&nbsp;|&#\d+;", " ", t)
    t = re.sub(r"^\s*(abstract|summary|résumé|resumen|resumo|zusammenfassung|аннотация)\s*[:.\-]?\s*", "",
               t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip()


def _session():
    import requests
    s = requests.Session()
    s.headers["User-Agent"] = UA
    return s


def _get_json(sess, url, params=None, headers=None, method="GET", body=None, tries=5, timeout=60, form=None):
    """Answer as JSON/text; {} when the source says 'not found' (404); None when the call FAILED
    (network error, refused, still 429/5xx after retries). Fetchers mark failed keys with _fail()
    so `cached` does not record them as asked: they are retried on the next run."""
    for a in range(tries):
        try:
            if method == "POST":
                r = sess.post(url, params=params, json=body, data=form, headers=headers, timeout=timeout)
            else:
                r = sess.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                wait = float(r.headers.get("Retry-After", 0) or 0) or min(2 ** a * 2, 60)
                time.sleep(wait)
                continue
            if r.status_code == 404:
                return {}
            if r.status_code == 400:            # malformed request (e.g. odd DOI): retrying will not help
                return None
            r.raise_for_status()
            return r.json() if "json" in r.headers.get("Content-Type", "") or r.text[:1] in "[{" else r.text
        except Exception as e:  # pragma: no cover - network
            if a == tries - 1:
                print(f"  [http] {url[:60]}: {type(e).__name__}: {str(e)[:100]}", file=sys.stderr)
            time.sleep(min(2 ** a, 30))
    return None


import threading as _th
_FAILED: set = set()
_FLOCK = _th.Lock()


def _fail(keys) -> None:
    with _FLOCK:
        _FAILED.update(keys)


def _chunks(xs: list, n: int):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


# --------------------------------------------------------------------------- cache
def reask_missing(name: str, key_col: str) -> int:
    """Forget 'asked' keys that have no result (e.g. asked during an outage before failures were
    tracked), so the next call asks them again. Returns how many were forgotten."""
    d = Path(LOOKUP_DIR)
    f_res, f_ask = d / f"{name}.parquet", d / f"{name}__asked.parquet"
    if not f_ask.exists():
        return 0
    asked = set(pd.read_parquet(f_ask)["key"])
    found = set(pd.read_parquet(f_res)[key_col].astype(str)) if f_res.exists() else set()
    keep = asked & found
    pd.DataFrame({"key": sorted(keep)}).to_parquet(f_ask, index=False)
    print(f"[{name}] {len(asked - keep):,} asked-but-not-found keys will be asked again")
    return len(asked - keep)


def cached(name: str, keys: Iterable[str], fetch: Callable[[list[str]], pd.DataFrame],
           key_col: str, save_every: int = 2000) -> pd.DataFrame:
    """Ask `fetch` only for keys never asked before; persist results + asked keys."""
    keys = [k for k in dict.fromkeys(S(k) for k in keys) if k]
    if LOOKUP_DIR is None:
        return fetch(keys) if keys else pd.DataFrame(columns=[key_col])
    d = Path(LOOKUP_DIR)
    d.mkdir(parents=True, exist_ok=True)
    f_res, f_ask = d / f"{name}.parquet", d / f"{name}__asked.parquet"
    res = pd.read_parquet(f_res) if f_res.exists() else pd.DataFrame(columns=[key_col])
    asked = set(pd.read_parquet(f_ask)["key"]) if f_ask.exists() else set()
    todo = [k for k in keys if k not in asked]
    print(f"[{name}] {len(keys):,} keys | {len(keys) - len(todo):,} already asked | {len(todo):,} to ask",
          file=sys.stderr)
    n_failed = 0
    for part in _chunks(todo, save_every):
        with _FLOCK:
            _FAILED.clear()
        new = fetch(part)
        if new is not None and len(new):
            res = pd.concat([res, new], ignore_index=True).drop_duplicates(key_col, keep="last")
        with _FLOCK:
            failed = set(_FAILED)
        asked.update(k for k in part if k not in failed)
        n_failed += len(failed & set(part))
        res.to_parquet(f_res, index=False)
        pd.DataFrame({"key": sorted(asked)}).to_parquet(f_ask, index=False)
    if n_failed:
        print(f"[{name}] {n_failed:,} keys FAILED (network/refused): not cached, re-run to retry", file=sys.stderr)
    return res[res[key_col].astype(str).isin(set(keys))].copy() if len(res) else res


# =========================================================================== #
# FAST, BATCH                                                                 #
# =========================================================================== #
def _pubmed_efetch(pmids: list[str], api_key=None) -> pd.DataFrame:
    sess = _session()
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    rows = []
    for k, ch in enumerate(_chunks(pmids, 200)):
        data = {"db": "pubmed", "id": ",".join(ch), "retmode": "xml", "tool": "gtra", "email": EMAIL}
        if api_key:
            data["api_key"] = api_key
        txt = None
        for a in range(5):
            try:
                r = sess.post(url, data=data, timeout=90)
                if r.status_code == 429:
                    time.sleep(2 + 2 * a)
                    continue
                r.raise_for_status()
                txt = r.content
                break
            except Exception:
                time.sleep(1 + a)
        if not txt:
            _fail(ch)
        if txt:
            root = ET.fromstring(txt)
            for art in root.iter("PubmedArticle"):
                pid = S(art.findtext(".//MedlineCitation/PMID"))
                parts = []
                for t in art.iter("AbstractText"):
                    s = "".join(t.itertext()).strip()
                    lab = t.get("Label")
                    parts.append(f"{lab}: {s}" if lab and s else s)
                other = [" ".join("".join(t.itertext()).split()) for t in art.iter("OtherAbstract")]
                pubtypes = [S(p.text) for p in art.iter("PublicationType")]
                doi = ""
                for aid in art.iter("ArticleId"):
                    if aid.get("IdType") == "doi":
                        doi = norm_doi(aid.text)
                lang = [S(l.text) for l in art.iter("Language")]
                rows.append({"pmid": pid, "pm_title": " ".join(S(art.findtext(".//ArticleTitle")).split()),
                             "pm_abstract": " ".join(p for p in parts if p) or (other[0] if other else ""),
                             "pm_pubtypes": "|".join(pubtypes), "pm_doi": doi, "pm_lang": "|".join(lang),
                             "pm_year": S(art.findtext(".//PubDate/Year")) or S(art.findtext(".//ArticleDate/Year"))})
        time.sleep(0.11 if api_key else 0.35)
        if k % 25 == 0:
            print(f"  [pubmed] {min((k + 1) * 200, len(pmids)):,}/{len(pmids):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["pmid", "pm_title", "pm_abstract", "pm_pubtypes", "pm_doi", "pm_lang", "pm_year"])


def pubmed_efetch(pmids, api_key=None) -> pd.DataFrame:
    """Title, abstract, publication types, DOI, language for each PMID."""
    keys = [norm_pmid(p) for p in pmids]
    return cached("pubmed_efetch", keys, lambda ks: _pubmed_efetch(ks, api_key), "pmid")


def _ncbi_doi_to_pmid(dois: list[str], api_key=None) -> pd.DataFrame:
    sess = _session()
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    rows = []
    for k, ch in enumerate(_chunks(dois, 50)):
        term = " OR ".join(f'"{d}"[doi]' for d in ch)
        p = {"db": "pubmed", "term": term, "retmax": 200, "retmode": "json", "tool": "gtra", "email": EMAIL}
        if api_key:
            p["api_key"] = api_key
        j = _get_json(sess, base + "esearch.fcgi", params=p)
        if j is None:
            _fail(ch)
        ids = (j or {}).get("esearchresult", {}).get("idlist", []) if isinstance(j, dict) else []
        time.sleep(0.11 if api_key else 0.35)
        if ids:
            p2 = {"db": "pubmed", "id": ",".join(ids), "retmode": "json", "tool": "gtra", "email": EMAIL}
            if api_key:
                p2["api_key"] = api_key
            s = _get_json(sess, base + "esummary.fcgi", params=p2) or {}
            for pid in (s.get("result", {}) or {}).get("uids", []):
                for a in s["result"][pid].get("articleids", []):
                    if a.get("idtype") == "doi" and norm_doi(a.get("value")) in ch:
                        rows.append({"doi": norm_doi(a["value"]), "pmid": pid})
            time.sleep(0.11 if api_key else 0.35)
        if k % 40 == 0:
            print(f"  [ncbi doi->pmid] {min((k + 1) * 50, len(dois)):,}/{len(dois):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["doi", "pmid"])


def ncbi_doi_to_pmid(dois, api_key=None) -> pd.DataFrame:
    return cached("ncbi_doi_to_pmid", [norm_doi(d) for d in dois], lambda ks: _ncbi_doi_to_pmid(ks, api_key), "doi")


S2_FIELDS = "title,year,abstract,tldr,publicationTypes,externalIds,venue"


def _s2_batch(ids: list[str], key=None) -> pd.DataFrame:
    sess = _session()
    h = {"x-api-key": key} if key else None
    rows = []
    for k, ch in enumerate(_chunks(ids, 500)):
        j = _get_json(sess, "https://api.semanticscholar.org/graph/v1/paper/batch", method="POST",
                      params={"fields": S2_FIELDS}, body={"ids": ch}, headers=h)
        if j is None:
            _fail(ch)
        for asked, p in zip(ch, j if isinstance(j, list) else []):
            if not p:
                continue
            rows.append({"s2_key": asked, "s2_id": p.get("paperId"), "s2_title": S(p.get("title")),
                         "s2_year": p.get("year"), "s2_abstract": S(p.get("abstract")),
                         "s2_tldr": S((p.get("tldr") or {}).get("text")),
                         "s2_types": "|".join(p.get("publicationTypes") or []), "s2_venue": S(p.get("venue")),
                         "s2_doi": norm_doi((p.get("externalIds") or {}).get("DOI"))})
        time.sleep(0.35 if key else 1.1)
        if k % 10 == 0:
            print(f"  [s2 batch] {min((k + 1) * 500, len(ids)):,}/{len(ids):,} -> {len(rows):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["s2_key", "s2_id", "s2_title", "s2_year", "s2_abstract", "s2_tldr",
                                       "s2_types", "s2_venue", "s2_doi"])


def s2_batch(ids, key=None) -> pd.DataFrame:
    """ids like 'DOI:10.x', 'PMID:123', 'MAG:456'."""
    return cached("s2_batch", ids, lambda ks: _s2_batch(ks, key), "s2_key")


def requests_quote(doi: str) -> str:
    from urllib.parse import quote
    return quote(doi, safe="/")


def _crossref_batch(dois: list[str]) -> pd.DataFrame:
    sess = _session()
    rows = []
    for k, ch in enumerate(_chunks(dois, 40)):
        flt = ",".join(f"doi:{d}" for d in ch)
        j = _get_json(sess, "https://api.crossref.org/works",
                      params={"filter": flt, "rows": 100, "mailto": EMAIL,
                              "select": "DOI,title,abstract,type,subtype,issued,language"})
        items = ((j or {}).get("message", {}) or {}).get("items", []) if isinstance(j, dict) else []
        if j is None:                                   # one bad DOI breaks the whole filter: go one by one
            items = []
            for d in ch:
                one = _get_json(sess, "https://api.crossref.org/works/" + requests_quote(d), params={"mailto": EMAIL}, tries=3)
                if one is None:
                    _fail([d])
                elif isinstance(one, dict) and one.get("message"):
                    items.append(one["message"])
                time.sleep(0.05)
        for it in items:
            yr = ((it.get("issued") or {}).get("date-parts") or [[None]])[0][0]
            rows.append({"doi": norm_doi(it.get("DOI")), "cr_title": S((it.get("title") or [""])[0]),
                         "cr_abstract": clean_text(it.get("abstract")), "cr_type": S(it.get("type")),
                         "cr_subtype": S(it.get("subtype")), "cr_year": yr, "cr_lang": S(it.get("language"))})
        time.sleep(0.1)
        if k % 50 == 0:
            print(f"  [crossref] {min((k + 1) * 40, len(dois)):,}/{len(dois):,} -> {len(rows):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["doi", "cr_title", "cr_abstract", "cr_type", "cr_subtype", "cr_year", "cr_lang"])


def crossref_batch(dois) -> pd.DataFrame:
    return cached("crossref", [norm_doi(d) for d in dois], _crossref_batch, "doi")


def _europepmc_doi(dois: list[str]) -> pd.DataFrame:
    sess = _session()
    rows = []
    for k, ch in enumerate(_chunks(dois, 10)):
        q = "DOI:(" + " OR ".join(f'"{d}"' for d in ch) + ")"
        # searchPOST: the query goes in the body, not the URL (long GET queries get refused)
        j = _get_json(sess, "https://www.ebi.ac.uk/europepmc/webservices/rest/searchPOST", method="POST",
                      form={"query": q, "resultType": "core", "format": "json", "pageSize": 100})
        if j is None:
            _fail(ch)
            time.sleep(5)
        for r in ((j or {}).get("resultList", {}) or {}).get("result", []) if isinstance(j, dict) else []:
            rows.append({"doi": norm_doi(r.get("doi")), "ep_title": S(r.get("title")),
                         "ep_abstract": clean_text(r.get("abstractText")), "ep_source": S(r.get("source")),
                         "ep_pmid": S(r.get("pmid")), "ep_year": S(r.get("pubYear")),
                         "ep_pubtypes": "|".join((r.get("pubTypeList") or {}).get("pubType", []) or [])})
        time.sleep(0.3)
        if k % 200 == 0:
            print(f"  [europepmc] {min((k + 1) * 10, len(dois)):,}/{len(dois):,} -> {len(rows):,}", file=sys.stderr)
    out = pd.DataFrame(rows, columns=["doi", "ep_title", "ep_abstract", "ep_source", "ep_pmid", "ep_year", "ep_pubtypes"])
    # several Europe PMC records can share a DOI (e.g. MED + AGR): keep the one with an abstract
    return out.assign(_l=out["ep_abstract"].str.len()).sort_values("_l").drop_duplicates("doi", keep="last").drop(columns="_l")


def europepmc_doi(dois) -> pd.DataFrame:
    return cached("europepmc_doi", [norm_doi(d) for d in dois], _europepmc_doi, "doi")


def _datacite(dois: list[str]) -> pd.DataFrame:
    sess = _session()
    rows = []
    for k, d in enumerate(dois):
        j = _get_json(sess, f"https://api.datacite.org/dois/{d}")
        if j is None:
            _fail([d])
        a = ((j or {}).get("data") or {}).get("attributes", {}) if isinstance(j, dict) else {}
        if a:
            desc = [x.get("description") for x in a.get("descriptions") or [] if x.get("description")]
            abs_ = [x.get("description") for x in a.get("descriptions") or []
                    if x.get("descriptionType") == "Abstract" and x.get("description")]
            t = a.get("types") or {}
            rows.append({"doi": d, "dc_title": S(((a.get("titles") or [{}])[0]).get("title")),
                         "dc_abstract": clean_text((abs_ or desc or [""])[0]),
                         "dc_type_general": S(t.get("resourceTypeGeneral")), "dc_type": S(t.get("resourceType")),
                         "dc_year": a.get("publicationYear")})
        time.sleep(0.05)
        if k % 500 == 0:
            print(f"  [datacite] {k + 1:,}/{len(dois):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["doi", "dc_title", "dc_abstract", "dc_type_general", "dc_type", "dc_year"])


def datacite(dois) -> pd.DataFrame:
    return cached("datacite", [norm_doi(d) for d in dois], _datacite, "doi")


def _walk(o, key):
    """All values under `key` in a nested JSON (OpenAIRE search API is deeply nested)."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                yield v
            yield from _walk(v, key)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v, key)


def _txt(v) -> str:
    if isinstance(v, list):
        return " ".join(_txt(x) for x in v)
    if isinstance(v, dict):
        return S(v.get("$") or v.get("content") or "")
    return S(v)


def _openaire_doi(dois: list[str]) -> pd.DataFrame:
    sess = _session()
    rows = []
    for k, ch in enumerate(_chunks(dois, 20)):
        j = _get_json(sess, "https://api.openaire.eu/search/publications",
                      params={"doi": ",".join(ch), "format": "json", "size": 100})
        if j is None:
            _fail(ch)
        for res in _walk(j, "result") if j else []:
            items = res if isinstance(res, list) else [res]
            for it in items:
                if not isinstance(it, dict):
                    continue
                pids = [(_txt(p), p.get("@classid")) for p in
                        (lambda x: x if isinstance(x, list) else [x])(next(_walk(it, "pid"), []) or [])
                        if isinstance(p, dict)]
                doi = next((norm_doi(v) for v, c in pids if c == "doi" and norm_doi(v) in ch), "")
                if not doi:
                    continue
                desc = next(_walk(it, "description"), "")
                title = next(_walk(it, "title"), "")
                rows.append({"doi": doi, "oe_title": clean_text(_txt(title)), "oe_abstract": clean_text(_txt(desc))})
        time.sleep(0.25)
        if k % 100 == 0:
            print(f"  [openaire] {min((k + 1) * 20, len(dois)):,}/{len(dois):,} -> {len(rows):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["doi", "oe_title", "oe_abstract"]).drop_duplicates("doi")


def openaire_doi(dois) -> pd.DataFrame:
    return cached("openaire_doi", [norm_doi(d) for d in dois], _openaire_doi, "doi")


# =========================================================================== #
# KEYED                                                                       #
# =========================================================================== #
def _lens_doi(dois: list[str], token: str) -> pd.DataFrame:
    sess = _session()
    h = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    rows = []
    for k, ch in enumerate(_chunks(dois, 500)):
        body = {"query": {"terms": {"doi": ch}}, "size": 1000,
                "include": ["lens_id", "title", "abstract", "external_ids", "year_published", "publication_type"]}
        j = _get_json(sess, "https://api.lens.org/scholarly/search", method="POST", body=body, headers=h)
        if j is None:
            _fail(ch)
        for r in (j or {}).get("data", []) if isinstance(j, dict) else []:
            ids = {e.get("type"): e.get("value") for e in r.get("external_ids") or []}
            rows.append({"doi": norm_doi(ids.get("doi")), "ln_title": S(r.get("title")),
                         "ln_abstract": clean_text(r.get("abstract")), "ln_year": r.get("year_published"),
                         "ln_type": S(r.get("publication_type"))})
        time.sleep(1.1)
        print(f"  [lens] {min((k + 1) * 500, len(dois)):,}/{len(dois):,} -> {len(rows):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["doi", "ln_title", "ln_abstract", "ln_year", "ln_type"]).drop_duplicates("doi")


def lens_doi(dois, token) -> pd.DataFrame:
    if not token:
        print("[lens] no LENS_TOKEN: skipped (free for non-commercial use at lens.org)", file=sys.stderr)
        return pd.DataFrame(columns=["doi", "ln_title", "ln_abstract", "ln_year", "ln_type"])
    return cached("lens_doi", [norm_doi(d) for d in dois], lambda ks: _lens_doi(ks, token), "doi")


def _core_doi(dois: list[str], key=None) -> pd.DataFrame:
    sess = _session()
    h = {"Authorization": f"Bearer {key}"} if key else None
    rows = []
    n = 10 if not key else 25
    for k, ch in enumerate(_chunks(dois, n)):
        q = " OR ".join(f'doi:"{d}"' for d in ch)
        j = _get_json(sess, "https://api.core.ac.uk/v3/search/works", params={"q": q, "limit": 100 if key else 10},
                      headers=h)
        if j is None:
            _fail(ch)
        for r in (j or {}).get("results", []) if isinstance(j, dict) else []:
            d = norm_doi(r.get("doi"))
            if d in ch:
                rows.append({"doi": d, "co_title": S(r.get("title")), "co_abstract": clean_text(r.get("abstract")),
                             "co_year": r.get("yearPublished")})
        time.sleep(0.5 if key else 6.5)
        if k % 50 == 0:
            print(f"  [core] {min((k + 1) * n, len(dois)):,}/{len(dois):,} -> {len(rows):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["doi", "co_title", "co_abstract", "co_year"]).drop_duplicates("doi")


def core_doi(dois, key=None) -> pd.DataFrame:
    return cached("core_doi", [norm_doi(d) for d in dois], lambda ks: _core_doi(ks, key), "doi")


def _openalex_grobid(ids: list[str], key: str) -> pd.DataFrame:
    import gzip
    sess = _session()
    rows = []
    ns = {"t": "http://www.tei-c.org/ns/1.0"}
    for k, w in enumerate(ids):
        try:
            r = sess.get(f"https://content.openalex.org/works/{w}.grobid-xml", params={"api_key": key}, timeout=60)
            if r.status_code == 429:
                print("  [openalex grobid] daily credit limit reached: stop, resume tomorrow", file=sys.stderr)
                break
            if not r.ok and r.status_code != 404:
                _fail([w])
            if r.ok:
                raw = r.content
                if raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                root = ET.fromstring(raw)
                ab = root.find(".//t:profileDesc/t:abstract", ns)
                title = root.find(".//t:titleStmt/t:title", ns)
                txt = " ".join(" ".join(ab.itertext()).split()) if ab is not None else ""
                rows.append({"oa_id": w, "gx_title": " ".join(" ".join(title.itertext()).split()) if title is not None else "",
                             "gx_abstract": txt})
        except Exception:
            _fail([w])
        time.sleep(0.1)
        if k % 100 == 0:
            print(f"  [openalex grobid] {k + 1:,}/{len(ids):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["oa_id", "gx_title", "gx_abstract"])


def openalex_grobid(oa_ids, key, max_files: int = 900) -> pd.DataFrame:
    """Paid in credits (100 per file; a free key covers ~1,000/day). max_files caps one run."""
    if not key:
        print("[openalex grobid] no OPENALEX_API_KEY: skipped", file=sys.stderr)
        return pd.DataFrame(columns=["oa_id", "gx_title", "gx_abstract"])
    ids = list(dict.fromkeys(S(i) for i in oa_ids))
    if LOOKUP_DIR is not None and (Path(LOOKUP_DIR) / "openalex_grobid__asked.parquet").exists():
        asked = set(pd.read_parquet(Path(LOOKUP_DIR) / "openalex_grobid__asked.parquet")["key"])
        ids = [i for i in ids if i not in asked]
    return cached("openalex_grobid", ids[:max_files], lambda ks: _openalex_grobid(ks, key), "oa_id")


# =========================================================================== #
# SLOW: TITLE SEARCH (one request per record)                                 #
# =========================================================================== #
def _q(title: str, n: int = 25) -> str:
    return " ".join(re.sub(r"[^\w\s-]", " ", S(title)).split()[:n])


def _title_rows(recs: list[dict], one: Callable[[object, dict], dict | None], label: str, pause: float):
    sess = _session()
    rows = []
    for k, r in enumerate(recs):
        try:
            hit = one(sess, r)
            if hit:
                rows.append({"oa_id": r["oa_id"], **hit})
        except Exception:
            _fail([r["oa_id"]])
        time.sleep(pause)
        if k % 200 == 0:
            print(f"  [{label}] {k + 1:,}/{len(recs):,} -> {len(rows):,}", file=sys.stderr)
    return pd.DataFrame(rows)


def _need(j):
    if j is None:
        raise RuntimeError("request failed")
    return j


def _ep_title_one(sess, r):
    q = f'TITLE:"{_q(r["oa_title"], 20)}"'
    j = _need(_get_json(sess, "https://www.ebi.ac.uk/europepmc/webservices/rest/searchPOST", method="POST",
                        form={"query": q, "resultType": "core", "format": "json", "pageSize": 5}))
    res = ((j or {}).get("resultList", {}) or {}).get("result", []) if isinstance(j, dict) else []
    best = max(res, key=lambda x: len(S(x.get("abstractText"))), default=None)
    return best and {"t_title": S(best.get("title")), "t_abstract": clean_text(best.get("abstractText")),
                     "t_year": S(best.get("pubYear"))}


def _s2_title_one(sess, r, key=None):
    j = _get_json(sess, "https://api.semanticscholar.org/graph/v1/paper/search/match",
                  params={"query": _q(r["oa_title"]), "fields": "title,year,abstract"},
                  headers={"x-api-key": key} if key else None)
    if j is None:
        raise RuntimeError("request failed")
    d = ((j or {}).get("data") or [None])[0] if isinstance(j, dict) else None
    return d and {"t_title": S(d.get("title")), "t_abstract": S(d.get("abstract")), "t_year": d.get("year")}


def _cr_title_one(sess, r):
    j = _get_json(sess, "https://api.crossref.org/works",
                  params={"query.bibliographic": _q(r["oa_title"]), "rows": 3, "mailto": EMAIL,
                          "select": "DOI,title,abstract,issued"})
    _need(j)
    for it in ((j or {}).get("message", {}) or {}).get("items", []) if isinstance(j, dict) else []:
        if it.get("abstract"):
            yr = ((it.get("issued") or {}).get("date-parts") or [[None]])[0][0]
            return {"t_title": S((it.get("title") or [""])[0]), "t_abstract": clean_text(it["abstract"]), "t_year": yr}
    return None


def _core_title_one(sess, r, key=None):
    j = _get_json(sess, "https://api.core.ac.uk/v3/search/works",
                  params={"q": f'title:"{_q(r["oa_title"], 20)}"', "limit": 3},
                  headers={"Authorization": f"Bearer {key}"} if key else None)
    _need(j)
    for it in (j or {}).get("results", []) if isinstance(j, dict) else []:
        if it.get("abstract"):
            return {"t_title": S(it.get("title")), "t_abstract": clean_text(it["abstract"]), "t_year": it.get("yearPublished")}
    return None


def _cinii_title_one(sess, r, appid=None):
    """EXPERIMENTAL: CiNii Research OpenSearch (Japanese literature). Check the response format
    on a few records before trusting it; an appid may be required."""
    p = {"title": _q(r["oa_title"], 15), "format": "json", "count": 3}
    if appid:
        p["appid"] = appid
    j = _need(_get_json(sess, "https://cir.nii.ac.jp/opensearch/all", params=p))
    for it in (j or {}).get("items", []) if isinstance(j, dict) else []:
        d = it.get("description") or ""
        if d:
            return {"t_title": S(it.get("title")), "t_abstract": clean_text(d), "t_year": S(it.get("prism:publicationDate"))[:4]}
    return None


def title_search(source: str, recs: pd.DataFrame, key=None) -> pd.DataFrame:
    """recs: oa_id, oa_title. Cached per source; returns oa_id, t_title, t_abstract, t_year."""
    fns = {"europepmc_title": (_ep_title_one, 0.15), "s2_title": (lambda s, r: _s2_title_one(s, r, key), 0.35 if key else 1.1),
           "crossref_title": (_cr_title_one, 0.1), "core_title": (lambda s, r: _core_title_one(s, r, key), 0.5 if key else 6.5),
           "cinii_title": (lambda s, r: _cinii_title_one(s, r, key), 1.0)}
    fn, pause = fns[source]
    by_id = recs.set_index("oa_id")["oa_title"].to_dict()

    def fetch(ids):
        return _title_rows([{"oa_id": i, "oa_title": by_id[i]} for i in ids], fn, source, pause)
    out = cached(source, list(by_id), fetch, "oa_id")
    for c in ["t_title", "t_abstract", "t_year"]:
        if c not in out.columns:
            out[c] = None
    return out


# =========================================================================== #
# OpenAlex raw JSONL: fields we did not flatten (type_crossref)               #
# =========================================================================== #
def raw_fields(raw_dir: str | Path, fields=("type_crossref",)) -> pd.DataFrame:
    import gzip
    rows = []
    for f in sorted(Path(raw_dir).glob("part_*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                try:
                    w = json.loads(line)
                except Exception:
                    continue
                row = {"oa_id": S(w.get("id")).rsplit("/", 1)[-1]}
                for k in fields:
                    row[k] = w.get(k)
                rows.append(row)
    return pd.DataFrame(rows).drop_duplicates("oa_id")


# =========================================================================== #
# KEYWORDS: PubMed MeSH + author keywords; Europe PMC for DOIs without PMID   #
# =========================================================================== #
def _pubmed_terms(pmids: list[str], api_key=None) -> pd.DataFrame:
    """MeSH headings (indexer-assigned; '*' = major topic), author keywords, chemicals/substances."""
    sess = _session()
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    rows = []
    for k, ch in enumerate(_chunks(pmids, 200)):
        data = {"db": "pubmed", "id": ",".join(ch), "retmode": "xml", "tool": "gtra", "email": EMAIL}
        if api_key:
            data["api_key"] = api_key
        txt = None
        for a in range(5):
            try:
                r = sess.post(url, data=data, timeout=90)
                if r.status_code == 429:
                    time.sleep(2 + 2 * a)
                    continue
                r.raise_for_status()
                txt = r.content
                break
            except Exception:
                time.sleep(1 + a)
        if not txt:
            _fail(ch)
            continue
        for art in ET.fromstring(txt).iter("PubmedArticle"):
            pid = S(art.findtext(".//MedlineCitation/PMID"))
            mesh = []
            for mh in art.iter("MeshHeading"):
                dn = mh.find("DescriptorName")
                if dn is None:
                    continue
                major = dn.get("MajorTopicYN") == "Y" or any(q.get("MajorTopicYN") == "Y" for q in mh.iter("QualifierName"))
                mesh.append(("*" if major else "") + S(dn.text))
            kws = [" ".join("".join(kw.itertext()).split()) for kw in art.iter("Keyword")]
            chem = [S(c.findtext("NameOfSubstance")) for c in art.iter("Chemical")]
            rows.append({"pmid": pid, "pm_mesh": "|".join(m for m in mesh if m.strip("*")),
                         "pm_keywords": "|".join(k for k in kws if k), "pm_chemicals": "|".join(c for c in chem if c)})
        time.sleep(0.11 if api_key else 0.35)
        if k % 25 == 0:
            print(f"  [pubmed terms] {min((k + 1) * 200, len(pmids)):,}/{len(pmids):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["pmid", "pm_mesh", "pm_keywords", "pm_chemicals"])


def pubmed_terms(pmids, api_key=None) -> pd.DataFrame:
    return cached("pubmed_terms", [norm_pmid(p) for p in pmids], lambda ks: _pubmed_terms(ks, api_key), "pmid")


def _europepmc_terms(dois: list[str]) -> pd.DataFrame:
    sess = _session()
    rows = []
    for k, ch in enumerate(_chunks(dois, 10)):
        q = "DOI:(" + " OR ".join(f'"{d}"' for d in ch) + ")"
        j = _get_json(sess, "https://www.ebi.ac.uk/europepmc/webservices/rest/searchPOST", method="POST",
                      form={"query": q, "resultType": "core", "format": "json", "pageSize": 100})
        if j is None:
            _fail(ch)
            time.sleep(5)
        for r in ((j or {}).get("resultList", {}) or {}).get("result", []) if isinstance(j, dict) else []:
            kw = (r.get("keywordList") or {}).get("keyword", []) or []
            mh = [("*" if m.get("majorTopic_YN") == "Y" else "") + S(m.get("descriptorName"))
                  for m in ((r.get("meshHeadingList") or {}).get("meshHeading", []) or [])]
            rows.append({"doi": norm_doi(r.get("doi")), "ep_keywords": "|".join(S(x) for x in kw if S(x)),
                         "ep_mesh": "|".join(m for m in mh if m.strip("*"))})
        time.sleep(0.3)
        if k % 200 == 0:
            print(f"  [europepmc terms] {min((k + 1) * 10, len(dois)):,}/{len(dois):,}", file=sys.stderr)
    out = pd.DataFrame(rows, columns=["doi", "ep_keywords", "ep_mesh"])
    return out.assign(_l=out["ep_keywords"].str.len() + out["ep_mesh"].str.len()).sort_values("_l") \
        .drop_duplicates("doi", keep="last").drop(columns="_l")


def europepmc_terms(dois) -> pd.DataFrame:
    return cached("europepmc_terms", [norm_doi(d) for d in dois], _europepmc_terms, "doi")


# =========================================================================== #
# NCBI Taxonomy name lookup (online fallback for names outside the lexicon)    #
# =========================================================================== #
def _ncbi_names(names: list[str], api_key=None) -> pd.DataFrame:
    sess = _session()
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    rows = []
    for k, n in enumerate(names):
        p = {"db": "taxonomy", "term": f'"{n}"[All Names]', "retmode": "json", "tool": "gtra", "email": EMAIL}
        if api_key:
            p["api_key"] = api_key
        j = _get_json(sess, base + "esearch.fcgi", params=p)
        if j is None:
            _fail([n])
            continue
        ids = (j.get("esearchresult", {}) or {}).get("idlist", []) if isinstance(j, dict) else []
        row = {"query": n, "n_hits": len(ids), "taxid": "", "sci_name": "", "rank": "", "division": "", "common": "",
               "alternatives": ""}
        if ids:
            q = {"db": "taxonomy", "id": ",".join(ids[:5]), "retmode": "json", "tool": "gtra", "email": EMAIL}
            if api_key:
                q["api_key"] = api_key
            s = _get_json(sess, base + "esummary.fcgi", params=q) or {}
            res = s.get("result", {}) if isinstance(s, dict) else {}
            cands = [res[u] for u in res.get("uids", []) if u in res]
            exact = [c for c in cands if S(c.get("scientificname")).lower() == n.lower()] or cands
            exact.sort(key=lambda c: S(c.get("rank")) in ("subgenus", "no rank", "clade"))     # genus/species first
            best = exact[0] if exact else {}
            row["alternatives"] = ";".join(f"{S(c.get('scientificname'))}|{S(c.get('division'))}|{S(c.get('rank'))}|"
                                           f"{S(c.get('uid') or c.get('taxid'))}" for c in cands)
            row.update(taxid=S(best.get("uid") or best.get("taxid")), sci_name=S(best.get("scientificname")),
                       rank=S(best.get("rank")), division=S(best.get("division")), common=S(best.get("commonname")))
        rows.append(row)
        time.sleep(0.12 if api_key else 0.4)
        if k % 50 == 0:
            print(f"  [ncbi names] {k + 1:,}/{len(names):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["query", "n_hits", "taxid", "sci_name", "rank", "division", "common", "alternatives"])


GBIF_COLS = ["query", "gbif_key", "gbif_name", "canonical", "rank", "status", "match_type", "confidence", "kingdom",
             "phylum", "class", "order", "family", "genus"]


def _gbif_names(names: list[str]) -> pd.DataFrame:
    """GBIF Backbone Taxonomy (includes the Catalogue of Life; free, no key): best match for each name.
    gbif_name = the accepted name (a synonym gives its accepted species / genus)."""
    sess = _session()
    rows = []
    for k, n in enumerate(names):
        j = _get_json(sess, "https://api.gbif.org/v1/species/match", params={"name": n, "verbose": "false"})
        if j is None:
            _fail([n])
            continue
        j = j if isinstance(j, dict) else {}
        rank, status = S(j.get("rank")), S(j.get("status"))
        acc = S(j.get("canonicalName"))
        if status not in ("ACCEPTED", "DOUBTFUL", ""):        # synonym: its accepted name at the same rank
            acc = S(j.get("species") if rank in ("SPECIES", "SUBSPECIES") else j.get("genus") if rank == "GENUS" else acc) or acc
        rows.append({"query": n, "gbif_key": S(j.get("acceptedUsageKey") or j.get("usageKey")), "gbif_name": acc,
                     "canonical": S(j.get("canonicalName")), "rank": rank.lower(), "status": status,
                     "match_type": S(j.get("matchType")), "confidence": int(j.get("confidence") or 0),
                     **{c: S(j.get(c)) for c in ("kingdom", "phylum", "class", "order", "family", "genus")}})
        time.sleep(0.05)
        if k % 100 == 0:
            print(f"  [gbif names] {k + 1:,}/{len(names):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=GBIF_COLS)


def gbif_names(names) -> pd.DataFrame:
    """GBIF Backbone match for each name (cached like ncbi_names): second name authority, for names NCBI lacks
    (NCBI lists only taxa with sequences; many valid tick, host and parasite species have none)."""
    return cached("gbif_names", list(dict.fromkeys(S(n) for n in names if S(n))), _gbif_names, "query")


def ncbi_names(names, api_key=None) -> pd.DataFrame:
    """NCBI Taxonomy esearch [All Names] + esummary for each name (cached)."""
    return cached("ncbi_names", list(dict.fromkeys(S(n) for n in names if S(n))), lambda ks: _ncbi_names(ks, api_key), "query")
