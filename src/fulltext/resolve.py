"""
Where can each work's full text be found? Batched lookups first (cheap, fast), then ranked candidates.

Lookups (each cached in <store>/ids.parquet, so a rerun does not ask again unless refresh=True):

    openalex    50 works per call (by OpenAlex id or DOI): PMID, PMCID, OA status, licence,
                every location's pdf_url / landing_page_url / version
    idconv      NCBI PMC ID converter, 200 ids per call: DOI / PMID -> PMCID
    s2          Semantic Scholar batch, 500 per call: openAccessPdf (works without a key, slowly)
    unpaywall   one call per DOI: every OA location (not only the best one)
    crossref    one call per DOI: publisher full-text links (text-mining / similarity-checking)
    core        one call per DOI (needs CORE_API_KEY): repository copies
    epmc        Europe PMC search, 50 DOIs / PMIDs per query: PMCID, PMID, OA flag, open PDF links
                (the NCBI converter can refuse scripted clients; Europe PMC then does its job)
    pmclink     NCBI E-utilities elink pubmed -> pmc, 50 PMIDs per call: PMCIDs the others missed
    title       Europe PMC title search (near-exact title + year) for works with no DOI and no PMID;
                gives PMID / PMCID / DOI (max mode)
    preprints   the preprint of each work still without full text: Europe PMC "Preprint in" links (from
                Crossref) resolved to DOI and server (Research Square, bioRxiv, medRxiv, Preprints.org,
                Authorea, SSRN, OSF servers, SciELO Preprints, ...); in max mode also a preprint title search

Candidates are ranked so that the best format is tried first and a work stops as soon as it has one:
    PMC / Europe PMC / bioRxiv JATS  <  published PDF  <  accepted PDF  <  preprint PDF  <  landing page
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .net import Client
from .util import PREPRINT_SERVERS, S, host_of, norm_doi, norm_openalex, norm_pmcid, norm_pmid, now_iso, preprint_server

SERVICES = ["openalex", "idconv", "s2", "unpaywall", "crossref", "core", "epmc", "pmclink", "title", "preprints"]


def _chunks(xs, n):
    xs = list(xs)
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


# ---------------------------------------------------------------------------------------- lookups
def openalex(client: Client, rows: list[dict], api_key: str = "", mailto: str = "") -> dict[str, dict]:
    """rows: dicts with work_id, doi, openalex (W id or ''). Returns {work_id: info}."""
    out = {}
    sel = "id,doi,ids,title,publication_year,type,language,open_access,best_oa_location,locations"
    base = {"select": sel, "per-page": 50}
    if api_key:
        base["api_key"] = api_key
    elif mailto:
        base["mailto"] = mailto

    def fetch(filter_name, keys):
        r = client.get("https://api.openalex.org/works", params=base | {"filter": f"{filter_name}:" + "|".join(keys)})
        return r.json().get("results", []) if r.ok else None

    def info(w):
        ids = w.get("ids") or {}
        oa = w.get("open_access") or {}
        locs = []
        for l in (w.get("locations") or []):
            src = l.get("source") or {}
            locs.append({"pdf": S(l.get("pdf_url")), "landing": S(l.get("landing_page_url")),
                         "version": S(l.get("version")), "license": S(l.get("license")),
                         "is_oa": bool(l.get("is_oa")), "host": S(src.get("type")),
                         "name": S(src.get("display_name"))[:80]})
        best = w.get("best_oa_location") or {}
        return {"openalex": norm_openalex(w.get("id")), "doi": norm_doi(w.get("doi")),
                "pmid": norm_pmid(ids.get("pmid")), "pmcid": norm_pmcid(ids.get("pmcid")),
                "pmcid_raw": S(ids.get("pmcid")), "schema": 2,
                "title": S(w.get("title")), "year": w.get("publication_year"), "type": S(w.get("type")),
                "language": S(w.get("language")), "is_oa": bool(oa.get("is_oa")),
                "oa_status": S(oa.get("oa_status")), "license": S(best.get("license")),
                "version": S(best.get("version")), "locations": locs}

    by_oa = {r["openalex"]: r["work_id"] for r in rows if r.get("openalex")}
    for ch in _chunks(by_oa, 50):
        res = fetch("openalex", ch)
        for w in res or []:
            i = info(w)
            if i["openalex"] in by_oa:
                out[by_oa[i["openalex"]]] = i
    by_doi = {r["doi"]: r["work_id"] for r in rows if r.get("doi") and r["work_id"] not in out}
    for ch in _chunks(by_doi, 50):
        res = fetch("doi", ch)
        for w in res or []:
            i = info(w)
            if i["doi"] in by_doi:
                out[by_doi[i["doi"]]] = i
    return out


def idconv(client: Client, rows: list[dict], mailto: str, api_key: str = "") -> dict[str, dict]:
    """DOI / PMID -> PMCID with the NCBI converter (200 ids per call)."""
    out, ask = {}, {}
    for r in rows:
        k = r.get("pmid") or r.get("doi")
        if k and not r.get("pmcid"):
            ask[k.lower()] = r["work_id"]
    for ch in _chunks(ask, 200):
        p = {"ids": ",".join(ch), "format": "json", "tool": "sos-fulltext", "email": mailto}
        if api_key:
            p["api_key"] = api_key
        r = client.get("https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/", params=p)
        if r.status == "denied":
            print("  idconv     refused by NCBI from this machine: Europe PMC batches are used instead")
            return out
        if not r.ok:
            continue
        for rec in r.json().get("records", []):
            key = S(rec.get("requested-id")).lower()
            wid = ask.get(key) or ask.get(norm_doi(rec.get("doi"))) or ask.get(S(rec.get("pmid")))
            if wid and norm_pmcid(rec.get("pmcid")):
                out[wid] = {"pmcid": norm_pmcid(rec.get("pmcid")), "pmid": norm_pmid(rec.get("pmid")),
                            "doi": norm_doi(rec.get("doi"))}
    return out


def pmclink(client: Client, rows: list[dict], api_key: str = "", size: int = 50) -> dict[str, dict]:
    """PMID -> PMCID through NCBI E-utilities (elink pubmed -> pmc), 50 PMIDs per call, one linkset per PMID.
    Catches PMC records that OpenAlex and Europe PMC did not link (about 2% of PMIDs without a PMCID)."""
    out = {}
    ask = {r["pmid"]: r["work_id"] for r in rows if r.get("pmid") and not r.get("pmcid")}
    for ch in _chunks(ask, size):
        data = [("dbfrom", "pubmed"), ("db", "pmc"), ("linkname", "pubmed_pmc"), ("retmode", "json"),
                ("tool", "sos-fulltext")] + [("id", p) for p in ch] + ([("api_key", api_key)] if api_key else [])
        r = client.post("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi", data=data, timeout=120)
        if not r.ok:
            continue
        try:
            sets = r.json().get("linksets", [])
        except Exception:
            continue
        for p in ch:
            out[ask[p]] = {}
        for l in sets:
            dbs = l.get("linksetdbs") or []
            ids = l.get("ids") or []
            if ids and dbs and dbs[0].get("links"):
                out[ask.get(str(ids[0]), "")] = {"pmcid": norm_pmcid(dbs[0]["links"][0])}
    out.pop("", None)
    return out


def title_search(client: Client, row: dict) -> dict | None:
    """Europe PMC title search for works with neither DOI nor PMID; accepted only on a near-exact title match."""
    from .util import title_match
    t = re.sub(r'["\[\]():;]', " ", S(row.get("title")))[:180].strip()
    if len(t.split()) < 5:
        return {}
    r = client.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                   params={"query": f'TITLE:"{t}"', "format": "json", "pageSize": 3, "resultType": "lite"},
                   tries=2, timeout=60)
    if not r.ok:
        return None
    for h in r.json().get("resultList", {}).get("result", []):
        tm = title_match(row.get("title"), S(h.get("title")))
        yr_ok = not row.get("year") or not h.get("pubYear") or abs(int(row["year"]) - int(h["pubYear"])) <= 1
        if tm is not None and tm >= 0.9 and yr_ok:
            return {"pmcid": norm_pmcid(h.get("pmcid")), "pmid": norm_pmid(h.get("pmid")), "doi": norm_doi(h.get("doi"))}
    return {}


def _ppr_info(h: dict) -> dict:
    doi = norm_doi(h.get("doi"))
    pdfs = [S(u.get("url")) for u in (h.get("fullTextUrlList") or {}).get("fullTextUrl", [])
            if S(u.get("documentStyle")) == "pdf"]
    return {"id": S(h.get("id")), "doi": doi, "server": preprint_server(doi) or
            S((h.get("bookOrReportDetails") or {}).get("publisher")), "title": S(h.get("title"))[:300],
            "year": S(h.get("pubYear")), "pdf": pdfs, "in_epmc": h.get("inEPMC") == "Y"}


def preprints(client: Client, wanted: dict[str, list[str]], titles: dict[str, dict] | None = None,
              size: int = 50) -> dict[str, dict]:
    """Preprints of works whose published version may be closed.
    wanted: {work_id: [Europe PMC preprint ids (PPR...)]} from the epmc lookup ("Preprint in" links, which
            Europe PMC loads from Crossref): resolved 50 ids per query to DOI, server and PDF links.
    titles: {work_id: {"title", "year"}} for works without such a link (max mode): Europe PMC preprint
            search on the exact title, accepted on a near-exact title match and a year within 2."""
    from .util import title_match
    out = {w: {"preprints": []} for w in wanted}
    ids = {p: w for w, ps in wanted.items() for p in ps}
    for ch in _chunks(ids, size):
        r = client.post("https://www.ebi.ac.uk/europepmc/webservices/rest/searchPOST",
                        data={"query": "(" + " OR ".join(f"EXT_ID:{p}" for p in ch) + ") AND SRC:PPR",
                              "format": "json", "resultType": "core", "pageSize": 1000}, timeout=90)
        if not r.ok:
            for p in ch:
                out.pop(ids[p], None)                    # failed: ask again next run
            continue
        for h in r.json().get("resultList", {}).get("result", []):
            w = ids.get(S(h.get("id")))
            if w and w in out:
                out[w]["preprints"].append(_ppr_info(h))
    for w, t in (titles or {}).items():
        q = re.sub(r'["\[\]():;]', " ", S(t.get("title")))[:180].strip()
        if len(q.split()) < 5:
            out[w] = {"preprints": []}
            continue
        r = client.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                       params={"query": f'TITLE:"{q}" AND SRC:PPR', "format": "json", "resultType": "core",
                               "pageSize": 5}, tries=2, timeout=60)
        if not r.ok:
            continue
        found = []
        for h in r.json().get("resultList", {}).get("result", []):
            tm = title_match(t.get("title"), S(h.get("title")))
            try:
                yr_ok = abs(int(h.get("pubYear")) - int(float(t.get("year")))) <= 2
            except (TypeError, ValueError):
                yr_ok = True
            if tm is not None and tm >= 0.85 and yr_ok:
                found.append(_ppr_info(h))
        out[w] = {"preprints": found}
    return out


def s2(client: Client, rows: list[dict], api_key: str = "") -> dict[str, dict]:
    out, ask = {}, {}
    for r in rows:
        if r.get("doi"):
            ask[f"DOI:{r['doi']}"] = r["work_id"]
    h = {"x-api-key": api_key} if api_key else None
    for ch in _chunks(ask, 500):
        r = client.post("https://api.semanticscholar.org/graph/v1/paper/batch",
                        params={"fields": "openAccessPdf,externalIds,isOpenAccess"},
                        json_body={"ids": ch}, headers=h, timeout=90, tries=5)
        if not r.ok:
            continue
        for key, p in zip(ch, r.json()):
            if p:
                pdf = (p.get("openAccessPdf") or {}).get("url") or ""
                ext = p.get("externalIds") or {}
                out[ask[key]] = {"pdf": S(pdf), "pmcid": norm_pmcid(ext.get("PubMedCentral")),
                                 "arxiv": S(ext.get("ArXiv")), "is_oa": bool(p.get("isOpenAccess"))}
    return out


def unpaywall(client: Client, doi: str, mailto: str) -> dict | None:
    r = client.get(f"https://api.unpaywall.org/v2/{doi}", params={"email": mailto}, tries=2)
    if r.status == "notfound":
        return {"is_oa": False, "oa_status": "", "locations": []}
    if not r.ok:
        return None
    d = r.json()
    locs = [{"pdf": S(l.get("url_for_pdf")), "landing": S(l.get("url_for_landing_page")),
             "version": S(l.get("version")), "license": S(l.get("license")),
             "host": S(l.get("host_type")), "is_oa": True} for l in d.get("oa_locations") or []]
    return {"is_oa": bool(d.get("is_oa")), "oa_status": S(d.get("oa_status")), "locations": locs}


def crossref(client: Client, doi: str, mailto: str) -> dict | None:
    r = client.get(f"https://api.crossref.org/works/{doi}", params={"mailto": mailto}, tries=2)
    if r.status == "notfound":
        return {"links": [], "license": ""}
    if not r.ok:
        return None
    m = r.json().get("message", {})
    links = [{"url": S(l.get("URL")), "ctype": S(l.get("content-type")), "version": S(l.get("content-version")),
              "app": S(l.get("intended-application"))} for l in m.get("link") or []]
    lic = "|".join(S(l.get("URL")) for l in m.get("license") or [])
    return {"links": links, "license": lic, "publisher": S(m.get("publisher"))}


def core(client: Client, doi: str, api_key: str) -> dict | None:
    if not api_key:
        return None
    r = client.get("https://api.core.ac.uk/v3/search/works", params={"q": f'doi:"{doi}"', "limit": 3},
                   headers={"Authorization": f"Bearer {api_key}"}, tries=2)
    if not r.ok:
        return None
    urls = [S(x.get("downloadUrl")) for x in r.json().get("results", []) if S(x.get("downloadUrl"))]
    return {"urls": urls}


def _epmc_info(h: dict) -> dict:
    urls = [S(u.get("url")) for u in (h.get("fullTextUrlList") or {}).get("fullTextUrl", [])
            if S(u.get("documentStyle")) == "pdf" and S(u.get("availabilityCode")) in ("OA", "F")]
    ppr = [S(c.get("id")) for c in (h.get("commentCorrectionList") or {}).get("commentCorrection", [])
           if S(c.get("type")).lower() == "preprint in" and S(c.get("source")) == "PPR"]
    return {"pmcid": norm_pmcid(h.get("pmcid")), "pmid": norm_pmid(h.get("pmid")), "doi": norm_doi(h.get("doi")),
            "in_epmc": h.get("inEPMC") == "Y", "is_oa": h.get("isOpenAccess") == "Y", "pdf_urls": urls,
            "preprint_ids": ppr, "epmc_id": S(h.get("id")), "epmc_source": S(h.get("source")), "schema": 2}


def epmc_batch(client: Client, rows: list[dict], size: int = 50) -> dict[str, dict]:
    """Europe PMC search, 50 DOIs or PMIDs per query: PMCID, PMID, OA flag and open PDF links.
    Works without a PMCID get {} (asked, nothing found) so they are not asked again."""
    out = {}
    by_doi = {r["doi"]: r["work_id"] for r in rows if r.get("doi")}
    by_pmid = {r["pmid"]: r["work_id"] for r in rows if r.get("pmid") and not r.get("doi")}
    queries = [(" OR ".join(f'DOI:"{d}"' for d in ch), "doi") for ch in _chunks(by_doi, size)]
    queries += [(" OR ".join(f"EXT_ID:{p}" for p in ch) + " AND SRC:MED", "pmid") for ch in _chunks(by_pmid, size)]
    asked = set()

    def run(q):
        r = client.post("https://www.ebi.ac.uk/europepmc/webservices/rest/searchPOST",
                        data={"query": q[0], "format": "json", "resultType": "core", "pageSize": 1000}, timeout=90)
        return q, (r.json().get("resultList", {}).get("result", []) if r.ok else None)

    with ThreadPoolExecutor(4) as ex:
        for (q, kind), hits in ex.map(run, queries):
            ids = re.findall(r'DOI:"([^"]+)"', q) if kind == "doi" else re.findall(r"EXT_ID:(\d+)", q)
            if hits is None:
                continue                                   # failed: ask again next run
            asked.update((by_doi if kind == "doi" else by_pmid)[i] for i in ids)
            for h in hits:
                info = _epmc_info(h)
                w = by_doi.get(info["doi"]) if kind == "doi" else by_pmid.get(info["pmid"])
                if w and (info["pmcid"] or info["pdf_urls"] or w not in out):
                    if not out.get(w, {}).get("pmcid"):
                        out[w] = info
    for w in asked:
        out.setdefault(w, {})
    return out


# ---------------------------------------------------------------------------------------- the step
def resolve(store, client: Client, services, mailto: str, keys: dict | None = None, refresh: bool = False,
            work_ids=None, workers: int = 8, verbose: bool = True) -> pd.DataFrame:
    """Run the lookups, cache them, fill ids in the manifest. Batched services (OpenAlex, ID converter,
    Semantic Scholar) cover every work: they are cheap and give the coverage notebook OA status and type for
    all. Per-DOI services (Unpaywall, Crossref, CORE, Europe PMC) only ask for works without a full text."""
    keys = keys or {}
    path = store.root / "ids.parquet"
    cache = {}
    if path.exists() and not refresh:
        for r in pd.read_parquet(path).to_dict("records"):
            cache[r["work_id"]] = {s: json.loads(r[s]) if S(r.get(s)) else None for s in SERVICES}
    all_ids = list(work_ids) if work_ids is not None else list(store.rows)
    need = {w for w in all_ids if store.get(w).get("status") != "ok"}
    wids = all_ids

    def row(w):
        r = store.get(w)
        return {"work_id": w, "doi": S(r.get("doi")), "pmid": S(r.get("pmid")), "pmcid": S(r.get("pmcid")),
                "openalex": norm_openalex(w)}

    def stale(service, v, w=None):
        # OpenAlex answers cached before 2026-12-04 lost PMCIDs written as .../pmc/articles/123; Europe PMC answers
        # cached before then lack the preprint links (asked again only for works still without a full text)
        if not isinstance(v, dict) or not v or v.get("schema") == 2:
            return False
        return service == "openalex" or (service == "epmc" and w in need)

    def todo(service):
        return [row(w) for w in wids if (cache.get(w) or {}).get(service) is None
                or stale(service, (cache.get(w) or {}).get(service), w)]

    def put(service, w, val):
        cache.setdefault(w, {s: None for s in SERVICES})[service] = val

    t = pd.Timestamp.now()
    if "openalex" in services:
        rows = todo("openalex")
        got = openalex(client, rows, keys.get("OPENALEX_API_KEY", ""), mailto)
        for r in rows:
            put("openalex", r["work_id"], got.get(r["work_id"], {}))
        _fill_ids(store, {w: v for w, v in got.items()})
        if verbose:
            print(f"  openalex   {len(got):,} of {len(rows):,} found")
    if "idconv" in services:
        rows = [r for r in todo("idconv") if not store.get(r["work_id"]).get("pmcid")]
        rows = [row(r["work_id"]) for r in rows]
        got = idconv(client, rows, mailto, keys.get("NCBI_API_KEY", ""))
        for r in rows:
            put("idconv", r["work_id"], got.get(r["work_id"], {}))
        _fill_ids(store, got)
        if verbose:
            print(f"  idconv     {len(got):,} PMCIDs found for {len(rows):,} works without one")
    if "epmc" in services:
        rows = [row(r["work_id"]) for r in todo("epmc") if r["doi"] or r["pmid"]]
        got = epmc_batch(client, rows)
        for w, v in got.items():
            put("epmc", w, v)
        _fill_ids(store, {w: v for w, v in got.items() if v})
        if verbose:
            print(f"  epmc       {sum(bool(v.get('pmcid')) for v in got.values()):,} PMCIDs, "
                  f"{sum(bool(v.get('pdf_urls')) for v in got.values()):,} open PDF links for {len(rows):,} works")
    if "preprints" in services:
        rows = [r for r in todo("preprints") if r["work_id"] in need]
        wanted = {r["work_id"]: ((cache.get(r["work_id"]) or {}).get("epmc") or {}).get("preprint_ids") or []
                  for r in rows}
        linked = {w: p for w, p in wanted.items() if p}
        titles = ({w: {"title": store.get(w).get("title"), "year": store.get(w).get("year")}
                   for w, p in wanted.items() if not p} if "title" in services else {})
        got = preprints(client, linked, titles)
        for r in rows:                                   # works without a link and no title search: nothing to ask
            if r["work_id"] not in linked and r["work_id"] not in titles:
                got.setdefault(r["work_id"], {"preprints": []})
        for w, v in got.items():
            put("preprints", w, v)
        if verbose:
            n = sum(bool(v.get("preprints")) for v in got.values())
            srv = pd.Series([p["server"] for v in got.values() for p in v.get("preprints", [])]).value_counts()
            print(f"  preprints  {n:,} works without full text have a preprint "
                  f"({', '.join(f'{k} {v}' for k, v in srv.head(6).items())})")
    if "pmclink" in services:
        rows = [row(r["work_id"]) for r in todo("pmclink")]
        rows = [r for r in rows if r["pmid"] and not r["pmcid"]]
        got = pmclink(client, rows, keys.get("NCBI_API_KEY", ""))
        for w, v in got.items():
            put("pmclink", w, v)
        _fill_ids(store, {w: v for w, v in got.items() if v})
        if verbose:
            print(f"  pmclink    {sum(bool(v) for v in got.values()):,} more PMCIDs from {len(rows):,} PMIDs (NCBI elink)")
    if "s2" in services:
        rows = [r for r in todo("s2") if r["doi"]]
        got = s2(client, rows, keys.get("S2_API_KEY", ""))
        for r in rows:
            put("s2", r["work_id"], got.get(r["work_id"], {}))
        _fill_ids(store, {w: {"pmcid": v.get("pmcid")} for w, v in got.items() if v.get("pmcid")})
        if verbose:
            print(f"  s2         {sum(bool(v.get('pdf')) for v in got.values()):,} PDF links for {len(rows):,} DOIs")

    def per_work(service, fn, cond):
        rows = [r for r in todo(service) if r["work_id"] in need and cond(r)]
        if not rows:
            return
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(fn, rows))
        n = 0
        for r, v in zip(rows, res):
            if v is not None:                    # None = lookup failed: ask again next run
                put(service, r["work_id"], v)
                n += bool(v)
        if service == "epmc":
            _fill_ids(store, {r["work_id"]: v for r, v in zip(rows, res) if v and v.get("pmcid")})
        if verbose:
            print(f"  {service:10s} {n:,} answers for {len(rows):,} works")

    if "unpaywall" in services:
        per_work("unpaywall", lambda r: unpaywall(client, r["doi"], mailto), lambda r: bool(r["doi"]))
    if "crossref" in services:
        per_work("crossref", lambda r: crossref(client, r["doi"], mailto), lambda r: bool(r["doi"]))
    if "core" in services and keys.get("CORE_API_KEY"):
        per_work("core", lambda r: core(client, r["doi"], keys["CORE_API_KEY"]), lambda r: bool(r["doi"]))

    if "title" in services:
        per_work("title", lambda r: title_search(client, {**row(r["work_id"]), "title": store.get(r["work_id"]).get("title"),
                                                          "year": store.get(r["work_id"]).get("year")}),
                 lambda r: not r["doi"] and not r["pmid"] and not store.get(r["work_id"]).get("pmcid"))
        _fill_ids(store, {w: c["title"] for w, c in cache.items() if (c.get("title") or {})})

    df = pd.DataFrame([{"work_id": w, **{s: json.dumps(v) if v is not None else None for s, v in d.items()}}
                       for w, d in cache.items()])
    if not df.empty:
        df["updated"] = now_iso()
        df.to_parquet(path, index=False)
    if verbose:
        print(f"  lookups done in {(pd.Timestamp.now() - t).total_seconds() / 60:.1f} min")
    return df


def _fill_ids(store, found: dict):
    with store.lock:
        for w, v in found.items():
            r = store.rows.get(w)
            if not r or not v:
                continue
            for c in ("doi", "pmid", "pmcid"):
                if v.get(c) and not S(r.get(c)):
                    r[c] = v[c]
            if v.get("title") and not S(r.get("title")):
                r["title"] = v["title"][:500]
            if v.get("year") and not S(r.get("year")):
                r["year"] = v["year"]
            for c in ("oa_status", "license", "version"):
                if v.get(c) and not S(r.get(c)):
                    r[c] = v[c]
            if "is_oa" in v and not S(r.get("is_oa")):
                r["is_oa"] = str(bool(v["is_oa"]))


def load_cache(store) -> dict[str, dict]:
    path = store.root / "ids.parquet"
    if not path.exists():
        return {}
    return {r["work_id"]: {s: json.loads(r[s]) if S(r.get(s)) else None for s in SERVICES}
            for r in pd.read_parquet(path).to_dict("records")}


# ---------------------------------------------------------------------------------------- candidates
_VERSION_RANK = {"publishedVersion": 0, "acceptedVersion": 1, "submittedVersion": 2, "": 1}


def rewrite(url: str) -> list[str]:
    """Known URL patterns that turn a landing page into the PDF (first) - the original stays last."""
    u = S(url)
    h = host_of(u)
    out = []
    if "arxiv.org" in h and "/abs/" in u:
        out.append(re.sub(r"https?://[^/]+/abs/([^?#]+)", r"https://export.arxiv.org/pdf/\1", u))
    if h.endswith("ncbi.nlm.nih.gov") and re.search(r"/(pmc/)?articles/PMC\d+/?$", u):
        out.append(u.rstrip("/") + "/pdf/")
    if "onlinelibrary.wiley.com" in h and re.search(r"/doi/(abs|full|epdf)/", u):
        out.append(re.sub(r"/doi/(abs|full|epdf)/", "/doi/pdfdirect/", u))
    if "mdpi.com" in h and not u.rstrip("/").endswith("/pdf") and re.search(r"/\d+/\d+/\d+/?$", u):
        out.append(u.rstrip("/") + "/pdf")
    if "frontiersin.org" in h and "/full" in u:
        out.append(u.replace("/full", "/pdf"))
    if "tandfonline.com" in h and "/doi/full/" in u:
        out.append(u.replace("/doi/full/", "/doi/pdf/"))
    if "link.springer.com" in h and "/article/" in u:
        out.append(u.replace("/article/", "/content/pdf/") + ".pdf")
    if ("biomedcentral.com" in h or "springeropen.com" in h) and "/articles/" in u:
        out.append(re.sub(r"https?://([^/]+)/articles/(.+)$", r"https://\1/counter/pdf/\2.pdf", u))
    if "nature.com" in h and "/articles/" in u and not u.endswith(".pdf"):
        out.append(u.rstrip("/") + ".pdf")
    if ("biorxiv.org" in h or "medrxiv.org" in h) and "/content/" in u and not u.endswith(".pdf"):
        out.append(re.sub(r"(v\d+)?(\.full|\.abstract)?/?$", "", u) + ".full.pdf")
    if "journals.plos.org" in h and "article?id=" in u:
        out.append(u.replace("article?id=", "article/file?id=") + "&type=printable")
    if "scielo" in h and "script=sci_arttext" in u:
        out.append(u.replace("sci_arttext", "sci_pdf"))
    return [x for x in out if x and x != u]


def preprint_urls(doi: str, server: str = "") -> list[tuple[str, str]]:
    """(kind, url) to try for a preprint DOI, best first. kind: pdf | landing | zenodo | jats_biorxiv."""
    d = norm_doi(doi)
    server = server if server in {n for _, n in PREPRINT_SERVERS} else preprint_server(d)
    tail = d.split("/", 1)[1] if "/" in d else ""
    land = ("landing", f"https://doi.org/{d}")
    if server == "biorxiv_medrxiv":
        return [("jats_biorxiv", d), land]
    if server == "research_square":
        m = re.search(r"rs\.3\.(rs-\d+)/(v\d+)", d)
        return ([("landing", f"https://www.researchsquare.com/article/{m.group(1)}/{m.group(2)}")] if m else []) + [land]
    if server == "ssrn":
        m = re.search(r"ssrn\.(\d+)", d)
        return ([("pdf", f"https://papers.ssrn.com/sol3/Delivery.cfm?abstractid={m.group(1)}"),
                 ("landing", f"https://papers.ssrn.com/sol3/papers.cfm?abstract_id={m.group(1)}")] if m else [land])
    if server == "preprints_org":
        m = re.search(r"preprints(\d{6})\.(\d+)\.(v\d+)", d)
        return ([("pdf", f"https://www.preprints.org/manuscript/{m.group(1)}.{m.group(2)}/{m.group(3)}/download")]
                if m else []) + [land]
    if server == "osf":
        m = re.search(r"osf\.io/([a-z0-9]+)", d)
        return ([("pdf", f"https://osf.io/{m.group(1)}/download")] if m else []) + [land]
    if server == "scielo_preprints":
        m = re.search(r"scielopreprints\.(\d+)", d)
        return ([("landing", f"https://preprints.scielo.org/index.php/scielo/preprint/view/{m.group(1)}")] if m else []) + [land]
    if server == "zenodo":
        m = re.search(r"zenodo\.(\d+)", d)
        return [("zenodo", m.group(1))] if m else [land]
    if server == "arxiv":                               # arXiv asks scripts to use export.arxiv.org
        return [("pdf", f"https://export.arxiv.org/pdf/{tail.split('.', 1)[1] if '.' in tail else tail}")]
    if server == "peerj_preprints":
        m = re.search(r"preprints\.(\d+v\d+)", d)
        return ([("pdf", f"https://peerj.com/preprints/{m.group(1)}.pdf")] if m else []) + [land]
    if server == "arpha_preprints":
        m = re.search(r"arphapreprints\.e(\d+)", d)
        return ([("pdf", f"https://preprints.arphahub.com/article/{m.group(1)}/download/pdf/")] if m else []) + [land]
    return [land]


def candidates(w: dict, cache: dict, mode: str = "balanced") -> list[dict]:
    """Ranked download candidates for one work (manifest row w, cached lookups)."""
    c = []
    pmcid = norm_pmcid(w.get("pmcid"))
    doi = norm_doi(w.get("doi"))
    if pmcid:
        c.append({"source": "pmc_jats", "url": pmcid, "kind": "jats", "rank": 0})
        c.append({"source": "epmc_jats", "url": pmcid, "kind": "jats", "rank": 1})
    ep = cache.get("epmc") or {}
    if ep.get("epmc_source") == "PPR" and ep.get("in_epmc"):          # the work is a preprint with text in Europe PMC
        c.append({"source": "epmc_ppr_jats", "url": ep["epmc_id"], "kind": "jats", "rank": 2,
                  "version": "submittedVersion"})
    for p in ((cache.get("preprints") or {}).get("preprints") or []):
        if p.get("in_epmc") and p.get("id"):
            c.append({"source": "epmc_ppr_jats", "url": p["id"], "kind": "jats", "rank": 4, "version": "preprint"})
    own = preprint_server(doi)
    if own == "biorxiv_medrxiv":
        c.append({"source": "biorxiv_jats", "url": doi, "kind": "jats", "rank": 2})
    elif own and own != "arxiv":                         # the work itself is a preprint: its server's own route
        for kind, u in preprint_urls(doi, own):
            c.append({"source": f"preprint_{own}", "url": u, "kind": "pdf" if kind == "pdf" else kind,
                      "rank": 8 if kind in ("pdf", "zenodo") else 19, "version": "submittedVersion"})
    for p in ((cache.get("preprints") or {}).get("preprints") or []):   # the work's preprint (other DOI)
        srv = p.get("server") or preprint_server(p.get("doi"))
        for u in p.get("pdf") or []:
            c.append({"source": f"preprint_{srv}", "url": u, "kind": "pdf", "rank": 16, "version": "preprint"})
        for kind, u in preprint_urls(p.get("doi"), srv):
            if kind == "jats_biorxiv":
                c.append({"source": "biorxiv_jats", "url": u, "kind": "jats", "rank": 4, "version": "preprint"})
            else:
                c.append({"source": f"preprint_{srv}", "url": u, "kind": "pdf" if kind == "pdf" else kind,
                          "rank": 16 if kind in ("pdf", "zenodo") else 21, "version": "preprint"})
    if doi.startswith("10.1371/journal."):              # PLOS: JATS for every journal through the plosone path
        c.append({"source": "publisher_jats", "url": f"https://journals.plos.org/plosone/article/file?id={doi}"
                  "&type=manuscript", "kind": "jats", "rank": 3})
    pm = re.match(r"10\.3897/([a-z]+)\.\d+\.e?(\d+)$", doi)
    if pm:                                               # Pensoft (ZooKeys, Parasite journals...): TaxPub/JATS
        c.append({"source": "publisher_jats", "url": f"https://{pm.group(1)}.pensoft.net/article/{pm.group(2)}"
                  "/download/xml/", "kind": "jats", "rank": 3})
    m = re.search(r"10\.48550/arxiv\.(.+)$", doi)
    if m:
        c.append({"source": "arxiv_pdf", "url": f"https://export.arxiv.org/pdf/{m.group(1)}", "kind": "pdf", "rank": 9})

    def locs(service):
        return ((cache.get(service) or {}).get("locations")) or []

    for service in ("openalex", "unpaywall"):
        for l in locs(service):
            if service == "openalex" and not l.get("is_oa"):
                continue
            vr = _VERSION_RANK.get(l.get("version", ""), 1)
            if l.get("pdf"):
                c.append({"source": f"{service}_pdf", "url": l["pdf"], "kind": "pdf", "rank": 10 + 2 * vr,
                          "version": l.get("version"), "license": l.get("license")})
            if l.get("landing"):
                for ru in rewrite(l["landing"]):
                    c.append({"source": f"{service}_rewrite", "url": ru, "kind": "pdf", "rank": 11 + 2 * vr,
                              "version": l.get("version"), "license": l.get("license")})
                c.append({"source": f"{service}_landing", "url": l["landing"], "kind": "landing",
                          "rank": 20 + vr, "version": l.get("version"), "license": l.get("license")})
    s2v = cache.get("s2") or {}
    if s2v.get("pdf"):
        c.append({"source": "s2_pdf", "url": s2v["pdf"], "kind": "pdf", "rank": 15})
    for u in (cache.get("epmc") or {}).get("pdf_urls", []) or []:
        c.append({"source": "epmc_pdf", "url": u, "kind": "pdf", "rank": 13})
    if mode == "max":
        for l in (cache.get("crossref") or {}).get("links", []) or []:
            if any(h in l.get("url", "") for h in ("api.elsevier.com", "api.wiley.com")):
                continue                    # text-and-data-mining APIs that need a publisher token
            if "pdf" in l.get("ctype", "") or l.get("app") in ("text-mining", "similarity-checking"):
                c.append({"source": "crossref_link", "url": l["url"], "kind": "pdf" if "pdf" in l.get("ctype", "")
                          else "landing", "rank": 17, "version": l.get("version")})
        for u in (cache.get("core") or {}).get("urls", []) or []:
            c.append({"source": "core_pdf", "url": u, "kind": "pdf", "rank": 18})
        if doi:
            c.append({"source": "doi_landing", "url": f"https://doi.org/{doi}", "kind": "landing", "rank": 25})
    if mode == "fast":
        c = [x for x in c if x["rank"] < 20 and x["kind"] != "zenodo"]
    seen, out = set(), []
    for x in sorted(c, key=lambda x: x["rank"]):
        k = (x["source"] if x["kind"] == "jats" else "", x["url"])
        if x["url"] and k not in seen:
            seen.add(k)
            out.append(x)
    return out
