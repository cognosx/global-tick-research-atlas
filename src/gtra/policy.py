"""
Research that reached policy: tick papers cited in policy documents and guidelines (WHO, WOAH, FAO, ECDC, EFSA,
CDC, national agencies).

Two sources, used as available:
  Overton (the reference: 16M+ policy documents, free for non-commercial academic research on request; an API key
  is needed): documents citing each DOI - title, organisation, country, type, year.  OvertonCache
  OpenAlex (free, partial): works that cite our papers and are either published by WHO / PAHO / FAO (publisher
  lineage) or are reports / books / "other" documents by authors at WHO, FAO, WOAH, ECDC, EFSA or CDC. A proxy:
  OpenAlex indexes few policy documents, so counts are a floor, not a measure.  openalex_policy_citers

    OvertonCache(path, fetch, api_key).cited_by(dois)   documents per DOI (cached; 1 call / s as Overton asks)
    openalex_policy_citers(ids, fetch, batch=50)        rows (oa_id cited, citing id, title, year, type, org)
    per_paper(rows, pub_year)                           policy_cited, n_documents, organisations, first policy
                                                        year, lag from paper to first policy citation
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from . import screen_llm as G

# OpenAlex ids (checked 2026-12-07): institutions and publishers of the main policy bodies for ticks and
# tick-borne diseases
POLICY_INSTITUTIONS = {"I4210105654": "WHO", "I4210089393": "WHO / PAHO", "I1320745970": "FAO",
                       "I4210147086": "WOAH", "I918117844": "WOAH", "I57210546": "ECDC", "I1310212576": "EFSA",
                       "I1289490764": "CDC"}
POLICY_PUBLISHERS = {"P4310319663": "WHO", "P4310316868": "WHO / PAHO"}
DOC_TYPES = "report|book|other|standard"          # WHO / PAHO publications (not their journals' articles)
INST_TYPES = "report|other|standard"               # by staff of a policy body (books and chapters are often textbooks)


def openalex_policy_citers(ids, fetch, batch: int = 50) -> pd.DataFrame:
    """fetch(url, params) -> dict. Two queries per batch of cited ids: (a) citing works published by a policy
    publisher, (b) citing reports / books / other documents with an author at a policy institution."""
    ids = [G.short_id(x) for x in ids if G.S(x)]
    rows = []
    inst = "|".join(POLICY_INSTITUTIONS)
    pub = "|".join(POLICY_PUBLISHERS)
    for k in range(0, len(ids), batch):
        part = ids[k:k + batch]
        cites = "|".join(part)
        for flt, how in ((f"cites:{cites},primary_location.source.publisher_lineage:{pub},type:{DOC_TYPES}", "publisher"),
                         (f"cites:{cites},authorships.institutions.lineage:{inst},type:{INST_TYPES}", "institution")):
            cursor = "*"
            while cursor:
                r = fetch("https://api.openalex.org/works",
                          {"filter": flt, "per_page": 200, "cursor": cursor,
                           "select": "id,display_name,publication_year,type,referenced_works,authorships,primary_location"})
                if not r:
                    break
                for w in r.get("results", []):
                    refs = {G.short_id(x) for x in (w.get("referenced_works") or [])}
                    orgs = set()
                    for a in w.get("authorships") or []:
                        for i in a.get("institutions") or []:
                            for l in i.get("lineage") or [i.get("id")]:
                                if G.short_id(l) in POLICY_INSTITUTIONS:
                                    orgs.add(POLICY_INSTITUTIONS[G.short_id(l)])
                    src = ((w.get("primary_location") or {}).get("source") or {})
                    for p in src.get("host_organization_lineage") or []:
                        if G.short_id(p) in POLICY_PUBLISHERS:
                            orgs.add(POLICY_PUBLISHERS[G.short_id(p)])
                    for c in refs & set(part):
                        rows.append({"oa_id": c, "citing_id": G.short_id(w.get("id")), "citing_title": G.S(w.get("display_name")),
                                     "citing_year": w.get("publication_year"), "citing_type": G.S(w.get("type")),
                                     "organisations": "; ".join(sorted(orgs)), "found_by": how, "source": "openalex"})
                cursor = (r.get("meta") or {}).get("next_cursor")
                if not r.get("results"):
                    break
    d = pd.DataFrame(rows, columns=["oa_id", "citing_id", "citing_title", "citing_year", "citing_type", "organisations",
                                    "found_by", "source"])
    return d.drop_duplicates(["oa_id", "citing_id"]).reset_index(drop=True)


class OvertonCache:
    """Overton API (https://app.overton.io/documents.php?plain_dois_cited=DOI&format=json&api_key=KEY), cached per
    DOI as a list of documents (empty list = none). fetch(url, params) -> dict."""
    URL = "https://app.overton.io/documents.php"

    def __init__(self, path, fetch=None, api_key: str = "", pause: float = 1.05):
        self.path = Path(path)
        self.fetch, self.key, self.pause = fetch, api_key, pause
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.failed = 0

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data))
        tmp.replace(self.path)

    def cited_by(self, dois, save_every: int = 50) -> int:
        todo = [d for d in dict.fromkeys(norm_doi(x) for x in dois) if d and d not in self.data]
        for i, d in enumerate(todo):
            try:
                r = self.fetch(self.URL, {"plain_dois_cited": d, "format": "json", "api_key": self.key})
            except Exception:
                self.failed += 1
                continue
            docs = []
            for x in (r or {}).get("results", []):
                src = x.get("source") or {}
                docs.append({"policy_id": G.S(x.get("policy_document_id") or x.get("id")), "title": G.S(x.get("title")),
                             "year": G.S(x.get("published_on"))[:4], "type": G.S(x.get("document_type") or x.get("type")),
                             "organisation": G.S(src.get("title") or src.get("source_name")),
                             "org_type": G.S(src.get("type")), "country": G.S(src.get("country"))})
            self.data[d] = docs
            if i % save_every == save_every - 1:
                self.save()
            time.sleep(self.pause)
        self.save()
        return len(todo)

    def rows(self, doi_to_id: dict) -> pd.DataFrame:
        out = []
        for d, docs in self.data.items():
            w = doi_to_id.get(d)
            for x in docs or []:
                if w:
                    out.append({"oa_id": w, "citing_id": x["policy_id"], "citing_title": x["title"],
                                "citing_year": int(x["year"]) if x["year"].isdigit() else None, "citing_type": x["type"],
                                "organisations": x["organisation"], "org_country": x["country"], "found_by": "overton",
                                "source": "overton"})
        return pd.DataFrame(out)


def norm_doi(x) -> str:
    s = G.S(x).strip().lower()
    for p in ("https://doi.org/", "http://doi.org/", "doi:", "https://dx.doi.org/"):
        if s.startswith(p):
            s = s[len(p):]
    return s


def per_paper(rows: pd.DataFrame, pub_year: dict) -> pd.DataFrame:
    if not len(rows):
        return pd.DataFrame(columns=["oa_id", "policy_cited", "n_documents", "organisations", "first_policy_year",
                                     "lag_years", "sources"])
    g = rows.groupby("oa_id")
    out = pd.DataFrame({"n_documents": g.citing_id.nunique(),
                        "organisations": g.organisations.agg(lambda s: "; ".join(sorted({o for x in s for o in
                                                                                          G.S(x).split("; ") if o}))),
                        "first_policy_year": g.citing_year.min(),
                        "sources": g.source.agg(lambda s: "; ".join(sorted(set(s))))}).reset_index()
    out["policy_cited"] = True
    out["lag_years"] = out.first_policy_year - out.oa_id.map(pub_year)
    return out
