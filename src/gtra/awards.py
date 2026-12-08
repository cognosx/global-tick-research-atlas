"""
Grant details for each paper (OpenAlex awards: title, funder, scheme, type, amount, currency, start / end years,
lead investigator and their country) and the timing of grants against publication years. No LLM.

    AwardCache(path, fetch, api_key)   /awards records cached in one JSON file
        .by_ids(ids)                   awards of the harvest (works.awards -> awards.parquet award_id "G...")
        .by_funder_award(pairs)        awards found from (funder id, award number) pairs read in the papers' text
                                       (funding rows of notebook 17 with a linked funder and an award number)
    table(paper_awards, cache, pub_year)
                                       one row per paper x award, with timing:
          years_from_start  publication year - award start year
          years_after_end   publication year - award end year (negative while the grant runs)
          timing            before_start (paper before the grant began: often a wrong link or a continuation
                            grant), during, after_end_0_2y, after_end_3y_plus, unknown
    per_paper(t)                       n_awards, total amount by currency, earliest start, timing of the closest grant
    public(t)                          lead investigator names dropped (country and affiliation country kept)
Amounts stay in their own currency (OpenAlex does not convert): compare within a currency, or convert with dated
rates outside this module.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from . import screen_llm as G

API = "https://api.openalex.org/awards"
FIELDS = ["id", "display_name", "funder_award_id", "funder", "funding_type", "funder_scheme", "amount", "currency",
          "start_date", "end_date", "start_year", "end_year", "provenance", "lead_investigator", "co_lead_investigator",
          "funded_outputs_count", "doi", "landing_page_url"]


def _pi_country(li: dict) -> str:
    """ISO3 of the lead investigator's institution (institutions[].country_code, else the affiliation country name)."""
    from . import equity as Q
    for i in li.get("institutions") or []:
        if i.get("country_code"):
            return Q.to_iso3(i["country_code"]) or ""
    c = G.S((li.get("affiliation") or {}).get("country")).strip()
    return (Q._names().get(c.lower()) or Q.to_iso3(c) or "") if c else ""


def _flat(a: dict) -> dict:
    f = a.get("funder") or {}
    li = a.get("lead_investigator") or {}
    aff = li.get("affiliation") or {}
    return {"award_id": G.short_id(a.get("id")), "award_title": G.S(a.get("display_name")),
            "funder_award_id": G.S(a.get("funder_award_id")), "funder_id": G.short_id(f.get("id")),
            "funder_name": G.S(f.get("display_name")), "funding_type": G.S(a.get("funding_type")),
            "funder_scheme": G.S(a.get("funder_scheme")), "amount": a.get("amount"), "currency": G.S(a.get("currency")),
            "start_year": a.get("start_year"), "end_year": a.get("end_year"), "start_date": G.S(a.get("start_date")),
            "end_date": G.S(a.get("end_date")), "provenance": G.S(a.get("provenance")),
            "pi_given": G.S(li.get("given_name")), "pi_family": G.S(li.get("family_name")),
            "pi_orcid": G.short_id(li.get("orcid")), "pi_affiliation": G.S(aff.get("name")),
            "pi_country": _pi_country(li),
            "has_co_lead": bool(a.get("co_lead_investigator")),
            "funded_outputs_count": a.get("funded_outputs_count"), "award_doi": G.S(a.get("doi"))}


class AwardCache:
    """fetch(url, params) -> dict (requests in Colab, a fake in tests). Cache: {"ids": {award_id: record or {}},
    "pairs": {"F...|number": award_id or ""}}. Failed calls are not cached."""

    def __init__(self, path, fetch=None, api_key: str = "", email: str = "cognosxx@gmail.com"):
        self.path = Path(path)
        self.fetch, self.key, self.email = fetch, api_key, email
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"ids": {}, "pairs": {}}
        self.failed = 0

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data))
        tmp.replace(self.path)

    def _p(self, **kw):
        p = {"mailto": self.email, **kw}
        if self.key:
            p["api_key"] = self.key
        return p

    def by_ids(self, ids, batch: int = 50) -> int:
        todo = [i for i in dict.fromkeys(G.short_id(x) for x in ids if G.S(x)) if i not in self.data["ids"]]
        for k in range(0, len(todo), batch):
            part = todo[k:k + batch]
            try:
                r = self.fetch(API, self._p(filter="id:" + "|".join(part), per_page=batch))
            except Exception:
                self.failed += 1
                continue
            got = {G.short_id(a.get("id")): _flat(a) for a in (r or {}).get("results", [])}
            for i in part:
                self.data["ids"][i] = got.get(i, {})
            if (k // batch) % 20 == 19:
                self.save()
        self.save()
        return len(todo)

    def by_funder_award(self, pairs) -> int:
        """pairs: (funder_id 'F...', award number as written). Numbers are normalised (spaces, 'No.', 'grant')."""
        todo = []
        for f, n in pairs:
            nn = norm_number(n)
            key = f"{G.short_id(f)}|{nn}"
            if f and nn and key not in self.data["pairs"]:
                todo.append((G.short_id(f), nn, key))
        for f, nn, key in dict.fromkeys(todo):
            res, failed = [], False
            for v in dict.fromkeys([nn, re.sub(r"\s+", "", nn), nn.lower()]):   # "R01 AI123456", "R01AI123456"
                if "," in v or "|" in v:
                    continue
                try:
                    r = self.fetch(API, self._p(filter=f"funder.id:{f},funder_award_id:{v}", per_page=5))
                except Exception:
                    failed = True
                    break
                res = (r or {}).get("results", [])
                if res:
                    break
            if failed:
                self.failed += 1
                continue
            if res:
                a = _flat(res[0])
                self.data["ids"][a["award_id"]] = a
                self.data["pairs"][key] = a["award_id"]
            else:
                self.data["pairs"][key] = ""
        self.save()
        return len(todo)


def norm_number(n: str) -> str:
    s = re.sub(r"(?i)^(?:grant|award|project|contract|no\.?|number|nr\.?|#|:|\s)+", "", G.S(n)).strip()
    return re.sub(r"[\s,;]+$", "", s)[:60]


def _timing(py, sy, ey) -> str:
    if py is None or sy is None:
        return "unknown"
    if py < sy:
        return "before_start"
    if ey is None or py <= ey:
        return "during" if ey is not None or py - sy <= 5 else "unknown"
    return "after_end_0_2y" if py - ey <= 2 else "after_end_3y_plus"


def table(paper_awards: pd.DataFrame, cache: AwardCache, pub_year: dict) -> pd.DataFrame:
    """paper_awards: oa_id, award_id (+ source). One row per paper x award with the award record and timing."""
    rows = []
    for r in paper_awards.to_dict("records"):
        a = cache.data["ids"].get(G.short_id(r["award_id"])) or {}
        if not a:
            continue
        py = pub_year.get(r["oa_id"])
        sy = int(a["start_year"]) if a.get("start_year") not in (None, "") else None
        ey = int(a["end_year"]) if a.get("end_year") not in (None, "") else None
        rows.append({"oa_id": r["oa_id"], "source": r.get("source", "openalex"), **a, "pub_year": py,
                     "years_from_start": (py - sy) if py and sy else None,
                     "years_after_end": (py - ey) if py and ey else None, "timing": _timing(py, sy, ey)})
    return pd.DataFrame(rows)


def per_paper(t: pd.DataFrame) -> pd.DataFrame:
    if not len(t):
        return pd.DataFrame(columns=["oa_id", "n_awards", "amount_by_currency", "earliest_start", "closest_timing"])
    order = {"during": 0, "after_end_0_2y": 1, "after_end_3y_plus": 2, "before_start": 3, "unknown": 4}
    out = []
    for w, g in t.groupby("oa_id"):
        amt = g.dropna(subset=["amount"]).groupby("currency").amount.sum()
        out.append({"oa_id": w, "n_awards": g.award_id.nunique(),
                    "amount_by_currency": "; ".join(f"{c or '?'} {v:,.0f}" for c, v in amt.items()),
                    "earliest_start": pd.to_numeric(g.start_year, errors="coerce").min(),
                    "closest_timing": min(g.timing, key=lambda x: order.get(x, 9)),
                    "pi_countries": "|".join(sorted(set(g.pi_country) - {""}))})
    return pd.DataFrame(out)


def public(t: pd.DataFrame) -> pd.DataFrame:
    return t.drop(columns=["pi_given", "pi_family", "pi_orcid"], errors="ignore")
