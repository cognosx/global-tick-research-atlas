"""
Coverage and bias of a full-text store, for any project.

    summary(m)                    status, best format, source family, identity, scanned PDFs
    by_group(m, meta, col)        coverage per level of one covariate (year bin, OA status, publisher,
                                  language, document type, country, your own inclusion layer ...)
    bias(m, meta, cols)           one table: for each covariate level, coverage and its ratio to the overall
                                  rate, with a chi-square test per covariate (are the missing papers different?)
    failures(m)                   why works failed (no OA location, paywall, bot challenge, wrong paper ...)
    hosts(attempts)               per website: attempts, successes, refusals -> where manual download pays
    manual_list(m, meta)          missing works, grouped by publisher host, with DOI links, for a person
                                  with library access to fetch by hand into the inbox

m is the store manifest (Store.frame()), meta any table keyed by work_id with the covariates.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .util import S, host_of


DOI_PREFIX = {
    "10.1016": "Elsevier", "10.1007": "Springer Nature", "10.1186": "Springer Nature (BMC)", "10.1038": "Springer Nature",
    "10.1111": "Wiley", "10.1002": "Wiley", "10.1046": "Wiley", "10.1080": "Taylor & Francis", "10.1093": "Oxford UP",
    "10.1371": "PLOS", "10.3390": "MDPI", "10.3389": "Frontiers", "10.1017": "Cambridge UP", "10.1590": "SciELO",
    "10.4269": "Am J Trop Med Hyg", "10.1089": "Mary Ann Liebert", "10.1645": "J Parasitology (Allen Press)",
    "10.1603": "Entomological Soc. America", "10.2460": "AVMA", "10.1128": "ASM", "10.3201": "CDC (EID)",
    "10.1051": "EDP Sciences", "10.1155": "Hindawi / Wiley", "10.1101": "bioRxiv / medRxiv", "10.1099": "Microbiology Soc.",
    "10.1136": "BMJ", "10.1001": "JAMA Network", "10.1056": "NEJM", "10.1126": "AAAS (Science)", "10.1073": "PNAS",
    "10.2307": "JSTOR", "10.1515": "De Gruyter", "10.1134": "Pleiades", "10.4081": "PAGEPress", "10.5897": "Academic Journals",
"10.14202": "Veterinary World", "10.11158": "Systematic & Applied Acarology",
}


def publisher_of(doi: str, cache: dict | None = None) -> str:
    d = S(doi)
    m = re.match(r"(10\.\d{4,9})/", d)
    if m and m.group(1) in DOI_PREFIX:
        return DOI_PREFIX[m.group(1)]
    cr = (cache or {}).get("crossref") or {}
    if cr.get("publisher"):
        return cr["publisher"][:60]
    for l in ((cache or {}).get("openalex") or {}).get("locations", []) or []:
        h = host_of(l.get("landing", ""))
        if h and h not in ("doi.org", "dx.doi.org", "pubmed.ncbi.nlm.nih.gov", "europepmc.org", "ncbi.nlm.nih.gov"):
            return h
    return f"DOI {m.group(1)}" if m else "(no DOI)"


def source_family(src) -> str:
    s = S(src)
    if not s:
        return ""
    if s.startswith("legacy:"):
        return "legacy import"
    if s == "manual":
        return "manual (inbox)"
    if s.startswith(("pmc_", "epmc")):
        return "PMC / Europe PMC"
    if "biorxiv" in s or "medrxiv" in s:
        return "bioRxiv / medRxiv"
    if s.startswith("arxiv"):
        return "arXiv"
    host = s.split(":", 1)[-1]
    if re.search(r"(repositor|dspace|eprints|handle|hal\.|zenodo|figshare|core\.ac|researchgate|academia\.edu|"
                 r"\.edu$|\.ac\.[a-z]{2}$|univ|bitstream)", host):
        return "repository"
    return "publisher / other web"


def best_source(m: pd.DataFrame) -> pd.Series:
    return m.apply(lambda r: S(r.get(f"source_{S(r.get('best_format'))}")) if S(r.get("best_format")) else "", axis=1)


def summary(m: pd.DataFrame) -> dict[str, pd.Series]:
    m = m.copy()
    m["status"] = m.status.astype("string")
    m["family"] = best_source(m).map(source_family)
    ok = m[m.status == "ok"]
    return {
        "status": m.status.value_counts(),
        "best_format": ok.best_format.value_counts(),
        "source_family": ok.family.value_counts(),
        "identity": ok.identity.fillna("unknown").value_counts() if "identity" in ok else pd.Series(dtype=int),
        "scanned_pdf": ok.pdf_scanned.astype("string").fillna("n/a").value_counts(),
    }


def _bin_year(y):
    y = pd.to_numeric(y, errors="coerce")
    return pd.cut(y, [0, 1979, 1989, 1999, 2004, 2009, 2014, 2019, 2100],
                  labels=["<1980", "1980s", "1990s", "2000-04", "2005-09", "2010-14", "2015-19", "2020+"]).astype("string")


def joined(m: pd.DataFrame, meta: pd.DataFrame | None) -> pd.DataFrame:
    d = m.copy()
    d["covered"] = d.status.astype("string").eq("ok").fillna(False).astype(bool)
    d["year_bin"] = _bin_year(d.year)
    if meta is not None and len(meta):
        extra = [c for c in meta.columns if c != "work_id" and c not in d.columns]
        d = d.merge(meta[["work_id"] + extra], on="work_id", how="left")
    return d


def by_group(d: pd.DataFrame, col: str, min_n: int = 30, top: int = 25) -> pd.DataFrame:
    g = d.groupby(d[col].astype("string").fillna("(missing)"))["covered"].agg(n="size", covered="sum")
    g = g[g.n >= min_n]
    g["coverage"] = (g.covered / g.n).round(3)
    overall = d.covered.mean()
    g["ratio_to_overall"] = (g.coverage / overall).round(2) if overall else np.nan
    return g.sort_values("n", ascending=False).head(top)


def bias(d: pd.DataFrame, cols, min_n: int = 30) -> pd.DataFrame:
    rows = []
    for c in cols:
        if c not in d.columns:
            continue
        g = by_group(d, c, min_n, top=1000)
        p = None
        try:
            from scipy.stats import chi2_contingency
            if len(g) > 1:
                p = chi2_contingency(np.c_[g.covered, g.n - g.covered])[1]
        except Exception:
            pass
        spread = (g.coverage.max() - g.coverage.min()) if len(g) else np.nan
        rows.append({"covariate": c, "levels": len(g), "min_coverage": g.coverage.min(),
                     "max_coverage": g.coverage.max(), "spread": round(spread, 3) if spread == spread else None,
                     "chi2_p": p, "lowest_level": g.coverage.idxmin() if len(g) else "",
                     "highest_level": g.coverage.idxmax() if len(g) else ""})
    return pd.DataFrame(rows).sort_values("spread", ascending=False)


def failures(m: pd.DataFrame) -> pd.DataFrame:
    f = m[m.status != "ok"]
    t = f.groupby(["status", f.fail_reason.fillna("").replace("", "(not tried)")]).size().rename("works")
    help_ = {"no_candidate": "no open-access copy known anywhere", "paywall": "only a paywalled publisher page",
             "abstract_page": "the open link shows only the abstract", "bot_challenge": "the site blocks robots",
             "denied": "the site refused (403/401)", "wrong_doc": "the link served another paper",
             "notfound": "dead link (404)", "timeout": "the site did not answer", "host_skipped":
             "skipped: the site refused too often in this run", "time_budget": "the work's time budget ran out (slow sites)", "error": "server error / broken link",
             "jats_no_body": "PMC record without full text", "pdf_one_page_stub": "a one-page stub PDF"}
    t = t.reset_index()
    t["meaning"] = t.fail_reason.map(help_).fillna("")
    return t.sort_values("works", ascending=False)


def hosts(att: pd.DataFrame, min_attempts: int = 10) -> pd.DataFrame:
    if att.empty:
        return att
    a = att.copy()
    a["success"] = a.verdict.eq("ok")
    a["refused"] = a.status.isin(["denied", "ratelimited"]) | a.verdict.isin(["bot_challenge", "paywall"])
    g = a.groupby("host").agg(attempts=("work_id", "size"), works=("work_id", "nunique"),
                              success=("success", "sum"), refused=("refused", "sum"),
                              median_ms=("ms", "median"))
    g["success_rate"] = (g.success / g.attempts).round(3)
    return g[g.attempts >= min_attempts].sort_values("attempts", ascending=False)


def manual_list(m: pd.DataFrame, meta: pd.DataFrame | None = None, ids_cache: dict | None = None) -> pd.DataFrame:
    """Missing works with a DOI, with the publisher host of their landing page, for library download."""
    d = m[(m.status.astype("string") != "ok") & m.doi.notna() & (m.doi.astype("string") != "")].copy()
    ids_cache = ids_cache or {}
    d["publisher"] = [publisher_of(doi, ids_cache.get(w)) for w, doi in zip(d.work_id, d.doi)]
    d["doi_link"] = "https://doi.org/" + d.doi.astype(str)
    d["inbox_name"] = d.doi.astype(str).str.replace("/", "_", regex=False) + ".pdf"
    cols = ["work_id", "doi", "doi_link", "inbox_name", "title", "year", "status", "fail_reason", "publisher"]
    if meta is not None:
        extra = [c for c in meta.columns if c != "work_id" and c not in cols][:6]
        d = d.merge(meta[["work_id"] + extra], on="work_id", how="left")
        cols += extra
    return d[cols].sort_values(["publisher", "year"], ascending=[True, False])
