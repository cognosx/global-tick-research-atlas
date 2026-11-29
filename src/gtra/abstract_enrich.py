"""
Abstract enrichment (02c): best possible abstract coverage, with provenance.

Order (each step only asks about records still missing an abstract):
  FREE + FAST   openalex (baseline) -> pubmed (PMID) -> pubmed (DOI->PMID via NCBI)
                -> europepmc (DOI) -> semantic scholar batch (DOI/PMID/MAG) -> crossref (DOI)
                -> datacite (repository DOIs) -> openaire (DOI)
  KEYED         lens (DOI, LENS_TOKEN) -> core (DOI, CORE_API_KEY optional)
                -> openalex grobid full text (OpenAlex ID, credits, capped per run)
  SLOW          title search: europepmc -> semantic scholar match -> crossref -> core
                -> cinii (experimental, Japanese records only)

Acceptance (every source):
  * cleaned abstract >= 100 characters, not a placeholder, not just the title
  * matched by ID: candidate title similarity >= 70 (titles can differ by subtitle, case,
    translation) or year within 1 when the source gave no title
  * matched by title search: similarity >= 92 AND year within 1
Each record keeps abstract_source, abstract_matched_by, abstract_match_score.
Abstracts stay on Drive: never commit them to GitHub or Zenodo.
"""
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

from . import lookups as L

try:
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover
    fuzz = None

MIN_CHARS = 100
ID_MIN_SCORE, TITLE_MIN_SCORE = 70, 92
PLACEHOLDER = re.compile(
    r"(?i)^(no abstract( available)?|abstract not available|\[?abstract unavailable\]?|n/?a|none|"
    r"this article has no abstract|not available|unknown|abstract|résumé|resumen|resumo|"
    r"an abstract is not available.*|summary not available|preview not available.*)\.?$")
COPYRIGHT = re.compile(r"(?i)^(©|\(c\)|copyright|all rights reserved|this is an open access article)")


def _ct(t) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", L.S(t).lower())).strip()


def title_score(a, b) -> float:
    a, b = _ct(a), _ct(b)
    if not a or not b:
        return 0.0
    return float(fuzz.token_sort_ratio(a, b)) if fuzz else (100.0 if a == b else 0.0)


def usable(abstract, title="") -> bool:
    a = L.clean_text(abstract)
    if len(a) < MIN_CHARS or PLACEHOLDER.match(a) or COPYRIGHT.match(a):
        return False
    return title_score(a, title) < 95


def _year_ok(y1, y2, tol=1) -> bool:
    try:
        return abs(int(str(y1)[:4]) - int(str(y2)[:4])) <= tol
    except (ValueError, TypeError):
        return True                      # unknown year never blocks an ID match


class Enricher:
    def __init__(self, works: pd.DataFrame, existing: dict[str, tuple[str, str]] | None = None):
        """works: oa_id, oa_title, oa_year, oa_doi, oa_pmid, oa_mag, oa_language, oa_abstract.
        existing: {oa_id: (abstract, source)} found earlier (e.g. PubMed fill of notebook 03)."""
        w = works.copy()
        w["oa_id"] = w["oa_id"].map(lambda x: L.S(x).rsplit("/", 1)[-1])
        w["doi"] = w.get("oa_doi", pd.Series("", index=w.index)).map(L.norm_doi)
        w["pmid"] = w.get("oa_pmid", pd.Series("", index=w.index)).map(L.norm_pmid)
        w["mag"] = w.get("oa_mag", pd.Series("", index=w.index)).map(lambda x: re.sub(r"\D", "", L.S(x)))
        self.w = w.set_index("oa_id")
        self.w["abstract"] = ""
        self.w["abstract_source"] = ""
        self.w["abstract_matched_by"] = ""
        self.w["abstract_match_score"] = np.nan
        base = self.w.get("oa_abstract", pd.Series("", index=self.w.index)).fillna("").map(L.clean_text)
        ok = [usable(a, t) for a, t in zip(base, self.w["oa_title"])]
        self.w.loc[ok, "abstract"] = base[ok]
        self.w.loc[ok, "abstract_source"] = "openalex"
        self.w.loc[ok, "abstract_matched_by"] = "self"
        for k, (a, src) in (existing or {}).items():
            if k in self.w.index and not self.w.at[k, "abstract"] and usable(a, self.w.at[k, "oa_title"]):
                self._set(k, a, src, "pmid", 100.0)
        self.log = [{"step": "start", "with_abstract": int(self.has().sum()), "added": int(self.has().sum())}]
        self._report_step("start")

    # --------------------------------------------------------------- helpers
    def has(self) -> pd.Series:
        return self.w["abstract"].str.len() >= MIN_CHARS

    def missing(self) -> pd.DataFrame:
        return self.w[~self.has()]

    def _set(self, k, abstract, source, by, score):
        self.w.at[k, "abstract"] = L.clean_text(abstract)
        self.w.at[k, "abstract_source"] = source
        self.w.at[k, "abstract_matched_by"] = by
        self.w.at[k, "abstract_match_score"] = score

    def _report_step(self, name, added=None):
        n, tot = int(self.has().sum()), len(self.w)
        if added is not None:
            self.log.append({"step": name, "with_abstract": n, "added": added})
        print(f"[{name}] coverage {n:,}/{tot:,} ({n / tot:.1%})" + (f"  +{added:,}" if added is not None else ""),
              file=sys.stderr)

    def _accept_by_key(self, step, cands: pd.DataFrame, key: str, key_col_ours: str, tcol: str, acol: str,
                       ycol: str | None = None, alt: str | None = None):
        """cands has columns key, tcol (title), acol (abstract)[, ycol]. Matched by an identifier."""
        if cands is None or cands.empty or acol not in cands.columns or key not in cands.columns:
            self._report_step(step, 0)
            return 0
        miss = self.missing()
        c = cands.dropna(subset=[acol]).drop_duplicates(key).set_index(key)
        added = 0
        for oid, kval in miss[key_col_ours].items():
            if not kval or kval not in c.index:
                continue
            row = c.loc[kval]
            ab = L.S(row[acol]) or (L.S(row[alt]) if alt and alt in row else "")
            if not usable(ab, self.w.at[oid, "oa_title"]):
                continue
            sc = title_score(self.w.at[oid, "oa_title"], row[tcol]) if tcol in row and L.S(row[tcol]) else np.nan
            if not np.isnan(sc) and sc < ID_MIN_SCORE:
                continue
            if np.isnan(sc) and ycol and not _year_ok(self.w.at[oid, "oa_year"], row.get(ycol)):
                continue
            self._set(oid, ab, step, key_col_ours, sc)
            added += 1
        self._report_step(step, added)
        return added

    # --------------------------------------------------------------- FREE + FAST
    def pubmed(self, api_key=None):
        m = self.missing()
        res = L.pubmed_efetch(m["pmid"][m["pmid"].ne("")], api_key)
        return self._accept_by_key("pubmed", res, "pmid", "pmid", "pm_title", "pm_abstract", "pm_year")

    def pubmed_via_doi(self, api_key=None):
        m = self.missing()
        mp = L.ncbi_doi_to_pmid(m["doi"][m["doi"].ne("") & m["pmid"].eq("")], api_key)
        if mp.empty:
            self._report_step("pubmed_via_doi", 0)
            return 0
        d2p = dict(zip(mp["doi"], mp["pmid"]))
        self.w["pmid_from_doi"] = self.w["doi"].map(d2p).fillna("")
        res = L.pubmed_efetch(mp["pmid"], api_key)
        return self._accept_by_key("pubmed_via_doi", res, "pmid", "pmid_from_doi", "pm_title", "pm_abstract", "pm_year")

    def europepmc(self):
        m = self.missing()
        res = L.europepmc_doi(m["doi"][m["doi"].ne("")])
        return self._accept_by_key("europepmc", res, "doi", "doi", "ep_title", "ep_abstract", "ep_year")

    def semantic_scholar(self, key=None, use_tldr=False):
        m = self.missing()
        ids = (["DOI:" + d for d in m["doi"] if d] + ["PMID:" + p for p in m.loc[m["doi"].eq(""), "pmid"] if p]
               + ["MAG:" + g for g in m.loc[m["doi"].eq("") & m["pmid"].eq(""), "mag"] if g])
        res = L.s2_batch(ids, key)
        self.w["s2_key"] = np.where(self.w["doi"].ne(""), "DOI:" + self.w["doi"],
                                    np.where(self.w["pmid"].ne(""), "PMID:" + self.w["pmid"],
                                             np.where(self.w["mag"].ne(""), "MAG:" + self.w["mag"], "")))
        n = self._accept_by_key("semantic_scholar", res, "s2_key", "s2_key", "s2_title", "s2_abstract", "s2_year")
        if use_tldr:   # one-sentence machine summary: flagged, off by default
            res2 = res.assign(s2_abstract=res["s2_tldr"])
            n += self._accept_by_key("semantic_scholar_tldr", res2, "s2_key", "s2_key", "s2_title", "s2_abstract", "s2_year")
        return n

    def crossref(self):
        m = self.missing()
        res = L.crossref_batch(m["doi"][m["doi"].ne("")])
        return self._accept_by_key("crossref", res, "doi", "doi", "cr_title", "cr_abstract", "cr_year")

    def datacite(self):
        m = self.missing()
        rep = m["doi"][m["doi"].str.contains(r"10\.5281/|10\.6084/|10\.5061/|10\.17632/|10\.15468/", regex=True)]
        res = L.datacite(rep)
        return self._accept_by_key("datacite", res, "doi", "doi", "dc_title", "dc_abstract", "dc_year")

    def openaire(self):
        m = self.missing()
        res = L.openaire_doi(m["doi"][m["doi"].ne("")])
        return self._accept_by_key("openaire", res, "doi", "doi", "oe_title", "oe_abstract")

    # --------------------------------------------------------------- KEYED
    def lens(self, token):
        m = self.missing()
        res = L.lens_doi(m["doi"][m["doi"].ne("")], token)
        return self._accept_by_key("lens", res, "doi", "doi", "ln_title", "ln_abstract", "ln_year")

    def core(self, key=None, allow_without_key=False):
        if not key and not allow_without_key:
            print("[core] no CORE_API_KEY: skipped (without a key it takes hours; free key at core.ac.uk/services/api)",
                  file=sys.stderr)
            self._report_step("core", 0)
            return 0
        m = self.missing()
        res = L.core_doi(m["doi"][m["doi"].ne("")], key)
        return self._accept_by_key("core", res, "doi", "doi", "co_title", "co_abstract", "co_year")

    def openalex_grobid(self, key, has_grobid: set | None = None, max_files=900):
        m = self.missing()
        ids = [i for i in m.index if has_grobid is None or i in has_grobid]
        res = L.openalex_grobid(ids, key, max_files)
        self.w["oa_id_col"] = self.w.index
        return self._accept_by_key("openalex_grobid", res, "oa_id", "oa_id_col", "gx_title", "gx_abstract")

    # --------------------------------------------------------------- SLOW, ID-based: open-access PDF + GROBID
    def grobid_pdf(self, server: str, raw_dir=None, use_unpaywall: bool = True, hf_token=None,
                   workers: int = 4, max_records: int | None = None):
        """PDF links from the harvest's raw OpenAlex JSON, then Unpaywall; GROBID reads the header."""
        from . import grobid as GB
        if not server:
            print("[grobid_pdf] no GROBID server: skipped", file=sys.stderr)
            self._report_step("grobid_pdf", 0)
            return 0
        m = self.missing()
        links = GB.pdf_links_from_raw(raw_dir) if raw_dir else pd.DataFrame(columns=["oa_id", "pdf_urls"])
        links = links[links["oa_id"].isin(m.index)]
        if use_unpaywall:
            rest = m[~m.index.isin(links["oa_id"]) & m["doi"].ne("")]
            up = GB.unpaywall(rest["doi"])
            if len(up):
                d2u = dict(zip(up["doi"], up["up_pdf_urls"]))
                extra = [{"oa_id": i, "pdf_urls": d2u[d].split("|")} for i, d in rest["doi"].items() if d in d2u]
                links = pd.concat([links, pd.DataFrame(extra, columns=["oa_id", "pdf_urls"])], ignore_index=True)
        print(f"[grobid_pdf] {len(links):,} records without abstract have an open-access PDF link", file=sys.stderr)
        res = GB.header_abstracts(links, server, hf_token, workers, max_records)
        self.w["oa_id_col"] = self.w.index
        return self._accept_by_key("grobid_pdf", res, "oa_id", "oa_id_col", "gp_title", "gp_abstract")

    # --------------------------------------------------------------- SLOW (title search)
    def title_search(self, source, key=None, only=None):
        if source == "core_title" and not key:
            print("[core_title] no CORE_API_KEY: skipped", file=sys.stderr)
            self._report_step(source, 0)
            return 0
        m = self.missing()
        if only is not None:
            m = m[only.reindex(m.index).fillna(False)]
        m = m[m["oa_title"].fillna("").str.split().str.len() >= 4]       # too short to search safely
        res = L.title_search(source, m.reset_index()[["oa_id", "oa_title"]], key)
        if res is None or res.empty:
            self._report_step(source, 0)
            return 0
        added = 0
        for _, r in res.iterrows():
            oid = r["oa_id"]
            if oid not in m.index or self.w.at[oid, "abstract"]:
                continue
            sc = title_score(self.w.at[oid, "oa_title"], r["t_title"])
            if sc >= TITLE_MIN_SCORE and _year_ok(self.w.at[oid, "oa_year"], r["t_year"]) and \
                    usable(r["t_abstract"], self.w.at[oid, "oa_title"]):
                self._set(oid, r["t_abstract"], source, "title", sc)
                added += 1
        self._report_step(source, added)
        return added

    # --------------------------------------------------------------- outputs
    def result(self) -> pd.DataFrame:
        out = self.w.reset_index()[["oa_id", "abstract", "abstract_source", "abstract_matched_by", "abstract_match_score"]]
        out["has_abstract"] = out["abstract"].str.len() >= MIN_CHARS
        return out

    def report(self, extra: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
        r = self.w.reset_index()
        r["has_abstract"] = r["abstract"].str.len() >= MIN_CHARS
        steps = pd.DataFrame(self.log)
        steps["coverage"] = (steps["with_abstract"] / len(r)).round(4)
        yr = pd.to_numeric(r.get("oa_year"), errors="coerce")
        r["year_group"] = pd.cut(yr, [1999, 2004, 2009, 2014, 2019, 2024, 2030],
                                 labels=["2000-04", "2005-09", "2010-14", "2015-19", "2020-24", "2025-27"])
        out = {"steps": steps,
               "by_source": r["abstract_source"].replace("", "(none)").value_counts().rename_axis("source").reset_index(name="n"),
               "by_year": r.groupby("year_group", observed=True)["has_abstract"].agg(["size", "mean"]).round(3).reset_index(),
               "by_language": r.groupby(r.get("oa_language", pd.Series("?", index=r.index)).fillna("?"))["has_abstract"]
                               .agg(["size", "mean"]).round(3).sort_values("size", ascending=False).head(15).reset_index(),
               "by_identifier": r.assign(ids=np.select([r["doi"].ne("") & r["pmid"].ne(""), r["doi"].ne(""), r["pmid"].ne("")],
                                                       ["DOI+PMID", "DOI only", "PMID only"], "no DOI/PMID"))
                                  .groupby("ids")["has_abstract"].agg(["size", "mean"]).round(3).reset_index()}
        if extra is not None and "doc_type_l1" in extra.columns:
            t = r.merge(extra[["oa_id", "doc_type_l1"]], on="oa_id", how="left")
            out["by_type"] = t.groupby("doc_type_l1")["has_abstract"].agg(["size", "mean"]).round(3).reset_index()
        return out
