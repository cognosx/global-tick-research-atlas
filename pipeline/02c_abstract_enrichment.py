# Auto-generated mirror of notebooks/01_corpus/02c_abstract_enrichment.ipynb

# # 02c · Abstract enrichment: every identifier, every free database, with provenance
# 
# Order: **free and fast** → **keyed** → **slow title searches**. Each step only asks about records still missing an abstract. Every external answer is cached in `lookups/`, so re-running costs nothing.
# 
# | Phase | Sources | Looked up by |
# |---|---|---|
# | free, fast | OpenAlex (base), PubMed, NCBI DOI→PMID→PubMed, Europe PMC (incl. AGRICOLA, preprints), Semantic Scholar batch, Crossref, DataCite, OpenAIRE | PMID, DOI, MAG |
# | keyed | Lens.org (`LENS_TOKEN`), CORE (`CORE_API_KEY`, works slowly without), OpenAlex GROBID full text (`OPENALEX_API_KEY`, 100 credits per file, capped) | DOI, OpenAlex ID |
# | slow | title search: Europe PMC, Semantic Scholar match, Crossref, CORE, CiNii (experimental, Japanese only) | title + year |
# 
# **Acceptance:** ≥ 100 characters, not a placeholder, not the title. By ID: titles ≥ 70% similar. By title search: ≥ 92% and year ± 1. Abstracts stay on Drive (never GitHub or Zenodo).
# 
# Keys are optional Colab secrets: `NCBI_API_KEY` (ncbi.nlm.nih.gov/account), `S2_API_KEY` (semanticscholar.org/product/api), `LENS_TOKEN` (lens.org, free non-commercial), `CORE_API_KEY` (core.ac.uk/services/api), `OPENALEX_API_KEY`, `CINII_APPID`.

# 1 · Setup
from google.colab import drive, userdata
drive.mount('/content/drive')
pass  # shell: pip -q install openai pandas pyarrow openpyxl xlsxwriter requests rapidfuzz
import os, sys, glob, json, importlib
if not os.path.exists('/content/gtra'):
    pass  # shell: git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    pass  # shell: git -C /content/gtra pull -q
sys.path.insert(0, '/content/gtra/src')
KEYS = {}
for k in ["OPENAI_API_KEY", "DEEPSEEK_API_KEY", "OPENALEX_API_KEY", "NCBI_API_KEY", "S2_API_KEY",
          "LENS_TOKEN", "CORE_API_KEY", "CINII_APPID"]:
    try:
        KEYS[k] = os.environ[k] = userdata.get(k); print(f"{k:17s} set")
    except Exception:
        KEYS[k] = None; print(f"{k:17s} -")
import numpy as np, pandas as pd
from pathlib import Path
import gtra.lookups as L, gtra.doc_types as T, gtra.abstract_enrich as A, gtra.llm_label as LL
import gtra.screen_llm as G, gtra.rescreen as R, gtra.validation as V, gtra.record_kind as RK
for mod in (L, T, A, LL, G, R, V, RK): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.max_colwidth', 100)

# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"   # <-- yours
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
RAW    = Path(f"{ROOT}/data_raw/{RUN}/A_ticks/raw")
CANON  = PRE / "dedupe/works_canonical.parquet"
OUT_T  = PRE / "doc_types";  OUT_T.mkdir(parents=True, exist_ok=True)
OUT_A  = PRE / "abstracts";  OUT_A.mkdir(parents=True, exist_ok=True)
SCREEN = PRE / "screening"
L.LOOKUP_DIR = PRE / "lookups"          # shared cache of every external call (02b + 02c)
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
G.PROVIDERS["deepseek"]["model"]   = "deepseek-v4-flash"
G.PRIMARY, G.TIEBREAK = ["gpt_6_luna", "deepseek"], "gpt_6_luna"

# 3 · Works + abstracts already found (PubMed fill of notebook 03)
cols = ["oa_id","oa_title","oa_abstract","oa_year","oa_doi","oa_pmid","oa_mag","oa_type","oa_source_type","oa_journal","oa_first_page","oa_last_page","oa_is_retracted","oa_language","oa_has_grobid_xml"]
w = pd.read_parquet(CANON)
w = w[[c for c in cols if c in w.columns]].copy()
w["oa_id"] = w["oa_id"].map(G.short_id)
existing = {}
pm_path = SCREEN / "pubmed_abstracts.parquet"
if pm_path.exists():
    p = pd.read_parquet(pm_path); existing = {k: (a, "pubmed") for k, a in zip(p["oa_id"], p["abstract"])}
E = A.Enricher(w, existing)

# 4 · FREE + FAST (re-run safe: answers are cached)
E.pubmed(KEYS["NCBI_API_KEY"])
E.pubmed_via_doi(KEYS["NCBI_API_KEY"])
E.europepmc()
E.semantic_scholar(KEYS["S2_API_KEY"])
E.crossref()
E.datacite()
E.openaire()
E.result().to_parquet(OUT_A / "abstracts_enriched.parquet", index=False)      # checkpoint
pd.DataFrame(E.log)

# 5 · KEYED (each is skipped politely when its key is missing)
E.lens(KEYS["LENS_TOKEN"])
E.core(KEYS["CORE_API_KEY"])
GROBID_MAX = 900          # ~1,000 files/day on a free OpenAlex key; re-run tomorrow for more
has_gx = set(w.loc[w.get("oa_has_grobid_xml", pd.Series(False, index=w.index)).fillna(False).astype(bool), "oa_id"])
E.openalex_grobid(KEYS["OPENALEX_API_KEY"], has_gx, GROBID_MAX)
E.result().to_parquet(OUT_A / "abstracts_enriched.parquet", index=False)
pd.DataFrame(E.log)

# 6 · SLOW: title searches (one request per record; resumable). Japanese records also try CiNii.
for src, key in [("europepmc_title", None), ("s2_title", KEYS["S2_API_KEY"]), ("crossref_title", None),
                 ("core_title", KEYS["CORE_API_KEY"])]:
    E.title_search(src, key)
    E.result().to_parquet(OUT_A / "abstracts_enriched.parquet", index=False)
ja = w.set_index("oa_id")["oa_language"].eq("ja")
E.title_search("cinii_title", KEYS["CINII_APPID"], only=ja)      # experimental: check a few by hand
E.result().to_parquet(OUT_A / "abstracts_enriched.parquet", index=False)
pd.DataFrame(E.log)

# 7 · Coverage report + a sample per source to check by eye
types = pd.read_parquet(OUT_T / "doc_types_rules.parquet") if (OUT_T / "doc_types_rules.parquet").exists() else None
rep = E.report(types)
with pd.ExcelWriter(OUT_A / "abstract_coverage_report.xlsx", engine="xlsxwriter") as xw:
    for k, v in rep.items(): v.to_excel(xw, sheet_name=k[:31], index=False)
    r = E.result().merge(w[["oa_id", "oa_title", "oa_year"]], on="oa_id")
    samp = (r[r["has_abstract"]].groupby("abstract_source", group_keys=False)
             .apply(lambda g: g.sample(min(20, len(g)), random_state=1)))
    samp.assign(abstract=samp["abstract"].str.slice(0, 600)).to_excel(xw, sheet_name="check_by_eye", index=False)
for k, v in rep.items():
    print(f"\n## {k}"); print(v.to_string(index=False))
