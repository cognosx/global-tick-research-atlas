# Auto-generated mirror of notebooks/01_corpus/02b_document_types.ipynb

# # 02b · Document types, two levels (`gtra-doctype-v1`)
# 
# | Level 1 | Level 2 |
# |---|---|
# | research | original_article · short_communication · case_report · data_paper · methods_protocol · conference_paper · conference_abstract · thesis · research_chapter |
# | evidence_synthesis | systematic_review · meta_analysis · scoping_review · narrative_review · guideline_consensus · review_chapter |
# | scholarly_communication | editorial · commentary · letter · reply · news · book_review · erratum · retraction_notice · obituary |
# | non_scholarly_record | taxonomic_treatment · figure_or_supplement · dataset_record · repository_other · paratext |
# 
# **Part A, rules (run right after dedup):** PubMed publication types, then title patterns, Semantic Scholar types, Crossref and OpenAlex types, source type and page count, then a default. Every record keeps the rule, the signals and a strength.
# **Part B, LLM (run after 02c, so it sees the new abstracts):** only for records whose signals disagree, reviews without a subtype, weak title-only decisions, and short items without an abstract.
# **Part C:** a 300-record validation sheet for you.
# 
# Code: `src/gtra/doc_types.py`, `lookups.py`, `llm_label.py`. External answers are cached in `lookups/` and shared with 02c.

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

# 3 · Works + the OpenAlex fields we did not flatten (type_crossref, from the raw JSONL)
cols = ["oa_id","oa_title","oa_abstract","oa_year","oa_doi","oa_pmid","oa_mag","oa_type","oa_source_type","oa_journal","oa_first_page","oa_last_page","oa_is_retracted","oa_language","oa_has_grobid_xml"]
w = pd.read_parquet(CANON)
w = w[[c for c in cols if c in w.columns]].copy()
w["oa_id"] = w["oa_id"].map(G.short_id)
rf_path = OUT_T / "openalex_raw_fields.parquet"
rf = pd.read_parquet(rf_path) if rf_path.exists() else L.raw_fields(RAW, ("type_crossref",))
rf.to_parquet(rf_path, index=False)
w = w.merge(rf, on="oa_id", how="left")
print(f"{len(w):,} works"); print(w["oa_type"].value_counts().to_string()); print(w["type_crossref"].value_counts().head(10).to_string())

# 4 · Free lookups for type signals (also cache abstracts for 02c): PubMed, Semantic Scholar, DataCite
w["doi"]  = w["oa_doi"].map(L.norm_doi)
w["pmid"] = w["oa_pmid"].map(L.norm_pmid)
w["mag"]  = w["oa_mag"].fillna("").astype(str).str.replace(r"\D", "", regex=True) if "oa_mag" in w else ""
pm = L.pubmed_efetch(w.loc[w["pmid"].ne(""), "pmid"], KEYS["NCBI_API_KEY"])
w["s2_key"] = np.where(w["doi"].ne(""), "DOI:" + w["doi"], np.where(w["pmid"].ne(""), "PMID:" + w["pmid"],
                       np.where(w["mag"].ne(""), "MAG:" + w["mag"], "")))
s2 = L.s2_batch(w.loc[w["s2_key"].ne(""), "s2_key"], KEYS["S2_API_KEY"])
dc = L.datacite(w.loc[w["doi"].str.contains(r"10\.5281/|10\.6084/|10\.5061/|10\.17632/|10\.15468/"), "doi"])
w = (w.merge(pm.reindex(columns=["pmid", "pm_pubtypes", "pm_abstract"]), on="pmid", how="left")
      .merge(s2.reindex(columns=["s2_key", "s2_types"]), on="s2_key", how="left")
      .merge(dc.reindex(columns=["doi", "dc_type_general"]), on="doi", how="left"))
print(f"PubMed types: {w['pm_pubtypes'].notna().sum():,} | S2 types: {w['s2_types'].fillna('').ne('').sum():,} | DataCite: {w['dc_type_general'].notna().sum():,}")

# 5 · Part A: rules
types = T.classify(w)
types.to_parquet(OUT_T / "doc_types_rules.parquet", index=False)
print(pd.crosstab(types["doc_type_l2"], types["doctype_strength"], margins=True).to_string())
print("\nby level 1:\n" + types["doc_type_l1"].value_counts().to_string())
print("\nfor the LLM (part B):\n" + types["doctype_needs_llm"].replace("", "(none)").value_counts().to_string())

# ## Part B · LLM for the hard cases (run after 02c)
# Uses the enriched abstracts when `abstracts/abstracts_enriched.parquet` exists. Same engine safety as the screening: cached on Drive every 30 s, resumable, two models, luna breaks ties. `LIMIT` caps one run if you want to test first.

LIMIT = None                       # e.g. 200 for a first test
ab_path = OUT_A / "abstracts_enriched.parquet"
if ab_path.exists():
    ab = pd.read_parquet(ab_path, columns=["oa_id", "abstract"])
    w = w.drop(columns=["oa_abstract"]).merge(ab.rename(columns={"abstract": "oa_abstract"}), on="oa_id", how="left")
    types = T.classify(w)                     # re-run the rules: records that gained an abstract are no longer "short"
    types.to_parquet(OUT_T / "doc_types_rules.parquet", index=False)
    print("using enriched abstracts")
print(types["doctype_needs_llm"].replace("", "(none)").value_counts().to_string())
hard = w[w["oa_id"].isin(types.loc[types["doctype_needs_llm"].ne(""), "oa_id"])]
if LIMIT: hard = hard.sample(min(LIMIT, len(hard)), random_state=1)
print(f"{len(hard):,} records to the LLM")
lab = LL.label(hard, T.DOCTYPE_PROMPT, T.llm_message, T.DOCTYPE_LLM_TYPES, T.DOCTYPE_VERSION + "-llm",
               cache_dir=L.LOOKUP_DIR / "llm", providers=G.PRIMARY, tiebreak=G.TIEBREAK)
lab.to_parquet(OUT_T / "doc_types_llm.parquet", index=False)
types_final = T.apply_llm(types, lab)
types_final.to_parquet(OUT_T / "doc_types.parquet", index=False)
pd.crosstab(types_final["doc_type_l2"], types_final["doctype_rule"], margins=True)

# ## Part C · Validation: 300 records, stratified by type × rule (code `type_l2` in the sheet)

SHEET = OUT_T / "doc_types_validation.xlsx"
tf = pd.read_parquet(OUT_T / "doc_types.parquet") if (OUT_T / "doc_types.parquet").exists() else types
if not SHEET.exists():
    T.write_sheet(T.draw_sample(tf, w, n=300), SHEET); print("sheet ->", SHEET)
# after coding:
# T.score_sheet(SHEET, tf)
