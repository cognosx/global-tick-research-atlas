# Auto-generated mirror of notebooks/01_corpus/03c_rescreen_new_abstracts.ipynb

# # 03c · Re-screen every record that gained an abstract (`gtra-screen-v1-abs`)
# 
# Records screened on title only in notebook 03 and that now have an abstract (from 02c) are screened again with the **same prompt**, under a new version name. The cache key is (record, model, version), not the text, so reusing `gtra-screen-v1` would return the old title-only answers.
# 
# Then: merge (the new decision replaces the old one; the old one is kept as `*_prev`) → transition table → validation re-scored → run **03b** on what is still uncertain.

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
G.DRIVE_CACHE = str(SCREEN / "gtra_screen_cache.jsonl"); G.LOCAL_CACHE = "/content/gtra_screen_cache.jsonl"
G.BACKUP_SECONDS = 30
ABS_VERSION = "gtra-screen-v1-abs"
G.check_providers()

# 3 · Which records gained an abstract?
frozen = pd.read_parquet(next((SCREEN / "full").glob("*/input.parquet")))
ab = pd.read_parquet(OUT_A / "abstracts_enriched.parquet")
had = set(frozen.loc[frozen["screen_input"] == "title_abstract", "oa_id"])
gain = ab[ab["has_abstract"] & ~ab["oa_id"].isin(had) & ab["oa_id"].isin(frozen["oa_id"])]
print(f"{len(gain):,} records screened on title only now have an abstract")
print(gain["abstract_source"].value_counts().to_string())
w = pd.read_parquet(CANON, columns=["oa_id", "oa_title", "oa_abstract", "oa_keywords", "oa_year", "oa_type", "oa_doi", "oa_journal", "oa_language"])
w["oa_id"] = w["oa_id"].map(G.short_id)
df = G.prepare(w[w["oa_id"].isin(gain["oa_id"])], abstract_extra=dict(zip(gain["oa_id"], gain["abstract"])))
print(df["screen_input"].value_counts().to_string())

# 4 · Screen them (same prompt, new version; resumable, saved to Drive every 30 s)
cache = G.restore_cache()
try:
    with G.prompt_override(G.SYSTEM_PROMPT, ABS_VERSION):
        res = G.screen(df, cache=cache)
finally:
    G.backup_cache(); G.cache_status(len(df), version=ABS_VERSION)
res.to_parquet(SCREEN / "rescreen_new_abstracts.parquet", index=False)

# 5 · Merge: the new decision replaces the title-only one; transition table
parts = sorted(glob.glob(str(SCREEN / "full" / "*" / "parts" / "part_*.parquet")))
codes = pd.concat([pd.read_parquet(p) for p in parts]).drop_duplicates("oa_id", keep="last")
merged = R.merge_decisions(codes, res, "v1abs")
merged.to_parquet(SCREEN / "codes_v1abs.parquet", index=False)
print(f"\nincluded before {codes['gtra_include'].sum():,} -> after {merged['gtra_include'].astype(bool).sum():,}")

# 6 · Validation re-scored on the merged decisions (corpus-weighted)
m = V.load_validation(SCREEN / "gtra_validation_coding.xlsx", merged)
m = V.apply_adjudication(m, SCREEN / "gtra_validation_adjudication.xlsx")
rep = V.report(m, B=1000)
print(rep["weighted_strict"].to_string(index=False))
pd.concat([v.assign(table=k) for k, v in rep.items() if k != "unweighted"]).to_csv(SCREEN / "validation_metrics_v1abs.csv", index=False)
# next: notebook 03b (it reads codes_v1abs.parquet and the enriched abstracts)
