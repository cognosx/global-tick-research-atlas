# Auto-generated mirror of notebooks/01_corpus/06_entities_pilot.ipynb

# # 06 · Entity extraction pilot (`gtra-entities-pilot-v1`) — run AFTER the v1.0 freeze
# 
# Goal: decide which layer to trust for each facet before running the whole corpus.
# 
# | Facet | Layers tested |
# |---|---|
# | tick_taxa · pathogens | dictionary/regex · PubTator3 · LLM |
# | hosts (groups) · diseases · control_tools (classes) | dictionary · PubTator3 · LLM |
# | study_countries (where the work was done) | dictionary (country names) · LLM |
# | methods (controlled list) | LLM only |
# | relations tick–pathogen–host–country | LLM only, with a verbatim evidence span (reviewed, not scored here) |
# 
# Steps: 300 included real studies (stratified by class × abstract present) → three layers → one sheet,
# one row per record × facet. The **gold** column starts as the union of all layers: delete wrong items,
# add missing ones. Then cell 8 gives precision and recall per facet and per layer.
# 
# Abstracts stay on Drive (never GitHub/Zenodo). Code: `src/gtra/entities.py`, `llm_label.extract`.

# 1 · Setup
from google.colab import drive, userdata
drive.mount('/content/drive')
pass  # shell: pip -q install openai pandas pyarrow openpyxl xlsxwriter requests rapidfuzz pycountry
import os, sys, glob, json, importlib
if not os.path.exists('/content/gtra'):
    pass  # shell: git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    pass  # shell: git -C /content/gtra pull -q
sys.path.insert(0, '/content/gtra/src')
from gtra.secrets import load_keys
KEYS = load_keys()      # accepts your secret names (e.g. NCBI_KEY, OPENALEX_KEY)
import numpy as np, pandas as pd
from pathlib import Path
import gtra.entities as E, gtra.lookups as L, gtra.doc_types as T, gtra.abstract_enrich as A, gtra.llm_label as LL
import gtra.screen_llm as G, gtra.rescreen as R, gtra.validation as V, gtra.record_kind as RK, gtra.grobid as GB
for mod in (E, L, T, A, LL, G, R, V, RK, GB): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.max_colwidth', 100)

# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"   # <-- yours
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
RAW    = Path(f"{ROOT}/data_raw/{RUN}/A_ticks/raw")
CANON  = PRE / "dedupe/works_canonical.parquet"
OUT_A  = PRE / "abstracts"
OUT_E  = PRE / "entities_pilot";  OUT_E.mkdir(parents=True, exist_ok=True)
SCREEN = PRE / "screening"
L.LOOKUP_DIR = PRE / "lookups"          # shared cache of every external call (02b + 02c)
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
G.PROVIDERS["deepseek"]["model"]   = "deepseek-v4-flash"
G.PRIMARY, G.TIEBREAK = ["gpt_6_luna", "deepseek"], "gpt_6_luna"

# 3 · The frozen v1.0 corpus: screening + enriched abstracts + identifiers
scr = pd.read_parquet(SCREEN / "works_screened.parquet")
scr["oa_id"] = scr["oa_id"].map(G.short_id)
w = pd.read_parquet(CANON, columns=["oa_id", "oa_title", "oa_abstract", "oa_pmid", "oa_language", "oa_year"])
w["oa_id"] = w["oa_id"].map(G.short_id)
ab = pd.read_parquet(OUT_A / "abstracts_enriched.parquet", columns=["oa_id", "abstract"])
d = scr[["oa_id", "gtra_class", "gtra_include", "count_as_study"]].merge(w, on="oa_id", how="left").merge(ab, on="oa_id", how="left")
d["abstract"] = d["abstract"].fillna(d["oa_abstract"]).fillna("")
d = d[d["gtra_include"].fillna(False).astype(bool)]
print(f"{len(d):,} included records | studies {d['count_as_study'].sum():,} | with abstract {(d['abstract'].str.len() >= 100).mean():.1%}")

# 4 · Draw the 300-record pilot (fixed seed, saved; delete the file to redraw)
p = OUT_E / "pilot_sample.parquet"
sample = pd.read_parquet(p) if p.exists() else E.draw_pilot(d, n=300)
sample.to_parquet(p, index=False)
gone = ~sample["oa_id"].isin(d.loc[d["count_as_study"].fillna(False).astype(bool), "oa_id"])
if gone.any():                                   # decisions changed after the draw (03c / pass 2 / your decisions)
    print(f"{gone.sum()} pilot records are no longer included studies -> left out:", sample.loc[gone, "oa_id"].tolist())
    sample = sample[~gone].copy()
print(sample["_stratum"].value_counts().to_string())

# 5 · PubTator3 annotations for records with a PMID (cached in lookups/)
pm = sample["oa_pmid"].map(L.norm_pmid)
pt = E.pubtator(pm[pm != ""])
sample["pmid"] = pm
sample = sample.drop(columns=["pt_annotations"], errors="ignore").merge(pt, on="pmid", how="left")
print(f"PubTator3: {sample['pt_annotations'].notna().sum()} / {(pm != '').sum()} PMIDs annotated")

# 6 · LLM structured extraction (cached + backed up to Drive; resumable)
llm = LL.extract(sample, E.ENTITY_PROMPT, E.llm_message, E.llm_validate, E.ENTITY_VERSION,
                 cache_dir=OUT_E / "llm_cache", providers=("gpt_6_luna",), batch=4)
print({k: len(v) for k, v in llm.items()})
json.dump(llm, open(OUT_E / "llm_extractions.json", "w"), ensure_ascii=False)

# 7 · Build the layers table and the coding sheet (to code: entities_pilot_sheet_v2.xlsx)
layers = E.run_layers(sample, llm["gpt_6_luna"])
layers.to_parquet(OUT_E / "pilot_layers.parquet", index=False)
sheet = OUT_E / "entities_pilot_sheet_v2.xlsx"
if not sheet.exists():                       # never overwrite your coding
    E.write_pilot_sheet(sample, layers, sheet)
print(sheet)
layers.assign(n=layers["items"].map(len)).pivot_table(index="facet", columns="layer", values="n", aggfunc="mean").round(2)

# 7b · Relations proposed by the LLM, for reading (not scored)
rel = pd.DataFrame([dict(oa_id=k, **r) for k, o in llm["gpt_6_luna"].items() for r in o.get("relations", [])])
rel.to_csv(OUT_E / "pilot_relations.csv", index=False)
rel.head(20)

# 8 · Score (after coding). only_edited=True while you are still coding.
res = E.score_pilot(OUT_E / "entities_pilot_sheet_v2.xlsx", layers, only_edited=True)
res.to_csv(OUT_E / "pilot_scores.csv", index=False)

# 9 · Optional: NCBI Taxonomy IDs for tick names in your gold list (cached)
c = pd.read_excel(OUT_E / "entities_pilot_sheet_v2.xlsx", sheet_name="coding").fillna("")
names = sorted({x.strip() for s in c.loc[c["facet"] == "tick_taxa"].iloc[:, 6] for x in str(s).split(";") if x.strip()})
tax = E.ncbi_taxid(names, api_key=KEYS.get("NCBI_API_KEY"))
tax[tax["taxid"].str.startswith("ambiguous") | (tax["taxid"] == "")]

# **Decision rule (from the design):** a facet goes to the full corpus with the cheapest layer whose
# precision ≥ 0.90 and recall ≥ 0.80; otherwise the LLM layer, or dictionary + LLM union. Write the decision in `docs/decisions.md`.
