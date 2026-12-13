# %% [markdown]
# # 28 · Data release: the atlas as linked tables (no LLM, no API)
# 
# Assembles every output of notebooks 01-27 into one release folder organised by **what one row is**
# (see `docs/DATA_MODEL.md`):
# 
# | Folder | Tables |
# | --- | --- |
# | `1_core/` | papers · authorships · cited_works · funding · grants · authorship_roles · paper_roles |
# | `2_content/` | abstracts_open · facts (sampling, prevalence, infestation, lab work, strains, control, co-infections, risk factors, environment) · tick_records (Darwin Core) · organism_roles · network_links · sequences · resistance · clinical_cases · research_gaps · first_report_claims · reporting_quality · statements · rules_per_paper · identification_keys · tested_absent · keywords |
# | `3_links/` | clinical_trials · trial_paper_links · trial_ids_in_papers · patent_families · patent_paper_links · policy_citations |
# | `4_reference/` | countries · tick_taxa · funders · journals |
# | `5_indicators/` | country_year · country_profiles · species_profiles · women_authors (aggregates only) |
# | `6_quality/` | screening_accuracy · extraction_accuracy · fulltext_coverage · fulltext_balance |
# 
# Plus `data_dictionary.xlsx` (every table and column), `datapackage.json` (standard metadata), `README.md`,
# `manifest.csv` (source of each table, columns removed) and `gtra_<version>.duckdb` (all tables, queryable with SQL),
# zipped for Zenodo.
# 
# **What is shared** (`OPEN_DATA = True`): everything OpenAlex publishes openly (CC0): titles, authors with names,
# ORCID iDs and affiliations as printed (e-mail addresses masked), institutions, keywords, MeSH, topics, funders,
# reference lists, citations by year; abstracts only of papers under CC BY, CC0 or public domain. **Never shared**:
# other abstracts, full texts, quotes and evidence sentences (copyright), inferred gender per person (only aggregates
# with 10+ papers per cell). The privacy check (cell 4) must be empty before writing. `OPEN_DATA = False` gives a
# stricter release with IDs only and no abstracts.
# 
# **Versions**: `INCLUDE_PILOT = True` builds a *preview* that also takes the 200-paper pilot tables (marked
# `stage = pilot`); the v1.0 release uses the full run only (`INCLUDE_PILOT = False`, after notebook 13).

# %%
# 1 · Setup
from google.colab import drive
drive.mount('/content/drive')
!pip -q install pandas pyarrow openpyxl pycountry country_converter duckdb
import os, sys, importlib, shutil, datetime
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import numpy as np, pandas as pd
from pathlib import Path
import gtra.screen_llm as G, gtra.rescreen as R, gtra.release as RL, gtra.dataset as D
for mod in (G, R, RL, D): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 60)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
HARV   = Path(f"{ROOT}/data_raw/{RUN}/A_ticks/works.parquet")
AUTH   = Path(f"{ROOT}/data_raw/{RUN}/A_ticks/authorships.parquet")
SCREEN = PRE / "screening"
VERSION       = "v0.9-preview"       # "v1.0" for the release
INCLUDE_PILOT = True                 # False for v1.0 (full run only)
OPEN_DATA     = True                 # True: everything openly allowed (OpenAlex names, ORCID, affiliations as printed with
                                     # e-mails masked; abstracts of CC BY / CC0 papers). False: stricter (IDs only).
OUT    = Path(ROOT) / "release" / f"gtra_{VERSION}"
INCOME = D.wb_income_groups(PRE / "reference" / "wb_income_groups.csv")
TODAY  = datetime.date.today().isoformat()
print("release folder:", OUT)

# %%
# 3 · Build every table (a few minutes): what was found, from where, and what was removed
T, M = RL.build(PRE, HARV, AUTH, SCREEN / R.FINAL_NAME, include_pilot=INCLUDE_PILOT, income=INCOME, open_data=OPEN_DATA)
ok = M[M.status.eq("ok")]
print(f"tables built: {len(ok)} of {len(M)} | rows: {int(ok.rows.sum()):,} | pilot tables: {int(ok.stage.eq('pilot').sum())}")
display(M[["layer", "table", "status", "rows", "columns", "stage", "source"]])
miss = M[M.status.ne("ok")].merge(pd.DataFrame([(s.name, s.notebook) for s in RL.SPECS], columns=["table", "notebook"]), on="table")
if len(miss):
    print("missing (run the notebook shown, then rebuild):"); display(miss[["layer", "table", "notebook"]])
print("columns removed for privacy / copyright:"); display(M[M.dropped_columns.fillna("").ne("")][["table", "dropped_columns"]])

# %%
# 4 · Privacy check: must be empty before writing
PR = RL.privacy_check(T, open_data=OPEN_DATA)
if len(PR):
    display(PR)
    raise SystemExit("privacy problems: fix (or add the column to the private pattern in release.py) before writing")
print("privacy check: no problem found")

# %%
# 5 · A first look: the papers table and the country indicators
P = T["papers"]
print(f"papers: {len(P):,} rows x {P.shape[1]} columns | columns by module prefix:")
pref = pd.Series([c.split("_")[0] + "_" if c.split("_")[0] in {"funding", "grants", "seq", "idkey", "roles", "policy", "trial",
                  "patent", "doctype"} else "(core)" for c in P.columns]).value_counts()
print(pref.to_dict())
if "country_profiles" in T:
    display(T["country_profiles"].sort_values("papers", ascending=False).head(15))

# %%
# 6 · Write the release folder and a zip for Zenodo
if OUT.exists():
    shutil.rmtree(OUT)
RL.write(T, M, OUT, VERSION, TODAY)
zp = shutil.make_archive(str(OUT), "zip", root_dir=OUT)
size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
print(f"written: {OUT} ({size:,.0f} MB) | zip: {zp} ({Path(zp).stat().st_size / 1e6:,.0f} MB)")
for layer in sorted(p.name for p in OUT.iterdir() if p.is_dir()):
    print(f"  {layer}/: " + ", ".join(sorted(f.stem for f in (OUT / layer).glob("*.parquet"))))

# %%
# 7 · Try it: SQL on the whole atlas with DuckDB
import duckdb
con = duckdb.connect(str(OUT / f"gtra_{VERSION}.duckdb"), read_only=True)
print(con.execute("show tables").df().name.tolist())
q = """select study_income, count(*) papers, round(avg(local_first::int), 3) local_first, round(avg(no_author_in_study_country::int), 3) no_local_author
       from papers where study_income is not null and study_income != '' group by 1 order by 2 desc"""
try:
    display(con.execute(q).df())
except Exception as e:                       # flags stored as text in some runs
    print("example query needs a cast for this release:", str(e)[:200])
con.close()
