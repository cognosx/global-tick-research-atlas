# %% [markdown]
# # 27 · Is the full-text subset like the whole corpus? Coverage gaps and correction weights (no LLM, no API)
# 
# Everything taken from full texts (notebooks 11-20: facts, sequences, occurrences, claims, gaps, clinical cases)
# covers only the included papers with a parsed full text. Notebook 09 checks coverage on the older v11 paper list;
# this notebook uses the **final corpus** (`works_screened_final`, `gtra_include`) and the region of each study.
# 
# **Gives**
# 1. Coverage overall and by decade, open-access route, language, journal kind, regional journal, study income group,
#    continent and subfield: share with full text, ratio to the overall share, chi-square p, Cramer's V.
# 2. **Post-stratification weights** (study income group x decade x open-access route by default; small cells merged):
#    a full-text paper stands for the papers of its cell. Saved as `fulltext_weights.parquet` (oa_id, has_fulltext,
#    weight, cell) for every later analysis on full-text results.
# 3. Balance before / after weighting (standardised differences; |d| < 0.1 = balanced) and the effective sample size.
# 4. What the weights change on a few full-text results (sequences deposited, reporting checklist): weighted vs
#    unweighted, overall and by study income group.
# 
# **Two populations.** Closed-access papers are 40 % of the corpus but only 3 % have a full text, so with
# `POPULATION = "all"` a few hundred closed papers carry weights near 34 and the effective sample size falls a lot.
# Run it twice: `"open_access"` (main estimate for the open literature, mild weights) and `"all"` (whole corpus,
# sensitivity analysis). Files of the open-access run end in `_oa`.
# 
# **How to report.** Give full-text results with and without weights; if they differ, the weighted figure is the
# estimate for the corpus. Weights only fix differences in the variables used: a bias inside a cell (e.g. papers with
# an open full text being better reported) stays, so say so.

# %%
# 1 · Setup
from google.colab import drive
drive.mount('/content/drive')
!pip -q install pandas pyarrow openpyxl scipy pycountry country_converter
import os, sys, importlib
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
import gtra.screen_llm as G, gtra.rescreen as R, gtra.metadata_profile as M, gtra.coverage_weights as CW
for mod in (G, R, M, CW): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 80)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
HARV   = Path(f"{ROOT}/data_raw/{RUN}/A_ticks/works.parquet")
SCREEN = PRE / "screening"
PARSED = Path(ROOT) / "fulltext_store" / "parsed"
EQP    = PRE / "funding_equity" / "equity_per_paper.parquet"                  # notebook 17
OUT    = PRE / "fulltext_representativeness";  OUT.mkdir(parents=True, exist_ok=True)   # files of POPULATION="open_access" end in _oa
POPULATION = "all"            # "all" = every included paper; "open_access" = papers not closed (full texts cover ~68 % of them)
STRATA   = ["study_income", "decade", "oa_route"]       # weighting cells (most important first: merged from the end)
MIN_CELL = 20                                           # full texts needed in a cell before it is merged
COVARIATES = ["decade", "oa_route", "non_english", "journal_kind", "regional_journal", "study_income", "study_continent",
              "subfield"]

# %%
# 3 · Final corpus, covariates and which papers have a parsed full text
scr = pd.read_parquet(SCREEN / R.FINAL_NAME); scr["oa_id"] = scr.oa_id.map(G.short_id)
IDS = set(scr[scr.gtra_include.fillna(False).astype(bool)].oa_id)
want = ["oa_id", "oa_year", "oa_oa_status", "oa_apc_list_usd", "oa_apc_paid_usd", "oa_source_in_doaj", "oa_license", "oa_journal",
        "oa_field", "oa_subfield", "oa_publisher", "oa_source_type", "oa_language", "oa_is_retracted"]
have = set(pq.read_schema(HARV).names)
W = pd.read_parquet(HARV, columns=[c for c in want if c in have]); W["oa_id"] = W.oa_id.map(G.short_id)
W = W[W.oa_id.isin(IDS)].drop_duplicates("oa_id").reset_index(drop=True)
D = M.profile(W)
D["decade"] = (pd.to_numeric(D.year, errors="coerce") // 10 * 10).astype("Int64")
D["subfield"] = W.get("oa_subfield", pd.Series("", index=W.index)).fillna("").values
if EQP.exists():
    EQ = pd.read_parquet(EQP, columns=["oa_id", "study_income", "study_continent"]); EQ["oa_id"] = EQ.oa_id.map(G.short_id)
    D = D.merge(EQ.drop_duplicates("oa_id"), on="oa_id", how="left")
else:
    print("no equity_per_paper.parquet (notebook 17): study region not used"); D["study_income"] = ""; D["study_continent"] = ""
D["study_income"] = D.study_income.fillna("").replace("", "unknown")
D["study_continent"] = D.study_continent.fillna("").where(~D.study_continent.fillna("").str.contains(r"\|"), "several").replace("", "unknown")
FT_IDS = set(pq.read_table(PARSED / "sections.parquet", columns=["work_id"]).column("work_id").to_pylist())
D["has_fulltext"] = D.oa_id.isin(FT_IDS)
if POPULATION == "open_access":
    D = D[D.oa_route.ne("closed")].reset_index(drop=True)
print(f"population: {POPULATION} | papers: {len(D):,} | with a parsed full text: {D.has_fulltext.sum():,} ({D.has_fulltext.mean():.1%})")

# %%
# 4 · Coverage by covariate (largest spread first) and the detail of the three largest
LV, SM = CW.coverage_table(D, "has_fulltext", COVARIATES)
LV.to_csv(OUT / "coverage_by_level.csv", index=False); SM.to_csv(OUT / "coverage_summary.csv", index=False)
display(SM)
for c in SM.covariate.head(3):
    print(f"\n{c} (levels with 50+ papers):"); display(LV[LV.covariate.eq(c) & LV.papers.ge(50)].sort_values("share").round(3))

# %%
# 5 · Post-stratification weights (saved for every later analysis on full-text results)
w, cell, level = CW.poststrat_weights(D, "has_fulltext", STRATA, MIN_CELL)
D["weight"], D["cell"], D["cell_level"] = w.values, cell.values, level.values
SFX = "" if POPULATION == "all" else "_oa"
D[["oa_id", "has_fulltext", "weight", "cell", "cell_level"]].to_parquet(OUT / f"fulltext_weights{SFX}.parquet", index=False)
f = D[D.has_fulltext]
print(f"weights of full-text papers: median {f.weight.median():.2f}, 1-99 % {f.weight.quantile(.01):.2f}-{f.weight.quantile(.99):.2f}, "
      f"max {f.weight.max():.2f} | effective sample size {CW.kish_ess(f.weight):,.0f} of {len(f):,}")
print("cells merged (full strata = %d):" % len(STRATA), f.cell_level.value_counts().sort_index(ascending=False).to_dict())

# %%
# 6 · Balance: corpus vs full-text subset, before and after weighting
B = CW.balance(D, "has_fulltext", D.weight, COVARIATES); B.to_csv(OUT / f"balance{SFX}.csv", index=False)
S = B.assign(b=B.std_diff_before.abs(), a=B.std_diff_after.abs()).groupby("covariate")[["b", "a"]].max().round(3)
S.columns = ["max |d| before", "max |d| after"]; display(S.sort_values("max |d| before", ascending=False))
print("|d| < 0.1 = balanced. Covariates not in STRATA may stay unbalanced: add the worst one to STRATA if it matters.")
display(B[B.std_diff_before.abs() >= 0.1].sort_values("std_diff_before", key=abs, ascending=False).head(15))

# %%
# 7 · What the weights change on full-text results (weighted vs unweighted; add your own outcomes to OUTCOMES)
OUTCOMES = []
SQ = PRE / "sequences_resistance" / "sequences_per_paper.parquet"                # notebook 18
if SQ.exists():
    s = pd.read_parquet(SQ); s["oa_id"] = s.oa_id.map(G.short_id)
    D["deposited_own_sequences"] = D.oa_id.map(dict(zip(s.oa_id, s.n_own.fillna(0).gt(0).astype(int))))
    D.loc[D.has_fulltext & D.deposited_own_sequences.isna(), "deposited_own_sequences"] = 0     # no accession found = 0
    OUTCOMES.append("deposited_own_sequences")
CK = PRE / "entities_pilot" / "gaps_quality_pilot" / "reporting_checklist.parquet"    # notebook 19 (pilot only)
if CK.exists():
    k = pd.read_parquet(CK); k["oa_id"] = k.oa_id.map(G.short_id)
    num = [c for c in k.columns if c != "oa_id" and pd.api.types.is_numeric_dtype(k[c]) and ("score" in c or "share" in c)]
    if num:
        D["checklist_" + num[0]] = D.oa_id.map(dict(zip(k.oa_id, k[num[0]]))); OUTCOMES.append("checklist_" + num[0])
CMP = pd.concat([CW.compare(D, "has_fulltext", D.weight, o, by="study_income") for o in OUTCOMES], ignore_index=True) if OUTCOMES else pd.DataFrame()
if len(CMP):
    CMP.to_csv(OUT / f"weighted_vs_unweighted{SFX}.csv", index=False); display(CMP)
    print("overall differences above ~2 points: report the weighted figure as the corpus estimate (and both in the supplement)")
else:
    print("no full-text outcome found yet (run notebooks 18 / 19 / 13 first)")
