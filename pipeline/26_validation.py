# %% [markdown]
# # 26 · Validation: accuracy of every extractor from your check sheets (no LLM, no API; rerun after each sheet you fill)
# 
# **Reads** the check sheets of notebooks 11, 12, 14, 16, 17, 18, 19, 20 and 25 (column `correct`: yes / no / unsure;
# patents: `is_tick_patent`), and the screening metrics already computed by notebook 05.
# 
# **Gives**
# - **Progress**: rows filled and left, per sheet.
# - **Accuracy table** (for the methods section): per extractor and per stratum (field, table, role, relevance...): rows
#   checked, yes / no / unsure, precision with two 95 % intervals: Wilson (rows independent) and a paper-level bootstrap
#   (rows of one paper resampled together: the honest one). Below 50 checked rows the figure is flagged "too few".
# - **By study region**: precision by income group and continent of the study, to show the tools work as well on
#   papers from low- and middle-income countries (needed before any equity claim).
# - **Errors**: every `no` with your fix, and the items you noted as missed, to correct prompts and rules.
# - **Methods text**: one sentence per extractor.
# 
# Precision only: recall needs papers read from start to end (a later step). Your fix notes are kept in the Drive
# folder, not on GitHub.

# %%
# 1 · Setup
from google.colab import drive
drive.mount('/content/drive')
!pip -q install pandas pyarrow openpyxl
import os, sys, importlib
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import numpy as np, pandas as pd
from pathlib import Path
import gtra.screen_llm as G, gtra.extraction_validation as EV
for mod in (G, EV): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 80)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
SCREEN = PRE / "screening"
EQP    = PRE / "funding_equity" / "equity_per_paper.parquet"
OUT    = PRE / "validation";  OUT.mkdir(parents=True, exist_ok=True)
for s in EV.SHEETS:
    print(f"nb {s['nb']:>2} {'found  ' if (PRE / s['path']).exists() else 'missing'} {s['path']}")

# %%
# 3 · Load the sheets; what is left to fill
D = EV.load(PRE)
D.assign(v=D.v.astype(str)).to_parquet(OUT / "checked_items.parquet", index=False)
PROG = EV.progress(D); PROG.to_csv(OUT / "progress.csv", index=False)
print(f"{len(D):,} rows in {D.extractor.nunique()} sheets | filled {D.v.notna().sum():,} | left {D.v.isna().sum():,}")
display(PROG)

# %%
# 4 · Accuracy per extractor and per stratum (+ the screening, from notebook 05)
T = EV.score(D, by=("extractor",))
TS = EV.score(D, by=("extractor", "stratum"))
SM = SCREEN / "gtra_v1_validation_metrics_final.csv"
if SM.exists():
    print("screening (notebook 05, weighted to the corpus, 598 records):"); display(pd.read_csv(SM))
display(T.drop(columns=["wilson_low", "wilson_high"]))
display(TS[TS.checked > 0].sort_values(["extractor", "precision"]))
with pd.ExcelWriter(OUT / "accuracy.xlsx") as xw:
    T.to_excel(xw, sheet_name="by_extractor", index=False); TS.to_excel(xw, sheet_name="by_stratum", index=False)
    PROG.to_excel(xw, sheet_name="progress", index=False)
low = TS[(TS.checked >= 20) & (TS.precision < 0.85)]
if len(low):
    print("strata below 85 % precision (at least 20 rows checked): fix these first"); display(low[["extractor", "stratum", "checked", "precision"]])

# %%
# 5 · Does accuracy differ by study region? (papers from low- and middle-income countries vs high-income)
if EQP.exists():
    EQ = pd.read_parquet(EQP, columns=["oa_id", "study_income", "study_continent"])
    EQ["oa_id"] = EQ.oa_id.map(G.short_id)
    DR = D.assign(oa_id=D.oa_id.map(G.short_id)).merge(EQ, on="oa_id", how="left")
    DR["study_income"] = DR.study_income.fillna("").replace("", "unknown")
    DR["lmic"] = np.where(DR.study_income.isin(["low", "lower_middle", "upper_middle"]), "LMIC study",
                 np.where(DR.study_income.eq("high"), "HIC study", "unknown / several"))
    R1 = EV.score(DR, by=("extractor", "lmic")); R1.to_csv(OUT / "accuracy_by_lmic.csv", index=False)
    display(R1[R1.checked > 0][["extractor", "lmic", "checked", "papers", "precision", "paper_boot_low", "paper_boot_high", "too_few"]])
    R2 = EV.score(DR, by=("study_continent",)); R2.to_csv(OUT / "accuracy_by_continent.csv", index=False)
    display(R2[R2.checked > 0][["study_continent", "checked", "papers", "precision", "paper_boot_low", "paper_boot_high"]])
    print("if the LMIC intervals are wide: add papers from LMIC studies to the sheets (target 50+ rows per group)")
else:
    print("no equity_per_paper.parquet: run notebook 17 first")

# %%
# 6 · Errors and missed items you noted (private: stays in the Drive folder)
E = EV.errors(D); E.to_excel(OUT / "validation_errors.xlsx", index=False)
print(f"{len(E):,} rows (wrong or missed) -> {OUT / 'validation_errors.xlsx'}")
display(E.groupby(["nb", "extractor", "stratum"]).size().rename("errors").sort_values(ascending=False).head(20).to_frame())

# %%
# 7 · Methods text (one sentence per extractor), saved as methods_validation.txt
txt = EV.methods_text(T)
(OUT / "methods_validation.txt").write_text(txt); print(txt or "nothing checked yet")
