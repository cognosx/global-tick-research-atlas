# Auto-generated mirror of notebooks/01_corpus/05_validation_screening.ipynb

# # 05 · Validation of the screening: adjudication + corpus-weighted metrics
# 
# The exact steps used on 2026-11-28 (code: `src/gtra/validation.py`):
# 1. load your blind codes (`gtra_validation_coding.xlsx`) and the model decisions
# 2. quick unweighted comparison
# 3. write the adjudication sheet (include/exclude disagreements only)
# 4. read your `final_class` decisions back
# 5. metrics weighted to the corpus with the sampling weights + stratified bootstrap 95% intervals
# 6. save labels (no abstracts) and the metrics table

from google.colab import drive; drive.mount('/content/drive')
pass  # shell: pip -q install pandas pyarrow openpyxl
import os, sys, glob
if not os.path.exists('/content/gtra'):
    pass  # shell: git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    pass  # shell: git -C /content/gtra pull -q
sys.path.insert(0, '/content/gtra/src')
import importlib, pandas as pd
from pathlib import Path
import gtra.validation as V; importlib.reload(V)
pd.set_option('display.max_columns', None)

ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"   # <-- yours
RUN    = "openalex_2026-11-26"
SCREEN = Path(f"{ROOT}/preprocessing_data/{RUN}/screening")
SHEET  = SCREEN / "gtra_validation_coding.xlsx"
ADJ    = SCREEN / "gtra_validation_adjudication.xlsx"     # or a .csv exported from Google Sheets

import gtra.rescreen as R
# FINAL decisions (pass 1 + 03c new abstracts + 03b pass 2); pass 1 only as a last resort
for f in [SCREEN / R.FINAL_NAME, SCREEN / "codes_pass1_pass2.parquet", SCREEN / "codes_v1abs.parquet"]:
    if f.exists():
        codes = pd.read_parquet(f); print("decisions from:", f.name); break
else:
    parts = sorted(glob.glob(str(SCREEN / "full" / "*" / "parts" / "part_*.parquet")))
    codes = pd.concat([pd.read_parquet(p) for p in parts]).drop_duplicates("oa_id", keep="last"); print("decisions from: PASS 1 ONLY")
_ = R.check_final(codes, SCREEN)                                   # must say OK
m = V.load_validation(SHEET, codes)
print(len(m), "coded records")
V.score_raw(m, ref="h0")

# Adjudication sheet (written once; fill final_class, then save it as ADJ)
if not ADJ.exists():
    V.write_adjudication(m, ADJ)

# After you filled final_class
m = V.apply_adjudication(m, ADJ)
rep = V.report(m, B=1000)
for k, v in rep.items():
    print("\n##", k); print(v.to_string(index=False))

# **Records coded on the title only that now have an abstract.** You (and the models in pass 1) saw only
# the title for these. The models now saw the abstract, so a disagreement here may be a fair change, not
# a model error. Re-code them from the abstract (column `final_class`) before trusting the specificity.

# Which coded records were seen on the title only (by you and pass 1) and now have an abstract?
from gtra.screen_llm import TICK_CLASSES
ab = pd.read_parquet(SCREEN.parent / "abstracts" / "abstracts_enriched.parquet", columns=["oa_id", "has_abstract", "abstract", "abstract_source"])
fro = pd.read_parquet(next((SCREEN / "full").glob("*/input.parquet")), columns=["oa_id", "screen_input"])
gained = set(ab.loc[ab["has_abstract"], "oa_id"]) & set(fro.loc[fro["screen_input"] == "title_only", "oa_id"])
rc = m[m["oa_id"].isin(gained)].merge(ab, on="oa_id", how="left")
rc["disagree"] = rc["h"].isin(TICK_CLASSES) != rc["gtra_class"].isin(TICK_CLASSES)
n_all = (m["h"].isin(TICK_CLASSES) != m["gtra_class"].isin(TICK_CLASSES)).sum()
print(f"{len(rc)} of {len(m)} coded records gained an abstract | include/exclude disagreements: {rc['disagree'].sum()} here vs {n_all} in the whole sample")
RECHECK = SCREEN / "validation_recheck_with_abstract.xlsx"
if not RECHECK.exists():
    out = rc.sort_values("disagree", ascending=False)[["record_no", "oa_id", "disagree", "title", "abstract_y", "abstract_source", "h", "gtra_class"]]
    out = out.rename(columns={"abstract_y": "abstract_now", "h": "your_label_title_only", "gtra_class": "model_now"}).assign(final_class="", memo="")
    out.to_excel(RECHECK, index=False)
print("->", RECHECK, " fill final_class ONLY where the abstract changes your label")

# After the re-check: apply both sheets together; these are the final v1.0 metrics
adj = pd.read_excel(ADJ) if str(ADJ).endswith(".xlsx") else pd.read_csv(ADJ)
rec = pd.read_excel(RECHECK)
both = pd.concat([adj[["record_no", "final_class"]], rec[["record_no", "final_class"]]]).dropna(subset=["final_class"])
both = both[both["final_class"].astype(str).str.strip().ne("")].drop_duplicates("record_no", keep="last")
m = V.apply_adjudication(m, both)
rep = V.report(m, B=1000)
print(rep["weighted_strict"].to_string(index=False))

# Save: labels for the repo (no abstracts) + metrics table for the methods
V.save_labels(m, SCREEN / "gtra_v1_validation_labels.parquet")
pd.concat([v.assign(table=k) for k, v in rep.items() if k != "unweighted"]).to_csv(SCREEN / "gtra_v1_validation_metrics.csv", index=False)
print("saved to", SCREEN)
