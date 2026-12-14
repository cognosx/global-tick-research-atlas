# %% [markdown]
# # 32 · Review sheets: blind second coder (screening) + fresh random sample of the full run (no LLM, no cost)
# 
# **A. Second coder.** About 150 of the 598 records coded by coder 1, drawn from the same strata in the same shares,
# shown exactly as coder 1 saw them (title + abstract), with **no label of coder 1 or of the models** in the file.
# Give `gtra_validation_coding_coder2.xlsx` to a second person (e.g. a partner) who has not seen the first sheet or the
# model answers; the classes tab explains each class. Cell 4 then gives Cohen's kappa (9 classes; include / exclude)
# with 95 % intervals and the disagreements to discuss.
# 
# **B. Fresh sample.** 100 papers of the full run that were **not** in the 200-paper pilot (the prompts were tuned on
# the pilot), drawn in proportion to the parser (JATS / GROBID / PDF...). One tab per extractor (up to 6 rows per paper)
# and a **coordinates** tab (records with coordinates from 30 papers, each with a map link). Type y / n in `ok`
# (note: what is wrong, or "missing ..."). Notebook 26 reads this workbook with the other check sheets and gives
# precision per extractor and parser with paper-level intervals. The sample is drawn once and kept.

# %%
# 1 · Setup
from google.colab import drive
drive.mount('/content/drive')
!pip -q install pandas pyarrow openpyxl
import os, sys, importlib, subprocess
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import pandas as pd
from pathlib import Path
import gtra.screen_llm as G, gtra.review_sheets as RS
for mod in (G, RS): importlib.reload(mod)
print("code version:", subprocess.run(["git", "-C", "/content/gtra", "log", "-1", "--format=%h %cs"], capture_output=True, text=True).stdout.strip())
pd.set_option('display.max_columns', None); pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 80)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
SCREEN = PRE / "screening"
SHEET1 = SCREEN / "gtra_validation_coding.xlsx"              # coder 1 (done)
SHEET2 = SCREEN / "gtra_validation_coding_coder2.xlsx"       # coder 2 (written once, then filled by the second person)
FT     = PRE / "fulltext_full"
FRESH  = FT / "fresh_check";  FRESH.mkdir(parents=True, exist_ok=True)
N_SECOND, N_FRESH, CAP, COORD_PAPERS = 150, 100, 6, 30

# %%
# 3 · A. Second-coder sheet (written once; never overwritten, so the second person's answers are safe)
if SHEET2.exists():
    print(f"{SHEET2.name} already exists: not rewritten")
else:
    S2 = RS.second_coder_sample(SHEET1, n=N_SECOND)
    RS.write_second_sheet(S2, SHEET2)
    print(f"written: {SHEET2.name} | {len(S2)} records | strata: {S2._stratum.nunique()} | "
          f"without abstract: {int(S2.coding_abstract.fillna('').eq('').sum())}")

# %%
# 4 · A. Agreement once coder 2 has filled the sheet (coder 1's blind codes, before adjudication)
c2 = pd.read_excel(SHEET2, sheet_name="coding")
done = c2["class"].astype(str).str.strip().str.lower().isin(G.CLASSES).sum()
print(f"coder 2: {done} of {len(c2)} records coded")
if done:
    AG = RS.agreement(SHEET1, SHEET2)
    display(AG["kappa"]); display(AG["confusion"])
    AG["kappa"].to_csv(SCREEN / "second_coder_kappa.csv", index=False)
    AG["disagreements"].to_csv(SCREEN / "second_coder_disagreements.csv", index=False)
    print("disagreements to discuss:"); display(AG["disagreements"].head(30))

# %%
# 5 · B. Fresh sample: 100 full-run papers not in the pilot, by parser (drawn once, kept)
samp_f = FRESH / "fresh_sample.parquet"
if samp_f.exists():
    FS = pd.read_parquet(samp_f)
else:
    papers = pd.read_parquet(FT / "facts_sampling_private.parquet", columns=["oa_id", "parser"])
    pilot = set(pd.read_parquet(PRE / "entities_pilot" / "fulltext_pilot" / "pilot_sample.parquet", columns=["oa_id"]).oa_id)
    FS = RS.draw_fresh(papers, exclude=pilot, n=N_FRESH)
    FS.to_parquet(samp_f, index=False)
print(f"fresh sample: {len(FS)} papers | by parser: {FS.parser.value_counts().to_dict()}")

# %%
# 6 · B. The workbook (private: it holds the evidence sentences). Rebuilding keeps the answers already typed.
def rd(name):
    f = FT / name
    return pd.read_parquet(f) if f.exists() else None
TABLES = {k: rd(f"facts_{k}_private.parquet") for k in
          ["prevalence", "infestation", "sampling", "risk_factors", "coinfections", "control", "lab_work"]}
TABLES["occurrences"] = rd("occurrences_checked_private.parquet")
TABLES["claims"] = rd("claims_private.parquet")
TABLES["gaps"] = rd("gaps_private.parquet")
TABLES["clinical"] = rd("clinical_private.parquet")
roles = rd("organism_roles_private.parquet")
TABLES["organism_roles"] = roles[roles.included.fillna(False).astype(bool)] if roles is not None and "included" in roles else roles
canon = pd.read_parquet(PRE / "dedupe/works_canonical.parquet", columns=["oa_id", "oa_doi"])
DOI = dict(zip(canon.oa_id.map(G.short_id), canon.oa_doi.fillna("").str.replace("https://doi.org/", "", regex=False)))
SH = RS.fresh_sheets(FS, TABLES, occ=TABLES["occurrences"], doi=DOI, cap=CAP, coord_papers=COORD_PAPERS)
f = RS.write_workbook(FRESH / "fresh_check.xlsx", SH)
display(RS.progress({k: pd.read_excel(f, sheet_name=k, dtype=str).fillna("") for k in SH}))
print(f"-> {f}  (fill ok = y / n; notebook 26 scores it)")
