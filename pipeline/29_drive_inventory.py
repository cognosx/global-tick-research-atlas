# %% [markdown]
# # 29 · Drive inventory: every file the pipeline made, what it is, which notebook made it (no LLM, no API)
# 
# Walks `data_raw/<run>`, `preprocessing_data/<run>`, `fulltext_store` and `release` on the Drive and lists every
# file with its size, date, rows and columns (parquet), the notebook that made it, its **kind** and its **purpose**:
# 
# | Kind | Meaning |
# | --- | --- |
# | raw | harvest or downloaded full texts: keep, never share as is |
# | result | a table to analyse |
# | result_private | contains quotes, evidence, names or inferred gender: stays private |
# | public | made to be shared |
# | review_sheet | for you to fill (cell 5 shows how much is filled) |
# | cache | saved LLM / API answers: keep, they make reruns free |
# | test / report / reference / log / release | prompt checks, summaries, name lists, logs, the release |
# 
# Folders with more than 500 files (downloaded PDFs, XML) become one summary row. Flags: `older_version` (an older
# prompt version of a file whose newer version exists), `duplicate_name`, `unknown` (not in the catalogue: tell me).
# Nothing is moved or deleted. Output: `inventory/drive_inventory_<date>.xlsx`. File names only, no content: the
# printed list can be saved to GitHub for review.

# %%
# 1 · Setup
from google.colab import drive
drive.mount('/content/drive')
!pip -q install pandas pyarrow openpyxl
import os, sys, importlib, datetime
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import pandas as pd
from pathlib import Path
import gtra.inventory as IV, gtra.extraction_validation as EV
for mod in (IV, EV): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 90)
pd.set_option('display.max_rows', 2000)

# %%
# 2 · Configuration
ROOT = Path("/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research")
RUN  = "openalex_2026-11-26"
SCAN = [f"data_raw/{RUN}", f"preprocessing_data/{RUN}", "fulltext_store", "release"]
OUT  = ROOT / "preprocessing_data" / RUN / "inventory";  OUT.mkdir(parents=True, exist_ok=True)
print("scanning:", [s for s in SCAN if (ROOT / s).exists()], "| missing:", [s for s in SCAN if not (ROOT / s).exists()])

# %%
# 3 · Scan (a few minutes on the Drive)
parts = []
for s in SCAN:
    if (ROOT / s).exists():
        print("->", s)
        d = IV.scan(ROOT / s)
        d["path"] = s + "/" + d.path; d["folder"] = s + "/" + d.folder.replace(".", "").str.strip("/")
        parts.append(d)
INV = IV.describe(pd.concat(parts, ignore_index=True))
S = IV.summaries(INV)
print(f"\nfiles: {int(INV.n_files.sum()):,} | size: {INV.size_mb.sum() / 1000:,.1f} GB")
display(S["by_kind"]); display(S["by_folder"]); display(S["by_notebook"])

# %%
# 4 · Every file, folder by folder (file names only): purpose, kind, size, rows
cols = ["name", "notebook", "kind", "size_mb", "rows", "columns", "modified", "older_version", "purpose"]
for folder, g in INV.sort_values(["folder", "name"]).groupby("folder", sort=True):
    print(f"\n=== {folder}  ({int(g.n_files.sum()):,} files, {g.size_mb.sum():,.1f} MB)")
    print(g[cols].to_string(index=False, max_colwidth=70))

# %%
# 5 · Check sheets: how much is filled (column `correct`, patents `is_tick_patent`)
rows = []
for p in INV[INV.kind.eq("review_sheet") & INV.ext.eq(".xlsx")].path:
    try:
        xl = pd.ExcelFile(ROOT / p)
        n = filled = 0
        for sh in xl.sheet_names:
            d = pd.read_excel(xl, sheet_name=sh, dtype=str)
            col = next((c for c in ("correct", "is_tick_patent", "final_class", "decision", "your_decision") if c in d), None)
            if col:
                n += len(d); filled += d[col].fillna("").str.strip().ne("").sum()
        rows.append({"sheet": p, "rows": n, "filled": filled, "left": n - filled})
    except Exception as e:
        rows.append({"sheet": p, "rows": None, "filled": None, "left": None, "error": str(e)[:80]})
RV = pd.DataFrame(rows); display(RV)

# %%
# 6 · To look at: unknown files, older versions, duplicates, very large files
print("unknown (not in the catalogue):"); display(INV[INV.kind.eq("unknown")][["path", "size_mb", "modified"]])
print("older versions (a newer one exists; candidates to archive):"); display(INV[INV.older_version][["path", "size_mb", "modified"]])
print("largest files:"); display(INV.sort_values("size_mb", ascending=False).head(15)[["path", "kind", "size_mb", "rows"]])

# %%
# 7 · Save the inventory
today = datetime.date.today().isoformat()
xp = OUT / f"drive_inventory_{today}.xlsx"
with pd.ExcelWriter(xp) as xw:
    INV.to_excel(xw, sheet_name="files", index=False)
    for k, v in S.items(): v.to_excel(xw, sheet_name=k, index=False)
    RV.to_excel(xw, sheet_name="check_sheets", index=False)
INV.to_csv(OUT / f"drive_inventory_{today}.csv", index=False)
print("->", xp)
