# %% [markdown]
# # 30 · Tick names and ranges against the world list (no LLM; GBIF only for names not on the list)
# 
# NCBI and GBIF resolve names to taxa, but neither is the reference for tick nomenclature. This notebook checks every
# tick name and every tick record against the **world list of hard ticks with their countries**:
# Guglielmone, Nava & Robbins (2023), Zootaxa 5251, <https://doi.org/10.11646/zootaxa.5251.1.1>, published on GBIF as
# a CC0 checklist (<https://doi.org/10.15468/2b9vbx>, 763 species). The parsed list ships with the repo
# (`data/lexicon/world_list_hard_ticks.parquet`); cell 3 can refresh it from GBIF.
# 
# Per name: `wl_status` = valid / synonym (old combination, subspecies, or GBIF backbone synonym) / genus /
# soft_tick (Argasidae: not in this list, NCBI / GBIF result kept) / not_listed / not_species, and `wl_name`.
# Per record: `in_known_range` (the record's country is in the species' country list; False = **review**: a
# misidentification or a genuine new record, compare with the first-report claims) and `taxon_complex` (dated
# complexes: e.g. *Amblyomma cajennense* before 2015 stays *A. cajennense* s.l.; the list in `tick_checklist.COMPLEXES`
# is a starting point for a tick taxonomist to confirm).
# 
# Outputs (`fulltext_full/world_list/`): `tick_names_world_list.csv`, `occurrence_dwc_world_list_public.csv`
# (the Darwin Core records + the four columns, used by notebook 28), `outside_known_range.xlsx` (to review, with
# an `ok` column), summary.

# %%
# 1 · Setup
from google.colab import drive
drive.mount('/content/drive')
!pip -q install pandas pyarrow openpyxl requests pycountry country_converter
import os, sys, importlib, subprocess
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import pandas as pd
from pathlib import Path
import gtra.screen_llm as G, gtra.lookups as L, gtra.tick_checklist as TC
for mod in (G, L, TC): importlib.reload(mod)
print("code version:", subprocess.run(["git", "-C", "/content/gtra", "log", "-1", "--format=%h %cs"], capture_output=True, text=True).stdout.strip(),
      "| pandas", pd.__version__)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 80)

# %%
# 2 · Configuration
ROOT  = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN   = "openalex_2026-11-26"
PRE   = Path(f"{ROOT}/preprocessing_data/{RUN}")
CANON = PRE / "dedupe/works_canonical.parquet"
FT    = PRE / "fulltext_full"
OUT   = FT / "world_list";  OUT.mkdir(parents=True, exist_ok=True)
L.LOOKUP_DIR = PRE / "lookups"                     # same GBIF cache as notebooks 07 and 13
WL_FILE = Path("/content/gtra/data/lexicon/world_list_hard_ticks.parquet")
REFRESH = False                                     # True: download the list again from GBIF (~800 calls, ~3 min)

# %%
# 3 · World list, tick records (Darwin Core of notebook 13) and the abstract-level tick names (notebook 07)
WL = TC.fetch_world_list(OUT / "world_list_hard_ticks.parquet", refresh=True) if REFRESH else pd.read_parquet(WL_FILE)
WL.drop(columns=["distribution_text"], errors="ignore").to_parquet(OUT / "world_list_hard_ticks.parquet", index=False)
print(f"world list: {len(WL):,} hard-tick species ({int(WL.fossil.sum())} fossil) | with countries: "
      f"{int(WL.countries_iso3.ne('').sum()):,}")
dwc_f = sorted(FT.glob("occurrence_dwc_*_public.csv"))
dwc_f = [f for f in dwc_f if "world_list" not in f.name][-1]
DWC = pd.read_csv(dwc_f, dtype=str, keep_default_na=False)
DWC["oa_id"] = DWC.occurrenceID.str.split(":").str[1]
yr = pd.read_parquet(CANON, columns=["oa_id", "oa_year"]).assign(oa_id=lambda d: d.oa_id.map(G.short_id))
PUBYEAR = DWC.oa_id.map(dict(zip(yr.oa_id, yr.oa_year)))
ab = sorted((PRE / "entities_full" / "release_v11" / "public").glob("paper_organisms_full_*.parquet"))
ABN = pd.read_parquet(ab[-1]) if ab else pd.DataFrame()
ab_ticks = ABN[ABN.org_type.astype(str).eq("tick")].org_name if {"org_type", "org_name"} <= set(ABN.columns) else pd.Series(dtype=str)
print(f"records: {len(DWC):,} from {dwc_f.name} | abstract-level tick names: {ab_ticks.nunique():,}")

# %%
# 4 · Every distinct tick name: world-list status (GBIF backbone only for the names not found directly)
ALL = pd.Series(list(DWC.scientificName) + list(ab_ticks)).astype(str)
ALL = ALL[ALL.str.strip().ne("")]
first = TC.check_names(ALL.unique(), WL)
ask = first[first.wl_status.eq("not_listed")].name.tolist()
GB = L.gbif_names(ask) if ask else pd.DataFrame(columns=L.GBIF_COLS)
NAMES = TC.check_names(ALL.unique(), WL, GB)
cnt = ALL.value_counts()
NAMES["mentions"] = NAMES.name.map(cnt).fillna(0).astype(int)
NAMES = NAMES.sort_values("mentions", ascending=False)
NAMES.to_csv(OUT / "tick_names_world_list.csv", index=False)
print("names by status:", NAMES.wl_status.value_counts().to_dict())
print("mentions by status:", NAMES.groupby("wl_status").mentions.sum().to_dict())
print("\nmost frequent names NOT on the world list (check: misspelling, new species, synonym GBIF does not know):")
display(NAMES[NAMES.wl_status.eq("not_listed")].head(30))
print("\nsynonyms mapped to a valid name:"); display(NAMES[NAMES.wl_status.eq("synonym")].head(20))

# %%
# 5 · Tick records: status, known range, dated complexes
D = TC.check_records(DWC.drop(columns="oa_id"), WL, NAMES, year=PUBYEAR)
D.to_csv(OUT / "occurrence_dwc_world_list_public.csv", index=False)
SUM = TC.summary(D); SUM.to_csv(OUT / "world_list_summary.csv", index=False); display(SUM)
pres = D[D.occurrenceStatus.eq("present")] if "occurrenceStatus" in D else D
chk = pres.in_known_range.notna()
print(f"present records with a checkable range: {int(chk.sum()):,} | outside the known range: "
      f"{int(pres.in_known_range.eq(False).sum()):,} ({100 * pres.in_known_range.eq(False).sum() / max(chk.sum(), 1):.1f} %)")
OUTR = TC.outside_range(pres)
print("species x country outside the known range (most records first):"); display(OUTR.head(30))
print("kept at complex level:", D[D.taxon_complex.ne("")].taxon_complex.value_counts().to_dict())

# %%
# 6 · Review sheet: records outside the known range, one row per species x country (ok = y: real record, n: likely
#     misidentification; the papers are listed). Typed answers are kept when the sheet is rebuilt.
rev_f = OUT / "outside_known_range.xlsx"
x = pres[pres.in_known_range.eq(False)].assign(paper=lambda d: d.references)
R6 = (x.groupby(["wl_name", "countryCode"]).agg(records=("occurrenceID", "size"), papers=("paper", lambda s: " ".join(sorted(set(s)))[:1500]),
                                                  years=("eventDate", lambda s: ", ".join(sorted({v[:4] for v in s if v}))[:200]))
      .reset_index().sort_values("records", ascending=False))
R6["ok"], R6["note"] = "", ""
if rev_f.exists():
    old = pd.read_excel(rev_f, dtype=str).fillna("")
    keep = old.set_index(["wl_name", "countryCode"])[["ok", "note"]].to_dict("index")
    for i, r in R6.iterrows():
        k = keep.get((r.wl_name, r.countryCode))
        if k:
            R6.loc[i, ["ok", "note"]] = [k["ok"], k["note"]]
R6 = R6[["ok", "wl_name", "countryCode", "records", "years", "papers", "note"]]
R6.to_excel(rev_f, index=False)
print(f"review sheet: {rev_f.name} | {len(R6):,} species x country pairs | answered {int(R6.ok.ne('').sum()):,}")
