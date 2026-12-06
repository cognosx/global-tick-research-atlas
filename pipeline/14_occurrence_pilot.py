# %% [markdown]
# # 14 · Occurrence records pilot: species x place x date x life stage x count, from the full text
# 
# **Why.** The entity and facts extractions give species, places, dates and GPS points as separate lists. The most
# reused form of tick data is the occurrence record ("this species, at this point, on this date, this stage, this
# many"), which feeds species distribution and climate models, seasonality studies and GBIF. This pilot asks the model
# for exactly that, row by row from the site / month / host tables, with explicit absences, and nothing invented (no
# coordinates from place names, no summed totals, no dates more precise than written).
# 
# **Design.** Same 200 papers and same inputs as notebook 12 (title, abstract, keywords, Methods + Results + tables),
# one paper per call, prompt `gtra-occurrence-ft-pilot-v1`, regression set of 10 cases first (cell 5b).
# 
# **Checks against the text (no cost):** species written in the text, count written, coordinates also found by the
# rule-based extractor (notebook 12), hemisphere consistent with the country, year written and not after publication,
# species also in the entity answer (notebook 11). **Outputs** (`entities_pilot/occurrence_pilot/`): occurrence
# table, Darwin Core table (public: no quotes; private: with evidence), checks, and `occurrence_review.xlsx` (30
# papers) for your check: precision AND missing records.

# %%
# 1 · Setup
from google.colab import drive, userdata
drive.mount('/content/drive')
!pip -q install openai pandas pyarrow openpyxl xlsxwriter requests rapidfuzz pycountry country_converter
import os, sys, json, importlib
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
from gtra.secrets import load_keys
KEYS = load_keys()
import numpy as np, pandas as pd
from pathlib import Path
import gtra.entities as E, gtra.llm_label as LL, gtra.screen_llm as G
import gtra.fulltext_extract as F, gtra.fulltext_facts as X, gtra.fulltext_occurrence as O, gtra.regression as RG
for mod in (G, E, LL, F, X, O, RG): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 80)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
CANON  = PRE / "dedupe/works_canonical.parquet"
OUT_E  = PRE / "entities_pilot"
LLM_CACHE = OUT_E / "llm_cache"
OUT_FT = OUT_E / "fulltext_pilot"                         # notebook 11: the 200-paper sample
OUT_O  = OUT_E / "occurrence_pilot";  OUT_O.mkdir(parents=True, exist_ok=True)
PARSED = Path(ROOT) / "fulltext_store" / "parsed"
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
OCC_VERSION = O.OCC_VERSION
PRICE_IN, PRICE_OUT = None, None                          # <-- $ per 1M input / output tokens, to see the cost

# %%
# 3 · The 200-paper sample with Methods + Results + tables (as notebook 12), DOI and year for the Darwin Core table
S = pd.read_parquet(OUT_FT / "pilot_sample.parquet")
ids = S.oa_id.tolist()
secs = pd.read_parquet(PARSED / "sections.parquet", columns=["work_id", "order", "canonical", "heading", "text"],
                       filters=[("work_id", "in", ids)])
docs_t = pd.read_parquet(PARSED / "documents.parquet", columns=["work_id", "abstract", "keywords"], filters=[("work_id", "in", ids)])
kw = pd.read_parquet(PRE / "entities_full" / "keywords.parquet")
objs = pd.read_parquet(PARSED / "objects.parquet", filters=[("work_id", "in", ids)])
S = F.prepare(S, secs, docs_t, kw, objs)
w = pd.read_parquet(CANON, columns=["oa_id", "oa_doi", "oa_year"]); w["oa_id"] = w.oa_id.map(G.short_id)
S = S.drop(columns=["oa_doi", "oa_year"], errors="ignore").merge(w, on="oa_id", how="left")
TEXTS = dict(zip(S.oa_id, S.oa_title.fillna("") + "\n" + S.abstract.fillna("") + "\n" + S.kw_author.fillna("") + "\n" + S.full_text.fillna("")))
print(f"{len(S)} papers | with tables: {S.full_text.str.contains('## TABLES AND FIGURES').sum()}")

# %%
# 4 · Regression check (10 short test texts: site x species table, S/W coordinates, months, cited species, lab colony,
#     explicit absence, date range, no geocoding, ticks from hosts, life stages). 10 small calls, cached.
RUN_REGRESSION = False                         # True once per prompt version
REG = RG.run("occurrence", cache_dir=LLM_CACHE, call=RUN_REGRESSION)
REG.to_csv(OUT_O / f"regression_{OCC_VERSION}.csv", index=False)
REG_OK = len(REG) > 0 and bool(REG.passed.all())
display(REG[~REG.passed][["case", "why", "check", "got"]])

# %%
# 5 · Estimate before paying (answers are longer than facts: one record per table cell)
done = LL.cached_answers(S, OCC_VERSION, LLM_CACHE)["gpt_6_luna"]
todo = S[~S.oa_id.isin(done)]
tin = (len(O.OCC_PROMPT) * len(todo) + todo.full_text.str.len().sum() + todo.abstract.str.len().sum()) / 4
tout = len(todo) * 10000 / 4
print(f"already answered: {len(done)} | to ask: {len(todo)} | ≈ {tin / 1e6:,.2f} M input + {tout / 1e6:,.2f} M output tokens")
if PRICE_IN and PRICE_OUT:
    print(f"≈ ${tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT:,.2f}")

# %%
# 6 · LLM run (set RUN_LLM = True after reading 4 and 5). Safe to stop and rerun: answers are cached.
RUN_LLM = False
RUN_DESPITE_FAILED_REGRESSION = False
LL.WORKERS = 8
if RUN_LLM:
    assert REG_OK or RUN_DESPITE_FAILED_REGRESSION, "the prompt fails regression checks (cell 4)"
    LL.extract(S, O.OCC_PROMPT, O.message_occ, O.validate_occ, OCC_VERSION, cache_dir=LLM_CACHE,
               providers=("gpt_6_luna",), batch=1)
ANS = {w: O.validate_occ(o) for w, o in LL.cached_answers(S, OCC_VERSION, LLM_CACHE)["gpt_6_luna"].items()}
print(f"answers: {len(ANS)} of {len(S)}")
NO = S[~S.oa_id.isin(ANS)]
if len(NO):                                    # usually a reply cut short or not valid JSON: rerun this cell once
    print("no answer for:", dict(zip(NO.oa_id, NO.full_text.str.len())), "(characters of text)")

# %%
# 7 · Occurrence table + checks against the text
assert ANS, "No answers yet: run cell 6 with RUN_LLM = True."
OCC = O.table(ANS, S)
ENT = LL.cached_answers(S, F.FT_VERSION, LLM_CACHE)["gpt_6_luna"]
REV_IDS = {w for w in S.oa_id if F.is_review(ENT.get(w))}
CHK = O.checks(OCC, TEXTS, dict(zip(S.oa_id, S.oa_year)))
CHK["review_paper"] = CHK.oa_id.isin(REV_IDS)
KNOWN = {w: F._items(F.clean(o), "tick_mentions") for w, o in ENT.items()}     # full names of the entity answer
CHK = O.scientific_names(CHK, TEXTS, known=KNOWN)                               # I. ricinus -> Ixodes ricinus ...
print(f"tick names: {CHK.species.nunique()} as written -> {CHK.scientificName.nunique()} after expanding abbreviations")
CHK.to_parquet(OUT_O / "occurrences_checked.parquet", index=False)
print(f"reviews in the sample: {len(REV_IDS)} (their records are compiled, not field data: kept apart below)")
display(O.summary(CHK[~CHK.review_paper]))
print("papers with at least one record, by study class:")
cls = S.set_index("oa_id").gtra_class
display(pd.DataFrame({"papers": cls.value_counts(), "with records": cls[cls.index.isin(set(OCC.oa_id))].value_counts()}).fillna(0).astype(int))

# %%
# 8 · Records that fail a check (to read first) and species missing from the entity answer of notebook 11.
#     A hemisphere failure is often an error in the paper itself (e.g. "17°07'W" for Slovakia): the Darwin Core table
#     then keeps the coordinates only as written, with a remark. Non-tick taxa (fleas...) are set aside.
display(CHK[CHK.taxon_group.ne("tick")].groupby("taxon_group").species.agg(lambda s: s.value_counts().to_dict()))
bad = CHK[~CHK.review_paper & CHK.taxon_group.eq("tick") & (~CHK.species_in_text | ~CHK.count_in_text | CHK.coords_in_rules.eq(False)
          | CHK.coords_sign_ok.eq(False) | CHK.year_ok.eq(False) | CHK.year_in_text.eq(False))]
print(f"records failing a check: {len(bad)} of {(~CHK.review_paper).sum()}")
display(bad[["oa_id", "species", "count", "place", "lat", "lon", "date_from", "species_in_text", "count_in_text",
             "coords_in_rules", "coords_sign_ok", "year_in_text", "year_ok", "evidence"]].head(30))
ent_ticks = {w: {F._gnorm(x).split()[-1] for x in F._items(F.clean(o), "tick_mentions") if F._gnorm(x)} for w, o in ENT.items()}
miss = CHK[CHK.status.eq("present") & CHK.level.eq("species")]
miss = miss[[F._gnorm(s).split()[-1] not in ent_ticks.get(w, set()) for w, s in zip(miss.oa_id, miss.species)]]
print(f"present species-level records whose species is not in the entity tick list: {len(miss)} "
      f"({miss.oa_id.nunique()} papers) -> either an entity miss or an occurrence error")
display(miss[["oa_id", "species", "place", "count", "evidence"]].head(20))

# %%
# 9 · Examples: the 3 papers with most records, and a seasonality preview (records with a month)
for w in OCC.oa_id.value_counts().head(3).index:
    print("\n==", w, S.set_index("oa_id").loc[w, "oa_title"][:110])
    display(OCC[OCC.oa_id == w][["species", "status", "life_stage", "count", "place", "lat", "lon", "date_from", "date_to",
                                 "protocol", "host", "evidence"]].head(12))
m = CHK[~CHK.review_paper & CHK.status.eq("present") & CHK.date_precision.isin(["month", "day"])].copy()
m["month"] = m.date_from.str[5:7]
print(f"\nrecords with a month: {len(m)} from {m.oa_id.nunique()} papers")
display(m.groupby(["scientificName", "month"]).size().unstack(fill_value=0).loc[lambda t: t.sum(axis=1).sort_values(ascending=False).index[:8]])

# %%
# 10 · Darwin Core tables (public: no quotes from the papers; private: with evidence), field studies only
FIELD = CHK[~CHK.review_paper]
DWC_PUB, DWC_PRIV = O.to_dwc(FIELD, S, public=True), O.to_dwc(FIELD, S, public=False)
DWC_PUB.to_csv(OUT_O / "occurrence_dwc_public.csv", index=False)
DWC_PRIV.to_csv(OUT_O / "occurrence_dwc_private.csv", index=False)
print(f"Darwin Core records: {len(DWC_PUB):,} | with coordinates {DWC_PUB.decimalLatitude.notna().mean():.1%} | "
      f"with eventDate {DWC_PUB.eventDate.ne('').mean():.1%} | absences {DWC_PUB.occurrenceStatus.eq('absent').sum():,}")
display(DWC_PUB.head(8))

# %%
# 11 · Your check (30 papers): fill 'correct' (yes / no / unsure) and 'fix'; note missing records in 'fix'.
#      Rerunning keeps what you typed. Precision AND recall of the records decide the full run.
REV = O.review_sheet(CHK[~CHK.review_paper], S, OUT_O / "occurrence_review.xlsx", n_papers=30)
print(f"{len(REV)} records from {REV.oa_id.nunique()} papers -> {OUT_O / 'occurrence_review.xlsx'}")
