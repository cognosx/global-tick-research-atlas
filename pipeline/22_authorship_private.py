# %% [markdown]
# # 22 · Who did what (author contributions) and women as first / last authors — PRIVATE (no LLM)
# 
# **Why.** Author countries say who is on the byline, not who did what. Contribution statements ("AB and CD collected
# the ticks; EF analysed the data and wrote the paper"; CRediT lists) show whether local researchers in the study
# country did the field and lab work while conception, analysis and writing were done abroad ("local hands, foreign
# minds"). Women as first and last authors, by study region and author region, add the gender dimension.
# 
# **How.** Rules only: the `author_contrib` sections of the full-text store, matched to the byline (initials,
# names, "all authors"), 15 roles (CRediT-like). Inferred gender from the dual-LLM consensus cache of notebook 05
# (probability >= 0.9; the rest is unknown); coverage is shown by region, since names from Africa and East Asia
# are resolved less often.
# 
# **Private.** Names, initials and per-person gender stay in `authorship_private/`; only aggregate tables are
# meant for release.

# %%
# 1 · Setup
from google.colab import drive
drive.mount('/content/drive')
!pip -q install pandas pyarrow openpyxl pycountry country_converter
import os, sys, json, importlib
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import numpy as np, pandas as pd
from pathlib import Path
import gtra.screen_llm as G, gtra.rescreen as R, gtra.equity as Q, gtra.authorship as A
for mod in (G, R, Q, A): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 80)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
AUTH   = Path(f"{ROOT}/data_raw/{RUN}/A_ticks/authorships.parquet")
SCREEN = PRE / "screening"
EQP    = PRE / "funding_equity" / "equity_per_paper.parquet"          # notebook 17
PARSED = Path(ROOT) / "fulltext_store" / "parsed"
import glob
_GC = "gender_name_cache/gender_fullname_cache.jsonl"                 # written by notebooks/02_enrichment/05_gender_enrichment
_BON = Path(ROOT).parent.parent                                        # .../COGNOS X bon
_EXACT = [f"{_BON}/RESEARCH/TICKS/ticks/preprocessing_data/{_GC}",       # where the first build left it (found 2026-12-08)
          f"{Path(ROOT).parent}/ticks/preprocessing_data/{_GC}"]
_KNOWN = next((f for f in _EXACT if os.path.isfile(f)), "")
_TRY = [f"{ROOT}/preprocessing_data/{_GC}", f"{Path(ROOT).parent}/preprocessing_data/{_GC}",
        f"{Path(ROOT).parent}/*/preprocessing_data/{_GC}", f"{Path(ROOT).parent.parent}/*/preprocessing_data/{_GC}"]
GENDER_CACHE = _KNOWN                                                  # exact paths first: no folder scan (Drive can time out)
if not GENDER_CACHE:
    GENDER_CACHE = next((f for pat in _TRY for f in sorted(glob.glob(pat))), "")   # or paste the full path here
# Laptop-synced folders can time out in Colab: if the path is not reached, download the file once by its Drive ID
GENDER_CACHE_ID = "1u9w-NX5B-OLA9Fx2pRzwFtOY8DgmuoCM"                   # gender_fullname_cache.jsonl (private file, July 2026)
LOCAL_GC = "/content/gender_fullname_cache.jsonl"
if not GENDER_CACHE and GENDER_CACHE_ID:
    if not os.path.isfile(LOCAL_GC):
        import io
        from google.colab import auth; auth.authenticate_user()
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaIoBaseDownload
        req = build("drive", "v3").files().get_media(fileId=GENDER_CACHE_ID)
        with io.FileIO(LOCAL_GC, "wb") as fh:
            dl, done = MediaIoBaseDownload(fh, req, chunksize=16 * 1024 * 1024), False
            while not done:
                _, done = dl.next_chunk()
    GENDER_CACHE = LOCAL_GC
print("gender cache:", GENDER_CACHE or "NOT FOUND", f"({os.path.getsize(GENDER_CACHE) / 1e6:.0f} MB)" if GENDER_CACHE and os.path.isfile(GENDER_CACHE) else "")
OUT    = PRE / "authorship_private";  OUT.mkdir(parents=True, exist_ok=True)

# %%
# 3 · Included papers, authors with countries, study countries / income / continent
scr = pd.read_parquet(SCREEN / R.FINAL_NAME); scr["oa_id"] = scr.oa_id.map(G.short_id)
IDS = set(scr[scr.gtra_include.fillna(False).astype(bool)].oa_id)
AU = pd.read_parquet(AUTH); AU["oa_id"] = AU.oa_id.map(G.short_id); AU = AU[AU.oa_id.isin(IDS)]
AI = Q.authors(AU)                                        # + iso3 per author
EQ = pd.read_parquet(EQP)
SC = dict(zip(EQ.oa_id, EQ.study_countries.fillna(""))); INC = dict(zip(EQ.oa_id, EQ.study_income.fillna("")))
CONT = dict(zip(EQ.oa_id, EQ.get("study_continent", pd.Series("", index=EQ.index)).fillna("")))
print(f"{len(IDS):,} included papers | authorships {len(AU):,} | papers with study countries {sum(bool(SC.get(w)) for w in IDS):,}")

# %%
# 4 · Author contribution statements -> roles per author -> local / foreign per role -> "local hands, foreign minds"
secs = pd.read_parquet(PARSED / "sections.parquet", columns=["work_id", "canonical", "text"],
                       filters=[("canonical", "==", "author_contrib")])
STM = secs[secs.work_id.isin(IDS)].groupby("work_id").text.agg(lambda s: "\n".join(map(G.S, s))).to_dict()
CON = A.contributions(STM, AU)
CON.to_parquet(OUT / "contributions_private.parquet", index=False)
n_auth = AU.groupby("oa_id").size()
cover = CON.groupby("oa_id").author_order.nunique().div(n_auth).dropna()
print(f"papers with a contribution statement: {len(STM):,} | parsed into roles: {CON.oa_id.nunique():,} | "
      f"authors matched per paper (median share): {cover.median():.0%}")
print("matched by:", CON.matched_by.value_counts().to_dict())
ROL = A.roles_per_paper(CON, AI, SC); HM = A.hands_and_minds(ROL)
HM["study_income"] = HM.oa_id.map(INC).fillna(""); HM["continent"] = HM.oa_id.map(CONT).fillna("")
HM.to_parquet(OUT / "hands_and_minds.parquet", index=False)
INCS = ["low", "lower_middle", "upper_middle", "high"]
print("\nrole done by a local author (author from a study country), share of papers where the role is stated:")
display(ROL.assign(study_income=ROL.oa_id.map(INC).fillna("")).query("study_income in @INCS")
        .pivot_table(index="role", columns="study_income", values="by_local", aggfunc="mean").reindex(columns=INCS).round(2))
print("'local hands, foreign minds' (local authors only in field / lab roles, conception-analysis-writing all foreign):")
display(HM[HM.study_income.isin(INCS)].groupby("study_income")[["local_hands", "local_minds", "foreign_minds",
        "local_hands_foreign_minds"]].mean().round(3).reindex(INCS))
HM.groupby("study_income")[["local_hands", "local_minds", "foreign_minds", "local_hands_foreign_minds"]].mean() \
  .round(3).to_csv(OUT / "hands_and_minds_by_income_AGGREGATE.csv")

# %%
# 5 · Women as first / last authors (inferred gender; consensus answers only) by study region and decade
GC = A.load_gender(GENDER_CACHE)
if not GC:
    print("no gender cache found: this section is skipped (set GENDER_CACHE in cell 2)")
else:
    GP = A.gender_positions(AU, GC)
    GP["study_income"] = GP.oa_id.map(INC).fillna(""); GP["continent"] = GP.oa_id.map(CONT).fillna("")
    YR = pd.read_parquet(PRE / "dedupe/works_canonical.parquet", columns=["oa_id", "oa_year"]).assign(oa_id=lambda d: d.oa_id.map(G.short_id))
    GP = GP.merge(YR, on="oa_id", how="left"); GP["decade"] = GP.oa_year // 10 * 10
    GP.to_parquet(OUT / "gender_positions_private.parquet", index=False)
    print(f"gender cache: {len(GC):,} names | authors with a gender: {GP.n_known.sum() / GP.n_authors.sum():.0%}")
    def tab(by):
        d = GP[GP[by].ne("") & ~GP[by].astype(str).str.contains(r"\|")]
        r = d.groupby(by).agg(papers=("oa_id", "size"),
                              first_known=("first_gender", lambda s: round(s.ne("unknown").mean(), 3)),
                              women_first=("first_gender", lambda s: round(s.eq("F").sum() / max(1, s.ne("unknown").sum()), 3)),
                              last_known=("last_gender", lambda s: round(s.ne("unknown").mean(), 3)),
                              women_last=("last_gender", lambda s: round(s.eq("F").sum() / max(1, s.ne("unknown").sum()), 3)),
                              women_authors=("n_women", "sum"), known_authors=("n_known", "sum"))
        r["women_share_of_known"] = (r.women_authors / r.known_authors).round(3)
        return r.drop(columns=["women_authors", "known_authors"])
    for by in ("study_income", "continent", "decade"):
        t = tab(by); t.to_csv(OUT / f"women_first_last_by_{by}_AGGREGATE.csv"); print(f"\nby {by}:"); display(t)
    print("\n(read women_first / women_last only with first_known / last_known: low coverage = weak estimate)")
