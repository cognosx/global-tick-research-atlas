# %% [markdown]
# # 31 · Language recall probe: tick papers the search could not see (OpenAlex + the screening prompt)
# 
# The harvest (notebook 01) searched Latin tick names (genera, families) and the word "tick" in six Western European
# languages. A paper in any language that names a tick genus in Latin was found; a paper that writes only "клещи",
# "蜱" or "kene" was not. This notebook searches the word for "tick" in **24 more languages** (`gtra/language_probe.py`),
# keeps the records that contain **no Block A term** and are **not already harvested**, and screens them with the
# **same prompt and models** as the corpus (gtra-screen-v1, gpt-6-luna + DeepSeek). Records without an OpenAlex
# abstract are screened on the title, as in notebook 03.
# 
# Result: how many tick papers per language the search missed. A few → a number for the methods section; many → add
# them to the corpus (cell 6) before v1.0. Cost: the candidates only (a few thousand short records at most).
# Some words also mean "mite" (Russian клещ, Korean 진드기, Persian کنه): the screening sorts them out.

# %%
# 1 · Setup
from google.colab import drive, userdata
drive.mount('/content/drive')
!pip -q install openai pandas pyarrow openpyxl xlsxwriter requests rapidfuzz
import os, sys, importlib, subprocess
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
from gtra.secrets import load_keys
KEYS = load_keys()
import pandas as pd
from pathlib import Path
import gtra.screen_llm as G, gtra.openalex_harvester as OH, gtra.language_probe as LP
for mod in (G, OH, LP): importlib.reload(mod)
print("code version:", subprocess.run(["git", "-C", "/content/gtra", "log", "-1", "--format=%h %cs"], capture_output=True, text=True).stdout.strip())
pd.set_option('display.max_columns', None); pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 90)

# %%
# 2 · Configuration (same screening set-up as notebook 03)
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
HARV   = Path(f"{ROOT}/data_raw/{RUN}/A_ticks/works.parquet")
SCREEN = PRE / "screening"
OUT    = PRE / "language_probe";  OUT.mkdir(parents=True, exist_ok=True)
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
G.PROVIDERS["deepseek"]["model"]   = "deepseek-v4-flash"
G.PRIMARY, G.TIEBREAK = ["gpt_6_luna", "deepseek"], "gpt_6_luna"
G.DRIVE_CACHE = str(SCREEN / "gtra_screen_cache.jsonl"); G.LOCAL_CACHE = "/content/gtra_screen_cache.jsonl"
G.BACKUP_SECONDS = 30
RUN_SCREEN = False                      # True after reading cell 4 (number of candidates = cost)

# %%
# 3 · Search the 24 languages (OpenAlex, 2000-2025, research types; a few minutes; saved)
h = OH.OpenAlexHarvester(api_key=os.environ.get("OPENALEX_API_KEY"))
pf = OUT / "probe_records.parquet"
if pf.exists():
    P = pd.read_parquet(pf)
else:
    P = LP.new_records(LP.harvest(h)); P.to_parquet(pf, index=False)
harv = set(pd.read_parquet(HARV, columns=["oa_id"]).oa_id.map(G.short_id))
P["already_harvested"] = P.oa_id.isin(harv)
S3 = LP.summary(P, harv); S3.to_csv(OUT / "probe_by_language.csv", index=False); display(S3)
print(f"records found: {len(P):,} | with a Block A term: {int(P.block_a_hit.sum()):,} | already harvested: "
      f"{int(P.already_harvested.sum()):,}")

# %%
# 4 · Candidates: no Block A term and not harvested (these are what the search could not see)
C = P[~P.block_a_hit & ~P.already_harvested].copy()
print(f"candidates to screen: {len(C):,} | with an abstract: {int(C.oa_abstract.fillna('').str.len().ge(50).sum()):,}")
print("by language:", C.probe_language.str.split("|").explode().value_counts().to_dict())
print("by OpenAlex language:", C.oa_language.fillna("?").value_counts().head(15).to_dict())
display(C.sample(min(25, len(C)), random_state=1)[["oa_id", "oa_year", "oa_language", "probe_term", "oa_title"]])

# %%
# 5 · Screen the candidates (same prompt, version gtra-screen-v1; cached: reruns are free)
if RUN_SCREEN and len(C):
    df = G.prepare(C)
    cache = G.restore_cache()
    try:
        res = G.screen(df, cache=cache)
    finally:
        G.backup_cache(); G.cache_status(len(df))
    R5 = C.merge(res, on="oa_id", how="left")
    R5.to_parquet(OUT / "probe_screened.parquet", index=False)
    inc = R5[R5.gtra_include.fillna(False).astype(bool)]
    by = R5.assign(lang=R5.probe_language.str.split("|")).explode("lang").groupby("lang").agg(
        candidates=("oa_id", "nunique"), tick_research=("gtra_include", lambda s: int(s.fillna(False).astype(bool).sum())),
        uncertain=("gtra_layer", lambda s: int(s.eq("uncertain").sum())))
    by.to_csv(OUT / "probe_result_by_language.csv"); display(by.sort_values("tick_research", ascending=False))
    print(f"tick research the search missed: {len(inc):,} papers "
          f"(the corpus has 33,259: +{100 * len(inc) / 33259:.1f} %) | uncertain: {int(R5.gtra_layer.eq('uncertain').sum()):,}")
    display(inc[["oa_id", "oa_year", "oa_language", "probe_term", "gtra_class", "oa_title"]].head(40))
else:
    print("set RUN_SCREEN = True in cell 2 to screen", len(C), "candidates")

# %%
# 6 · Decision (yours): keep as a reported recall figure, or add the missed papers to the corpus before v1.0.
#     Adding = their IDs go to notebook 01 as an extra harvest block, then dedupe -> abstracts -> notebooks 07, 13.
if (OUT / "probe_screened.parquet").exists():
    R5 = pd.read_parquet(OUT / "probe_screened.parquet")
    ids = R5[R5.gtra_include.fillna(False).astype(bool)].oa_id
    ids.to_frame().to_csv(OUT / "missed_tick_papers_ids.csv", index=False)
    print(f"{len(ids):,} IDs saved to missed_tick_papers_ids.csv (for an extra harvest block if you decide to add them)")
    # review sheet: the papers screened as tick research + the uncertain ones (ok = y: tick research, n: not)
    rv_f = OUT / "probe_review.xlsx"
    rv = R5[R5.gtra_include.fillna(False).astype(bool) | R5.gtra_layer.eq("uncertain")].copy()
    rv["link"] = "https://openalex.org/" + rv.oa_id
    rv["abstract_start"] = rv.oa_abstract.fillna("").str[:600]
    rv = rv[["oa_id", "link", "oa_year", "oa_language", "probe_term", "gtra_layer", "gtra_class", "oa_title", "abstract_start"]]
    rv.insert(0, "ok", ""); rv["note"] = ""
    if rv_f.exists():
        old = pd.read_excel(rv_f, dtype=str).fillna("").set_index("oa_id")[["ok", "note"]].to_dict("index")
        for i, r in rv.iterrows():
            k = old.get(r.oa_id)
            if k: rv.loc[i, ["ok", "note"]] = [k["ok"], k["note"]]
    rv.sort_values(["gtra_layer", "oa_language"]).to_excel(rv_f, index=False)
    print(f"review sheet: {rv_f.name} | {len(rv)} papers | answered {int(rv.ok.ne('').sum())} | "
          f"confirmed tick research: {int(rv.ok.str.lower().eq('y').sum())}")
