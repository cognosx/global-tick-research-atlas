# %% [markdown]
# # 23 · Research that reached policy: tick papers cited in policy documents and guidelines (no LLM)
# 
# **Sources.**
# - **Overton** (the reference: 16M+ policy documents from governments, WHO, WOAH, FAO, ECDC, EFSA, think tanks;
#   free for non-commercial academic research on request). Put the key in a Colab secret `OVERTON_API_KEY`; the
#   notebook then asks Overton for every DOI (1 call per second, cached: ~9 h for 33,000 DOIs, resumable).
# - **OpenAlex proxy** (free, now): reports / books / other documents published by WHO or PAHO, and reports by staff
#   of WHO, FAO, WOAH, ECDC, EFSA or CDC, that cite our papers. OpenAlex indexes few policy documents, so these
#   counts are a floor.
# 
# **Outputs** (`policy_citations/`): `policy_citations.parquet` (paper x citing document), `policy_per_paper.parquet`,
# summaries by study income group, continent, topic and decade, and the lag from paper to first policy citation.

# %%
# 1 · Setup
from google.colab import drive
drive.mount('/content/drive')
!pip -q install pandas pyarrow openpyxl requests pycountry country_converter
import os, sys, json, importlib, time
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import numpy as np, pandas as pd, requests
from pathlib import Path
import gtra.screen_llm as G, gtra.rescreen as R, gtra.policy as PO
for mod in (G, R, PO): importlib.reload(mod)
from gtra.secrets import load_keys
KEYS = load_keys()
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 90)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
HARV   = Path(f"{ROOT}/data_raw/{RUN}/A_ticks/works.parquet")
SCREEN = PRE / "screening"
EQP    = PRE / "funding_equity" / "equity_per_paper.parquet"
OUT    = PRE / "policy_citations";  OUT.mkdir(parents=True, exist_ok=True)
OA_KEY = os.environ.get("OPENALEX_API_KEY", ""); OV_KEY = os.environ.get("OVERTON_API_KEY", "")
SESSION = requests.Session()
def fetch(url, params):
    p = dict(params)
    if "openalex" in url and OA_KEY: p["api_key"] = OA_KEY
    for k in range(6):
        try:
            r = SESSION.get(url, params=p, timeout=90)
        except Exception:
            time.sleep(min(60, 2 ** k)); continue
        if r.status_code == 200:
            time.sleep(0.1); return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(60, 2 ** k)); continue
        raise RuntimeError(f"{r.status_code} {r.text[:200]}")
    raise RuntimeError("keeps failing")
print("Overton key:", "set" if OV_KEY else "not set (OpenAlex proxy only)")

# %%
# 3 · Included papers
scr = pd.read_parquet(SCREEN / R.FINAL_NAME); scr["oa_id"] = scr.oa_id.map(G.short_id)
IDS = set(scr[scr.gtra_include.fillna(False).astype(bool)].oa_id)
W = pd.read_parquet(HARV, columns=["oa_id", "oa_doi", "oa_year", "oa_topic", "oa_subfield"]); W["oa_id"] = W.oa_id.map(G.short_id)
W = W[W.oa_id.isin(IDS)].drop_duplicates("oa_id")
YR = dict(zip(W.oa_id, W.oa_year))
print(f"{len(W):,} papers | with a DOI: {W.oa_doi.fillna('').ne('').sum():,}")

# %%
# 4 · OpenAlex proxy (free): WHO / PAHO reports and books, and reports by staff of WHO, FAO, WOAH, ECDC, EFSA, CDC
#     that cite our papers. ~2 calls per 50 papers (~1,300 calls), cached in a parquet file.
PX = OUT / "openalex_policy_citers.parquet"
RUN_OPENALEX = True
if RUN_OPENALEX or not PX.exists():
    OAP = PO.openalex_policy_citers(sorted(W.oa_id), fetch); OAP.to_parquet(PX, index=False)
OAP = pd.read_parquet(PX)
print(f"OpenAlex proxy: {len(OAP):,} citations from {OAP.citing_id.nunique():,} documents to {OAP.oa_id.nunique():,} papers | "
      f"by: {OAP.found_by.value_counts().to_dict()}")
display(OAP.groupby(["citing_title", "citing_year", "organisations"]).oa_id.nunique().sort_values(ascending=False).head(15).rename("papers cited").to_frame())

# %%
# 5 · Overton (if OVERTON_API_KEY is set): policy documents citing each DOI. 1 call per second, cached; stop and
#     rerun to continue. Limit with N_OVERTON to test first.
N_OVERTON = 200                                  # None = all DOIs
OVR = pd.DataFrame()
if OV_KEY:
    OC = PO.OvertonCache(OUT / "overton_cache.json", fetch, OV_KEY)
    dois = W.oa_doi.fillna("").map(PO.norm_doi)
    d2i = dict(zip(dois, W.oa_id))
    ask = [d for d in dois if d][: N_OVERTON or None]
    n = OC.cited_by(ask)
    OVR = OC.rows(d2i)
    print(f"Overton: asked {n:,} DOIs now ({len(OC.data):,} cached) | failed {OC.failed} | citations {len(OVR):,} "
          f"to {OVR.oa_id.nunique() if len(OVR) else 0:,} papers")
else:
    print("no Overton key: request free academic access at overton.io, add the Colab secret OVERTON_API_KEY, rerun")

# %%
# 6 · Per paper and summaries: share of papers cited in policy, by study income group, continent, topic and decade;
#     lag from the paper to its first policy citation; most cited organisations
ALL = pd.concat([OAP, OVR], ignore_index=True)
ALL.to_parquet(OUT / "policy_citations.parquet", index=False)
PP = W[["oa_id", "oa_year", "oa_subfield"]].merge(PO.per_paper(ALL, YR), on="oa_id", how="left")
PP["policy_cited"] = PP.policy_cited.map(lambda x: x is True or x == 1)
if EQP.exists():
    EQ = pd.read_parquet(EQP, columns=["oa_id", "study_income", "study_continent"]); PP = PP.merge(EQ, on="oa_id", how="left")
PP["decade"] = PP.oa_year // 10 * 10
PP.to_parquet(OUT / "policy_per_paper.parquet", index=False)
print(f"papers cited in policy: {PP.policy_cited.sum():,} ({PP.policy_cited.mean():.2%}) | sources: {ALL.source.value_counts().to_dict()}")
for by in ("study_income", "study_continent", "decade", "oa_subfield"):
    if by in PP:
        t = PP[PP[by].notna() & PP[by].astype(str).ne("")].groupby(by).agg(papers=("oa_id", "size"), cited_in_policy=("policy_cited", "mean"))
        t = t[t.papers >= 30].sort_values("cited_in_policy", ascending=False).round(4)
        t.to_csv(OUT / f"policy_by_{by}.csv"); print(f"\nby {by}:"); display(t.head(15))
print("lag from paper to first policy citation (years):", PP.lag_years.describe()[["count", "50%", "mean"]].round(1).to_dict())
org = ALL.organisations.fillna("").str.split("; ").explode().loc[lambda s: s.ne("")]
print("citing organisations:", org.value_counts().head(15).to_dict())
