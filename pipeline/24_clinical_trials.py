# %% [markdown]
# # 24 · Clinical trials on ticks and tick-borne diseases (ClinicalTrials.gov + registry numbers in the papers; no LLM)
# 
# **What.** (1) Registry numbers written in the papers (abstracts and full texts): NCT, ISRCTN, EudraCT / EU CT, and
# the African, Chinese, Indian, Iranian, Australian, German, Japanese, Korean, Thai, Dutch, Sri Lankan, Brazilian and
# Cuban registries. (2) Every trial in ClinicalTrials.gov (free API) for 26 tick-borne conditions and tick bites:
# status, phase, sponsor class (industry / NIH / other), countries of the sites, enrolment, interventions, results
# posted, references. (3) Links trial <-> corpus paper: the paper writes the NCT number, or the trial record cites
# the paper's PMID.
# 
# **Questions.** Which diseases get trials, who sponsors them, where they run (vs where the research and the burden
# are), how many report results or a paper, and which corpus papers report registered trials. Q fever and tularemia
# are mostly not tick-borne: kept apart. Veterinary trials are not in these registries (notebook 13 control facts).
# WHO ICTRP (all registries) has no open API; its CSV export can be added by hand later.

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
import gtra.screen_llm as G, gtra.rescreen as R, gtra.trials as TR, gtra.dataset as D
for mod in (G, R, TR, D): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 90)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
HARV   = Path(f"{ROOT}/data_raw/{RUN}/A_ticks/works.parquet")
SCREEN = PRE / "screening"
PARSED = Path(ROOT) / "fulltext_store" / "parsed"
OUT    = PRE / "clinical_trials";  OUT.mkdir(parents=True, exist_ok=True)
SESSION = requests.Session()
def fetch(url, params):
    for k in range(6):
        try:
            r = SESSION.get(url, params=params, timeout=90)
        except Exception:
            time.sleep(min(60, 2 ** k)); continue
        if r.status_code == 200:
            time.sleep(0.2); return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(60, 2 ** k)); continue
        raise RuntimeError(f"{r.status_code} {r.text[:200]}")
    raise RuntimeError("keeps failing")

# %%
# 3 · ClinicalTrials.gov: every trial for the 26 conditions (a few minutes; saved, REFRESH = True to ask again)
REFRESH = False
RAWJ = OUT / "ctgov_raw.json"
if REFRESH or not RAWJ.exists():
    FOUND = TR.search(fetch); RAWJ.write_text(json.dumps(FOUND))
FOUND = json.loads(RAWJ.read_text())
T = pd.DataFrame([TR.flatten(e) for e in FOUND.values()])
T["disease"] = T.apply(TR.disease_of, axis=1)
T["tick_borne"] = ~T.disease.isin(TR.PARTLY_TICK_BORNE)
income = D.wb_income_groups(PRE / "reference" / "wb_income_groups.csv")
T["site_income"] = T.site_countries.map(lambda s: "|".join(sorted({income.get(c, "") for c in s.split("|") if c} - {""})))
T["lmic_site"] = T.site_income.str.contains("low|lower_middle|upper_middle")
T.to_parquet(OUT / "trials.parquet", index=False)
TT = T[T.tick_borne]
print(f"trials: {len(T):,} ({len(TT):,} tick-borne; {len(T) - len(TT)} Q fever / tularemia apart) | interventional "
      f"{TT.study_type.eq('interventional').mean():.0%} | results posted {TT.has_results.mean():.0%}")
display(TT.groupby("disease").agg(trials=("nct_id", "size"), industry=("sponsor_class", lambda s: round(s.eq("industry").mean(), 2)),
        lmic_site=("lmic_site", "mean"), results_posted=("has_results", "mean"), first=("start_year", "min"),
        last=("start_year", "max")).round(2).sort_values("trials", ascending=False))
print("site countries:", TT.site_countries.str.split("|").explode().loc[lambda s: s.ne("")].value_counts().head(20).to_dict())
display(TT.assign(decade=TT.start_year // 10 * 10).groupby(["decade", "sponsor_class"]).size().unstack(fill_value=0))

# %%
# 4 · Registry numbers in the papers (abstracts of every included paper + full texts), and links to the trials
scr = pd.read_parquet(SCREEN / R.FINAL_NAME); scr["oa_id"] = scr.oa_id.map(G.short_id)
IDS = set(scr[scr.gtra_include.fillna(False).astype(bool)].oa_id)
W = pd.read_parquet(HARV, columns=["oa_id", "oa_pmid", "oa_title", "oa_abstract", "oa_year"]); W["oa_id"] = W.oa_id.map(G.short_id)
W = W[W.oa_id.isin(IDS)].drop_duplicates("oa_id")
TXT = dict(zip(W.oa_id, W.oa_title.fillna("") + "\n" + W.oa_abstract.fillna("")))
import pyarrow.dataset as ds
rx = r"NCT\s?\d{8}|ISRCTN|PACTR|ChiCTR|CTRI/|IRCT|ACTRN|DRKS|UMIN|jRCT|KCT\d|TCTR|EudraCT|SLCTR|RBR-|RPCEC"
for b in ds.dataset(str(PARSED / "sections.parquet")).to_batches(columns=["work_id", "text"]):
    s = b.to_pandas(); s = s[s.work_id.isin(IDS) & s.text.str.contains(rx, regex=True, na=False)]
    for w, t in zip(s.work_id, s.text):
        TXT[w] = TXT.get(w, "") + "\n" + t
PI = TR.ids_in_papers(TXT); PI.to_parquet(OUT / "trial_ids_in_papers.parquet", index=False)
pm = dict(zip(W.oa_pmid.fillna("").astype(str).str.extract(r"(\d+)")[0].fillna(""), W.oa_id)); pm.pop("", None)
LK = TR.link(T, PI, pm); LK.to_parquet(OUT / "trial_paper_links.parquet", index=False)
print(f"papers writing a registry number: {PI.oa_id.nunique():,} | by registry: {PI.registry.value_counts().to_dict()}")
print(f"links trial <-> corpus paper: {len(LK):,} | by: {LK.how.value_counts().to_dict()} | NCT numbers in papers not in our "
      f"condition search: {int((~LK.in_search & LK.how.eq('paper_writes_id')).sum())}")
TT = T[T.tick_borne].copy()
TT["paper_in_corpus"] = TT.nct_id.isin(set(LK.nct_id))
done = TT[TT.status.eq("completed") & TT.study_type.eq("interventional")]
print(f"completed interventional trials: {len(done):,} | results posted {done.has_results.mean():.0%} | result PMID listed "
      f"{done.result_pmids.ne('').mean():.0%} | a paper of our corpus linked {done.paper_in_corpus.mean():.0%}")
display(done.groupby("disease")[["has_results", "paper_in_corpus"]].mean().round(2))

# %%
# 5 · Details. Trials whose NCT number a paper writes but the condition search missed are fetched by ID. Then:
#     trial_paper_details (one row per paper x trial, with the trial's details and the paper's title / year) and
#     trials_per_paper (one row per paper; other registries' numbers kept as numbers: they have no open API)
MISSING = sorted(set(PI[PI.registry.eq("NCT")].trial_id) - set(T.nct_id))
XJ = OUT / "ctgov_cited_raw.json"
EXTRA = json.loads(XJ.read_text()) if XJ.exists() else {}
todo = [i for i in MISSING if i not in EXTRA]
if todo:
    EXTRA.update(TR.by_ids(fetch, todo)); XJ.write_text(json.dumps(EXTRA))
X = pd.DataFrame([TR.flatten(e) for e in EXTRA.values()])
if len(X):
    X["disease"] = X.apply(TR.disease_of, axis=1)
    X["tick_borne"] = ~X.disease.isin(TR.PARTLY_TICK_BORNE) & X.disease.ne("other")
    X["site_income"] = X.site_countries.map(lambda s: "|".join(sorted({income.get(c, "") for c in s.split("|") if c} - {""})))
    X["lmic_site"] = X.site_income.str.contains("low|lower_middle|upper_middle")
TA = pd.concat([T.assign(found_by="condition_search"), X.assign(found_by="cited_in_paper")], ignore_index=True).drop_duplicates("nct_id")
TA.to_parquet(OUT / "trials_all.parquet", index=False)
print(f"NCT numbers in papers missed by the condition search: {len(MISSING)} | found by ID: {len(X)} "
      f"(tick-borne by their conditions: {int(X.tick_borne.sum()) if len(X) else 0}) | not in the registry (typo / withdrawn): "
      f"{len(set(MISSING) - set(EXTRA))}")
PAP = W[["oa_id", "oa_title", "oa_year", "oa_pmid"]].rename(columns={"oa_title": "paper_title"})
DET = TR.paper_details(LK, TA, PAP)
DET.to_parquet(OUT / "trial_paper_details.parquet", index=False); DET.to_excel(OUT / "trial_paper_details.xlsx", index=False)
SUMP = TR.per_paper_summary(DET, PI); SUMP.to_parquet(OUT / "trials_per_paper.parquet", index=False)
print(f"paper x trial rows: {len(DET):,} | papers: {SUMP.oa_id.nunique():,}")
display(DET[["paper_title", "oa_year", "nct_id", "how", "trial_title", "status", "phases", "sponsor", "sponsor_class",
             "site_countries", "has_results", "disease"]].head(15))
