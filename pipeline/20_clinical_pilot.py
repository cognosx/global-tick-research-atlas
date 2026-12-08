# %% [markdown]
# # 20 · Clinical case reports (people and animals), pilot + co-infections check (facts v7)
# 
# **Why.** Case reports are where tick-borne diseases meet medicine and veterinary practice: who fell ill, where the
# infection was acquired (imported cases!), whether a tick bite was noticed, which pathogen, how it was diagnosed and
# treated, and the outcome. Across the corpus this gives a case atlas: imported vs local cases, fatal cases,
# diagnostic and treatment practice by region and period.
# 
# **Design.** Selection without cost: a `case_report` section, or "case report", "a case of", "case series",
# "a 54-year-old" in the title or abstract. The LLM reads the case report, methods, results and discussion (trimmed
# to 14,000 characters), five papers per call, prompt `gtra-clinical-ft-pilot-v4`, one record per patient (or per
# group in a series). Cases cited from the literature are not counted. Pilot: 60 case reports drawn at random.
# Regression: CL01-CL05 (imported case, dog series with deaths, survey with a literature case = no case, alpha-gal allergy, tick attached to the eye, non-tick disease = no case).
# 
# **Co-infections** are a new block of the facts prompt (facts v7: pathogens found together in the same tick, host or
# person, with counts). Rerun notebook 12 for the 200 pilot papers; cell 8 here shows them.
# 
# **Privacy.** Case reports describe real patients. `clinical_public.csv` keeps species, 10-year age band, sex,
# country, tick, pathogen, diagnosis, treatment and outcome; place, symptoms and quoted evidence stay private.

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
import gtra.llm_label as LL, gtra.screen_llm as G, gtra.rescreen as R, gtra.fulltext_facts as X, gtra.fulltext_claims as C
import gtra.fulltext_clinical as CL, gtra.regression as RG
for mod in (G, LL, R, X, C, CL, RG): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 100)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
CANON  = PRE / "dedupe/works_canonical.parquet"
SCREEN = PRE / "screening"
OUT_E  = PRE / "entities_pilot"
LLM_CACHE = OUT_E / "llm_cache"
OUT_X  = OUT_E / "fulltext_facts"                         # notebook 12 (facts v7 for co-infections)
OUT_K  = OUT_E / "clinical_pilot";  OUT_K.mkdir(parents=True, exist_ok=True)
PARSED = Path(ROOT) / "fulltext_store" / "parsed"
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
CLIN_VERSION = CL.CLIN_VERSION
N_PILOT = 60
PRICE_IN, PRICE_OUT = None, None                          # <-- $ per 1M input / output tokens, to see the cost

# %%
# 3 · Case reports in the full-text store (no cost), then a random pilot of N_PILOT
scr = pd.read_parquet(SCREEN / R.FINAL_NAME); scr["oa_id"] = scr.oa_id.map(G.short_id)
IDS = set(scr[scr.gtra_include.fillna(False).astype(bool)].oa_id)
W = pd.read_parquet(CANON, columns=["oa_id", "oa_title", "oa_abstract", "oa_year"]); W["oa_id"] = W.oa_id.map(G.short_id)
W = W[W.oa_id.isin(IDS)]
canon = pd.read_parquet(PARSED / "sections.parquet", columns=["work_id", "canonical"])
have = canon.groupby("work_id").canonical.agg(set)
W = W[W.oa_id.isin(have.index)]
W["case_report"] = [CL.is_case_report(t, a, have.get(w, set())) for w, t, a in zip(W.oa_id, W.oa_title, W.oa_abstract)]
CASES = W[W.case_report]
print(f"full texts: {len(W):,} | case reports / series: {len(CASES):,} ({len(CASES) / len(W):.1%}) | "
      f"with a case_report section: {sum('case_report' in have[w] for w in CASES.oa_id):,}")
display(CASES.groupby(CASES.oa_year // 10 * 10).size().rename("papers").to_frame().T)
S = CASES.sample(min(N_PILOT, len(CASES)), random_state=20).rename(columns={"oa_abstract": "abstract"})
secs = pd.read_parquet(PARSED / "sections.parquet", columns=["work_id", "order", "canonical", "text"],
                       filters=[("work_id", "in", S.oa_id.tolist()), ("canonical", "in", list(CL.TEXT_SECTIONS))])
S = S.merge(CL.clinical_text(secs).rename("full_text"), left_on="oa_id", right_index=True, how="left")
S["full_text"] = S.full_text.fillna(""); S["abstract"] = S.abstract.fillna("")
S.to_parquet(OUT_K / "clinical_sample.parquet", index=False)
print(f"pilot: {len(S)} papers | characters sent: {S.full_text.str.len().sum() + S.abstract.str.len().sum():,}")

# %%
# 4 · Regression checks: clinical (CL01-CL03) and facts v7 (F15 co-infection + the 14 earlier facts cases)
RUN_REGRESSION = False                         # True once per prompt version
REG = RG.run("clinical", cache_dir=LLM_CACHE, call=RUN_REGRESSION)
REG_F = RG.run("facts", cache_dir=LLM_CACHE, call=RUN_REGRESSION)
REG.to_csv(OUT_K / f"regression_{CLIN_VERSION}.csv", index=False)
REG_OK = len(REG) > 0 and bool(REG.passed.all())
display(pd.concat([REG[~REG.passed], REG_F[~REG_F.passed]])[["case", "why", "check", "got"]])

# %%
# 5 · Estimate before paying (5 papers per call)
done = LL.cached_answers(S, CLIN_VERSION, LLM_CACHE)["gpt_6_luna"]
todo = S[~S.oa_id.isin(done)]
tin = (len(CL.CLIN_PROMPT) * len(todo) / 5 + todo.full_text.str.len().sum() + todo.abstract.str.len().sum()) / 4
tout = len(todo) * 700 / 4
print(f"already answered: {len(done)} | to ask: {len(todo)} | ≈ {tin / 1e6:,.3f} M input + {tout / 1e6:,.3f} M output tokens")
if PRICE_IN and PRICE_OUT:
    print(f"≈ ${tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT:,.2f}")

# %%
# 6 · LLM run (set RUN_LLM = True after reading 4 and 5). Cached: safe to stop and rerun.
RUN_LLM = False
RUN_DESPITE_FAILED_REGRESSION = False
LL.WORKERS = 8
if RUN_LLM:
    assert REG_OK or RUN_DESPITE_FAILED_REGRESSION, "the prompt fails regression checks (cell 4)"
    LL.extract(S, CL.CLIN_PROMPT, CL.message_clinical, CL.validate_clinical, CLIN_VERSION, cache_dir=LLM_CACHE,
               providers=("gpt_6_luna",), batch=5)
ANS = {w: CL.validate_clinical(o) for w, o in LL.cached_answers(S, CLIN_VERSION, LLM_CACHE)["gpt_6_luna"].items()}
print(f"answers: {len(ANS)} of {len(S)} | papers with at least one case: {sum(bool(o['cases']) for o in ANS.values())}")

# %%
# 7 · Cases table + checks
assert ANS, "No answers yet: run cell 6 with RUN_LLM = True."
TEXTS = dict(zip(S.oa_id, S.oa_title.fillna("") + "\n" + S.abstract + "\n" + S.full_text))
T = CL.checks(CL.table(ANS, S), TEXTS)
T.to_parquet(OUT_K / "clinical_private.parquet", index=False)
CL.public(T).to_csv(OUT_K / "clinical_public.csv", index=False)
print(f"case records: {len(T)} ({T.n_patients.sum()} patients) from {T.oa_id.nunique()} papers | evidence in the text "
      f"{T.evidence_in_text.mean():.0%} | pathogen named in the paper (infections) {T.pathogen_in_text.dropna().astype(bool).mean():.0%}")
print("condition:", T.condition.value_counts().to_dict(), "| design:", T.design.value_counts().to_dict())
print("patients:", T.groupby("patient").n_patients.sum().to_dict())
print("outcome:", T.outcome.value_counts().to_dict(), "| tick bite:", T.tick_bite.value_counts().to_dict())
print("imported (home country differs):", int((T.home_country.ne("") & T.home_country.ne(T.country)).sum()),
      "| deaths:", int(pd.to_numeric(T.n_died, errors="coerce").fillna(0).sum()), "| country known:", f"{T.country.ne('').mean():.0%}")
print("patients by design:", T.groupby("design").n_patients.sum().to_dict(),
      "(clinical surveys = sick animals sampled for a prevalence study: left out of the case summary)")
display(CL.summary(T).head(15))
cols = ["oa_id", "condition", "design", "patient", "n_patients", "age_years", "sex", "country", "home_country", "tick_bite", "tick", "pathogen",
        "diagnosis", "treatment", "outcome", "n_died", "year", "evidence"]
display(T[cols].head(20))

# %%
# 8 · Co-infections in the 200 facts papers (facts v7 of notebook 12)
CO = OUT_X / "facts_coinfections.parquet"
if not CO.exists():
    print("no v7 facts yet: rerun notebook 12 (it asks the facts with the co-infection block)")
else:
    K = pd.read_parquet(CO)
    print(f"co-infection records: {len(K)} from {K.oa_id.nunique()} papers | with counts: {K.n_coinfected.notna().mean():.0%}")
    if "of_positive" not in K:
        print("(rebuild the tables of notebook 12, cell 7, to get of_positive: no LLM cost)")
    display(K[[c for c in ["oa_id", "pathogens", "organism", "unit", "n_coinfected", "n_tested", "of_positive", "country",
                           "evidence"] if c in K]].head(25))

# %%
# 9 · Your check: every case of 20 papers -> clinical_review.xlsx (correct: yes / no / unsure; fix)
pick = sorted(T.oa_id.unique())[:20]
REV = T[T.oa_id.isin(pick)].assign(correct="", fix="")
path = OUT_K / "clinical_review.xlsx"
if path.exists():
    old = pd.read_excel(path).fillna(""); key = lambda d: d.oa_id + "|" + d.n.astype(str)
    m = dict(zip(key(old), old.to_dict("records")))
    for c in ("correct", "fix"): REV[c] = [m.get(k, {}).get(c, "") for k in key(REV)]
REV.to_excel(path, index=False)
print(f"{len(REV)} cases from {REV.oa_id.nunique()} papers -> {path}")
