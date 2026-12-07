# %% [markdown]
# # 19 · Research gaps, recommendations and limitations + reporting-quality checklist, pilot (200 papers)
# 
# **Why.** Two things the atlas cannot get from abstracts. (1) *What the field says it needs*: the gaps,
# recommendations and limitations authors state in their Discussion and Conclusion, by topic, organism, place and
# who should act (researchers, public health, veterinary services, farmers). (2) *How well studies are reported*:
# location and date precision, sample size and its rationale, how ticks were identified, lab controls, uncertainty
# around prevalence, statistics, sequences shared, ethics statement, specimens deposited.
# 
# **Design (cheap).** Gaps: a rule-based finder keeps the candidate sentences ("further studies are needed", "little
# is known", "we recommend", "a limitation"), the LLM reads only those, five papers per call, prompt
# `gtra-gaps-ft-pilot-v3`. Checklist: the facts prompt of notebook 12 now has a `reporting` block (facts v6); the
# checklist joins it with the rules (coordinates), notebook 18 (sequences deposited) and notebook 17 (ethics
# statements). **Run notebook 12 first** (it asks the v6 facts for the 200 papers, cached as before).
# Regression sets first: 5 gap cases (G01-G05), 2 new facts cases (F13-F14).
# 
# **Outputs** (`entities_pilot/gaps_quality_pilot/`): `gaps_private.parquet` (with the sentence), `gaps_public.csv`
# (the LLM's own short summary, no text from the papers), `reporting_checklist.parquet`, and `gaps_review.xlsx`
# (30 papers) for your check.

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
import gtra.llm_label as LL, gtra.screen_llm as G, gtra.fulltext_facts as X, gtra.fulltext_claims as C
import gtra.fulltext_gaps as GP, gtra.regression as RG
for mod in (G, LL, X, C, GP, RG): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 120)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
CANON  = PRE / "dedupe/works_canonical.parquet"
OUT_E  = PRE / "entities_pilot"
LLM_CACHE = OUT_E / "llm_cache"
OUT_FT = OUT_E / "fulltext_pilot"                         # notebook 11: the 200-paper sample
OUT_X  = OUT_E / "fulltext_facts"                         # notebook 12: facts (v6 for the checklist)
OUT_G  = OUT_E / "gaps_quality_pilot";  OUT_G.mkdir(parents=True, exist_ok=True)
SEQ    = PRE / "sequences_resistance" / "sequences_per_paper.parquet"   # notebook 18
EQF    = PRE / "funding_equity"                                          # notebook 17 (statement flags)
PARSED = Path(ROOT) / "fulltext_store" / "parsed"
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
GAPS_VERSION = GP.GAPS_VERSION
PRICE_IN, PRICE_OUT = None, None                          # <-- $ per 1M input / output tokens, to see the cost

# %%
# 3 · The 200-paper sample: candidate sentences from the abstract, Discussion, Conclusion, Limitations, Introduction
S = pd.read_parquet(OUT_FT / "pilot_sample.parquet")
ids = S.oa_id.tolist()
secs = pd.read_parquet(PARSED / "sections.parquet", columns=["work_id", "order", "canonical", "heading", "text"],
                       filters=[("work_id", "in", ids), ("canonical", "in", list(GP.GAP_SECTIONS))])
S = S.drop(columns=["full_text", "methods", "results", "back"], errors="ignore").merge(
    GP.gap_text(secs).rename("full_text"), left_on="oa_id", right_index=True, how="left")
S["full_text"] = S.full_text.fillna("")
S["abstract"] = S.abstract.fillna(S.get("oa_abstract", "")).fillna("")
YEARS_ALL = pd.read_parquet(CANON, columns=["oa_id", "oa_year"]).assign(oa_id=lambda d: d.oa_id.map(G.short_id))
S = S.drop(columns=["oa_year"], errors="ignore").merge(YEARS_ALL, on="oa_id", how="left")
S["snippets"] = [GP.snippets(t, a, x) for t, a, x in zip(S.oa_title.fillna(""), S.abstract, S.full_text)]
ASK = S[S.snippets.ne("")].reset_index(drop=True)
print(f"{len(S)} papers | with discussion / conclusion text: {S.full_text.ne('').sum()} | with candidate sentences: {len(ASK)} | "
      f"sentences: {ASK.snippets.str.count(chr(10)).add(1).sum():,} | characters sent: {ASK.snippets.str.len().sum():,}")
display(ASK[["oa_id", "oa_title", "snippets"]].head(5))

# %%
# 4 · Regression checks: gaps (5 cases: gap vs recommendation, open vs addressed here, audience, own vs cited limitation, boilerplate,
#     detection limit, farmers) and the two new facts cases (reporting block). Small calls, cached.
RUN_REGRESSION = False                         # True once per prompt version
REG = RG.run("gaps", cache_dir=LLM_CACHE, call=RUN_REGRESSION)
REG_F = RG.run("facts", cache_dir=LLM_CACHE, call=RUN_REGRESSION)
REG.to_csv(OUT_G / f"regression_{GAPS_VERSION}.csv", index=False)
REG_OK = len(REG) > 0 and bool(REG.passed.all())
display(pd.concat([REG[~REG.passed], REG_F[~REG_F.passed]])[["case", "why", "check", "got"]])

# %%
# 5 · Estimate before paying (5 papers per call)
done = LL.cached_answers(ASK, GAPS_VERSION, LLM_CACHE)["gpt_6_luna"]
todo = ASK[~ASK.oa_id.isin(done)]
tin = (len(GP.GAPS_PROMPT) * len(todo) / 5 + todo.snippets.str.len().sum() + todo.oa_title.str.len().sum()) / 4
tout = len(todo) * 500 / 4
print(f"already answered: {len(done)} | to ask: {len(todo)} | ≈ {tin / 1e6:,.3f} M input + {tout / 1e6:,.3f} M output tokens")
if PRICE_IN and PRICE_OUT:
    print(f"≈ ${tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT:,.2f}")

# %%
# 6 · LLM run (set RUN_LLM = True after reading 4 and 5). Safe to stop and rerun: answers are cached.
RUN_LLM = False
RUN_DESPITE_FAILED_REGRESSION = False
LL.WORKERS = 8
if RUN_LLM:
    assert REG_OK or RUN_DESPITE_FAILED_REGRESSION, "the prompt fails regression checks (cell 4)"
    LL.extract(ASK, GP.GAPS_PROMPT, GP.message_gaps, GP.validate_gaps, GAPS_VERSION, cache_dir=LLM_CACHE,
               providers=("gpt_6_luna",), batch=5)
ANS = {w: GP.validate_gaps(o) for w, o in LL.cached_answers(ASK, GAPS_VERSION, LLM_CACHE)["gpt_6_luna"].items()}
print(f"answers: {len(ANS)} of {len(ASK)} papers asked | papers with at least one item: {sum(bool(o['items']) for o in ANS.values())}")

# %%
# 7 · Gaps table + checks (evidence in the text; summary not copied from the paper)
assert ANS, "No answers yet: run cell 6 with RUN_LLM = True."
TEXTS = dict(zip(S.oa_id, S.oa_title.fillna("") + "\n" + S.abstract + "\n" + S.full_text))
T = GP.checks(GP.table(ANS, S), TEXTS)
EQP = EQF / "equity_per_paper.parquet"                    # notebook 17: study countries, for items without a place
if EQP.exists():
    SC = dict(pd.read_parquet(EQP, columns=["oa_id", "study_countries"]).values)
    T["country_paper"] = T.oa_id.map(SC).fillna("")
    T["country_any"] = T.country.where(T.country.ne(""), T.country_paper)
T.to_parquet(OUT_G / "gaps_private.parquet", index=False)
GP.public(T).to_csv(OUT_G / "gaps_public.csv", index=False)
print(f"items: {len(T)} from {T.oa_id.nunique()} papers ({T.oa_id.nunique() / len(S):.0%} of the sample) | "
      f"evidence in the text {T.evidence_in_text.mean():.1%} | summary copied from the paper {T.summary_copied.mean():.1%}")
display(pd.crosstab(T.topic, T.kind, margins=True).sort_values("All", ascending=False))
print("gaps open after the paper / addressed by it:", T[T.kind.eq("gap")].status.value_counts().to_dict(),
      "| country named in the item:", f"{T.country.ne('').mean():.0%}",
      f"| with the paper's study country: {T.country_any.ne('').mean():.0%}" if "country_any" in T else "")
print("audience of recommendations:", T[T.kind.eq("recommendation")].audience.value_counts().to_dict())
cols = ["oa_id", "kind", "status", "topic", "audience", "organism", "country", "summary", "section", "evidence"]
for k in GP.KINDS:
    print(f"\n== {k}"); display(T[T.kind.eq(k)][cols].head(8))

# %%
# 8 · Reporting-quality checklist (facts v6 of notebook 12 + coordinates by the rules + sequences of notebook 18 +
#     ethics statements of notebook 17). Each item True / False / not applicable; score = share of applicable items.
SAMP = pd.read_parquet(OUT_X / "facts_sampling.parquet")
RULES = pd.read_parquet(OUT_X / "facts_rules.parquet") if (OUT_X / "facts_rules.parquet").exists() else pd.DataFrame()
coords = set(RULES.work_id[RULES.n_coordinates.gt(0)]) if "n_coordinates" in RULES else set()   # store ids = oa ids
LABW = pd.read_parquet(OUT_X / "facts_lab_work.parquet") if (OUT_X / "facts_lab_work.parquet").exists() else pd.DataFrame(columns=["oa_id", "step"])
SP = pd.read_parquet(SEQ) if SEQ.exists() else pd.DataFrame(columns=["oa_id", "n_own", "n_cited", "n_unclear"])
sequenced = set(LABW.oa_id[LABW.step.eq("sequencing")]) | set(SP.oa_id[SP.n_own.gt(0)])
shared = set(SP.oa_id[SP.n_own.gt(0)])
fl = sorted(EQF.glob("statement_flags*.parquet"))
ethics = set(pd.read_parquet(fl[-1]).query("ethics_approval").oa_id) if fl else set()
CL = X.checklist(SAMP, coords, sequenced, shared, ethics)
CL.to_parquet(OUT_G / "reporting_checklist.parquet", index=False)
if CL.empty:
    print("no v6 facts yet: rerun notebook 12 (it asks the facts with the reporting block)")
else:
    print(f"papers with a checklist: {len(CL)} | field studies {CL.field_study.sum()} (location, dates, specimens and ethics "
          f"apply to them) | mean score {CL.score.mean():.2f} | items per paper {CL.n_items.mean():.1f}")
    share = pd.DataFrame({c: [CL[c].dropna().astype(bool).mean(), CL[c].notna().sum()] for c in X.CHECKLIST},
                         index=["met", "applicable"]).T.round(3)
    display(share.sort_values("met"))
    print("also reported: negative results", f"{CL.negative_results.mean():.0%}", "| limitations in the methods / results",
          f"{CL.limitations_in_methods.mean():.0%}")
    display(CL.merge(S[["oa_id", "oa_year"]], on="oa_id").assign(decade=lambda d: d.oa_year // 10 * 10)
            .groupby("decade").score.agg(["size", "mean"]).round(2))

# %%
# 9 · Your check (30 papers): fill 'correct' (yes / no / unsure) and 'fix'; note missed items in 'fix'.
REV = GP.review_sheet(T, OUT_G / "gaps_review.xlsx", n_papers=30)
print(f"{len(REV)} items from {REV.oa_id.nunique()} papers -> {OUT_G / 'gaps_review.xlsx'}")
