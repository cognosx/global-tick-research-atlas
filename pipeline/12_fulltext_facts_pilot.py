# %% [markdown]
# # 12 · Facts from full text: prevalence, sampling effort, lab location, sequences, tools
# 
# **Why.** Entities (notebook 11) say *what* a paper is about. Full text also says *what it measured*: how many ticks
# were tested and how many were positive, how they were collected, where the lab work was done, which sequences were
# deposited, which tools were used. These facts turn the atlas into data people can map, pool and audit.
# 
# **A · Rule-based (free, every paper in the full-text store).** Accession numbers (GenBank / ENA / DDBJ, SRA,
# BioProject; this study's deposits vs cited ones), GPS coordinates and altitude, primer sequences, software
# (+ version), commercial kits and vendors, statistical methods, data-availability statement (repository or
# "upon request"). From Methods + Results + tables; the data statement from its own section.
# 
# **B · LLM pilot (same 200 papers as notebook 11; one paper per call; prompt v2 after the first run).** The model reads title, abstract, keywords,
# the full Methods + Results and the tables (prevalence is often only in tables). It returns:
# - **sampling**: collection methods, n sites / ticks / hosts / people, duration, how ticks were identified;
# - **prevalence**: one record per pathogen x tested organism (x stage / place / period when the paper splits them):
#   n tested, n positive (0 = negative result), individuals or pools, test, setting (field / experimental /
#   clinical / compilation); tick infestation of hosts goes to its own table;
# - **lab_work**: the country and provider (research institution, public agency, commercial service) of each lab
#   step -> compared with the sampling countries: research done abroad (dependency) vs a paid service abroad;
# - **strains** (genotypes, variants, clades), **control** (acaricide bioassays, resistance mutations, vaccines,
#   interventions with their numbers), citizen science, museum / biobank collections.
# Numbers must be in the text (never computed). Checks: positives <= tested, reported % vs n_pos / n_tested.
# 
# **Outputs** (`entities_pilot/fulltext_facts/`): `facts_rules.parquet` (all papers) + long tables, the five LLM
# tables as parquet, `checks.csv`, `lab_vs_field.parquet`, and `facts_pilot_review.xlsx` to check by hand
# (30 papers; `correct` = yes / no / unsure, `fix` = the right value). Abstracts and full texts stay private;
# only these derived fields are meant for release.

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
import gtra.fulltext_extract as F, gtra.fulltext_facts as X
import gtra.regression as RG
for mod in (G, E, LL, F, X, RG): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 90)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
OUT_E  = PRE / "entities_pilot"
LLM_CACHE = OUT_E / "llm_cache"
OUT_FT = OUT_E / "fulltext_pilot"                       # notebook 11: the 200-paper sample
OUT_X  = OUT_E / "fulltext_facts";  OUT_X.mkdir(parents=True, exist_ok=True)
PARSED = Path(ROOT) / "fulltext_store" / "parsed"
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
INCLUDE_TABLES = True                                   # prevalence is often only in tables
FACTS_VERSION = X.FACTS_VERSION          # newest prompt; "gtra-facts-ft-pilot-v4" = reuse the last pilot answers (no cost)
PRICE_IN, PRICE_OUT = None, None                        # <-- $ per 1M input / output tokens, to see the cost

# %%
# 3 · A · Rule-based facts for EVERY paper in the store (free; a few minutes)
KINDS = list(X.METHODS_RESULTS) + list(X.DATA_SECTIONS) + list(X.ETHICS_SECTIONS)
secs_all = pd.read_parquet(PARSED / "sections.parquet", columns=["work_id", "order", "canonical", "text"],
                           filters=[("canonical", "in", KINDS)])
objs_all = pd.read_parquet(PARSED / "objects.parquet", columns=["work_id", "kind", "caption", "text"])
RULES = X.scan_store(secs_all, objs_all)
RULES.to_parquet(OUT_X / "facts_rules.parquet", index=False)
for col in ("coordinates", "altitude", "software", "accessions"):
    X.explode(RULES, col).to_parquet(OUT_X / f"rules_{col}.parquet", index=False)
n = len(RULES)
print(f"{n:,} papers scanned")
display(pd.DataFrame({
    "papers": [int((RULES.n_accessions > 0).sum()), int((RULES.n_deposited > 0).sum()), int((RULES.n_coordinates > 0).sum()),
               int(RULES.altitude.ne("[]").sum()), int((RULES.n_primers > 0).sum()), int((RULES.n_software > 0).sum()),
               int(RULES.kits.ne("[]").sum()), int(RULES.stats.ne("[]").sum()), int(RULES.has_data_statement.sum())]},
    index=["accession numbers (any)", "sequences deposited by the study", "GPS coordinates", "altitude",
           "primer sequences", "software named", "commercial kits", "statistical methods", "data-availability statement"]
).assign(share=lambda d: (d.papers / n).round(3)))
print(f"sequences deposited: {int(RULES.n_deposited.sum()):,} accessions | coordinates: {int(RULES.n_coordinates.sum()):,} points")
for c in ("permits", "data_links", "figure_kinds"):
    e = RULES[c].fillna("").str.split("; ").explode().loc[lambda x: x.ne("")]
    print(f"{c}:", (e.value_counts() / n).round(3).to_dict())

# %%
# 3b · What is used: software, vendors, statistics, data statements (top 20 each)
def top(col, k=20):
    s = RULES[col].map(json.loads).explode().dropna()
    s = s.map(lambda x: x["name"] if isinstance(x, dict) else x)
    return s.value_counts().head(k).rename("papers")
for c in ("software", "vendors", "stats", "data_where"):
    print(f"\n{c}"); display(top(c).to_frame().T)
if "genes" in RULES:                                  # marker genes named in the Methods (rules)
    g = RULES.genes.fillna("").str.split("; ").explode().loc[lambda x: x.ne("")]
    print("\nmarker genes (papers)"); display(g.value_counts().head(25).rename("papers").to_frame().T)

# %%
# 4 · B · The 200-paper sample of notebook 11, with Methods + Results + tables (nothing cut)
S = pd.read_parquet(OUT_FT / "pilot_sample.parquet")
ids = S.oa_id.tolist()
secs = pd.read_parquet(PARSED / "sections.parquet", columns=["work_id", "order", "canonical", "heading", "text"],
                       filters=[("work_id", "in", ids)])
docs_t = pd.read_parquet(PARSED / "documents.parquet", columns=["work_id", "abstract", "keywords"],
                         filters=[("work_id", "in", ids)])
KWF = PRE / "entities_full" / "keywords.parquet"
kw = pd.read_parquet(KWF) if KWF.exists() else None
objs = pd.read_parquet(PARSED / "objects.parquet", filters=[("work_id", "in", ids)]) if INCLUDE_TABLES else None
S = F.prepare(S, secs, docs_t, kw, objs)
n = S.full_text.str.len()
print(f"{len(S)} papers | characters per paper (with tables): median {int(n.median()):,}, max {int(n.max()):,} "
      f"(≈ {int(n.max() / 4):,} tokens)")

# %%
# 5 · Estimate before paying
done = LL.cached_answers(S, FACTS_VERSION, LLM_CACHE)["gpt_6_luna"]
todo = S[~S.oa_id.isin(done)]
per_call = [len(X.FACTS_PROMPT) + len(X.message_facts([r])) for r in todo.to_dict("records")]
tok_in, tok_out = sum(per_call) / 4, len(todo) * 8000 / 4
print(f"already answered: {len(done)} | to ask: {len(todo)} | largest call ≈ {max(per_call, default=0) / 4:,.0f} tokens")
print(f"≈ {tok_in / 1e6:,.2f} M input tokens + {tok_out / 1e6:,.2f} M output tokens")
if PRICE_IN and PRICE_OUT:
    print(f"≈ ${tok_in / 1e6 * PRICE_IN + tok_out / 1e6 * PRICE_OUT:,.2f}")

# %%
# 5b · Regression check: ~11 short test texts built from the audit cases (collected vs tested, no sums, of_positive,
#      subgroup rows + total, infestation, negative results, pools, commercial sequencing abroad, experimental setting,
#      identification key). A new prompt must pass them before the pilot run. Small calls, cached.
RUN_REGRESSION = False                         # True once per prompt version
REG = RG.run("facts", cache_dir=LLM_CACHE, call=RUN_REGRESSION)
REG.to_csv(OUT_X / f"regression_{X.FACTS_VERSION}.csv", index=False)
REG_OK = len(REG) > 0 and bool(REG.passed.all())
display(REG[~REG.passed][["case", "why", "check", "got"]])

# %%
# 6 · LLM facts (set RUN_LLM = True after reading cells 5 and 5b). Safe to stop and rerun: answers are cached.
RUN_LLM = False
RUN_DESPITE_FAILED_REGRESSION = False         # True only after reading the failed checks in cell 5b
LL.WORKERS = 8
if RUN_LLM:
    assert FACTS_VERSION == X.FACTS_VERSION, "RUN_LLM uses the newest prompt: set FACTS_VERSION = X.FACTS_VERSION in cell 2"
    assert REG_OK or RUN_DESPITE_FAILED_REGRESSION, "the prompt fails regression checks (cell 5b): fix it, or read them and set RUN_DESPITE_FAILED_REGRESSION"
    LL.extract(S, X.FACTS_PROMPT, X.message_facts, X.validate_facts, FACTS_VERSION, cache_dir=LLM_CACHE,
               providers=("gpt_6_luna",), batch=1)
ANS = LL.cached_answers(S, FACTS_VERSION, LLM_CACHE)["gpt_6_luna"]
print(f"facts answers: {len(ANS)} of {len(S)}")

# %%
# 7 · Tables + automatic checks
assert ANS, "No answers yet: set RUN_LLM = True in cell 6 and run it."
T = X.tables(ANS, S)
ENT = LL.cached_answers(S, F.FT_VERSION, LLM_CACHE)["gpt_6_luna"] or \
      LL.cached_answers(S, "gtra-entities-ft-pilot-v6", LLM_CACHE)["gpt_6_luna"] or \
      LL.cached_answers(S, "gtra-entities-ft-pilot-v5", LLM_CACHE)["gpt_6_luna"] or \
      LL.cached_answers(S, "gtra-entities-ft-pilot-v4", LLM_CACHE)["gpt_6_luna"] or \
      LL.cached_answers(S, E.ENTITY_VERSION_V11, LLM_CACHE)["gpt_6_luna"]       # full-text entities if run, else abstract
ENT = {w: F.clean(o) for w, o in ENT.items()}               # same clean-up as notebook 11 cell 7
if "full_text" in S:
    ENT = F.reapply_roles(ENT, dict(zip(S.oa_id, S.oa_title.fillna("") + "\n" + S.abstract.fillna("") + "\n" + S.full_text.fillna(""))))
REV_IDS = {w for w in S.oa_id if F.is_review(ENT.get(w))}
print(f"reviews (study design review_synthesis), kept in the tables but left out of the summaries: {len(REV_IDS)}")
for k, d in T.items():
    d.to_parquet(OUT_X / f"facts_{k}.parquet", index=False)
    print(f"{k:11s} {len(d):5,} rows | papers {d.oa_id.nunique() if len(d) else 0}")
CHK = X.checks(T); CHK.to_csv(OUT_X / "checks.csv", index=False)
display(CHK)

# Grounding: n tested / n positive written in the text the model read (Methods + Results + tables)?
TXT = dict(zip(S.oa_id, S.oa_title.fillna("") + "\n" + S.abstract.fillna("") + "\n" + S.full_text.fillna("")))
GP = X.grounding(T["prevalence"], TXT)
GP.to_parquet(OUT_X / "prevalence_grounding.parquet", index=False)
f = GP[GP.setting.eq("field") & GP.n_tested.notna() & GP.n_positive.notna()]
print(f"field records with both numbers: {len(f)} | both written in the text: {int(f.grounded.sum())} ({f.grounded.mean():.1%})")
display(f[~f.grounded][["oa_id", "pathogen", "n_tested", "n_positive", "evidence"]].head(20))

# Cross-check: pathogens with field prevalence records missing from the same paper's entity answer (-> union later)
CC = X.cross_check(T, ENT)
CC.to_csv(OUT_X / "cross_check_pathogens.csv", index=False)
print(f"pathogens in prevalence but not in the entity answer: {len(CC)} (papers {CC.oa_id.nunique()})")
display(CC.head(15))

# %%
# 8 · Sampling: how ticks were collected and identified; which numbers the papers give
sp = T["sampling"]
print("collection methods (papers):")
display(sp.collection_methods.str.split("; ").explode().replace("", np.nan).dropna().value_counts().to_frame("papers").T)
print("identification:"); display(sp.identification.value_counts().to_frame("papers").T)
display(pd.DataFrame({"papers giving it": [int(sp[c].notna().sum()) for c in
                      ("n_sites", "n_ticks_collected", "n_hosts_examined", "n_people")]},
                     index=["n sites", "n ticks collected", "n hosts examined", "n people"]))
print(f"citizen science: {int(sp.citizen_science.sum())} papers | collections named: {int(sp.collections.ne('').sum())} papers")

# %%
# 9 · Prevalence records: how many, negatives, pools, tests; a few examples
p = T["prevalence"]
p = p[~p.oa_id.isin(REV_IDS)]
print("setting:", p.setting.value_counts().to_dict(), "| generic pathogen names:", int(p.generic_pathogen.sum()),
      "| denominator differs from the evidence:", int(p.denominator_differs.sum()))
inf = T["infestation"]
print(f"tick infestation records (hosts examined for ticks): {len(inf)} from {inf.oa_id.nunique() if len(inf) else 0} papers")
print(f"{len(p):,} records from {p.oa_id.nunique()} papers | totals {int(p.level.eq('total').sum())} | "
      f"negative results {int((p.n_positive == 0).sum())} | pools {int(p.unit.eq('pools').sum())}")
display(p.test.value_counts().to_frame("records").T)
display(p.sample_type.value_counts().to_frame("records").T)
display(p.sample(min(12, len(p)), random_state=1)[["oa_id", "pathogen", "tested_organism", "life_stage", "place",
        "country", "period", "n_tested", "n_positive", "unit", "prevalence_pct", "test", "evidence"]])

# %%
# 10 · Where was the lab work done? Sampling countries vs lab countries
#      research_abroad = a research institution or public agency abroad (dependency); outsourced = commercial service
print("lab providers:", T["lab_work"].provider.value_counts().to_dict())
LVF = X.lab_vs_field(T, ENT, exclude=REV_IDS)
LVF.to_parquet(OUT_X / "lab_vs_field.parquet", index=False)
print(f"papers saying where lab work was done: {len(LVF)} | research step abroad: {int(LVF.research_abroad.sum())} | "
      f"only a commercial service abroad: {int((LVF.outsourced_abroad & ~LVF.research_abroad).sum())}")
display(LVF[LVF.research_abroad][["oa_id", "field_countries", "research_abroad_countries", "research_abroad_steps"]])
display(LVF[LVF.outsourced_abroad][["oa_id", "field_countries", "outsourced_countries", "outsourced_steps"]])

# %%
# 11 · Strains and control results
st, ct = T["strains"], T["control"]
print(f"strains / genotypes: {len(st)} from {st.oa_id.nunique() if len(st) else 0} papers")
display(st.head(10))
print(f"control results: {len(ct)} from {ct.oa_id.nunique() if len(ct) else 0} papers")
if len(ct):
    display(ct.kind.value_counts().to_frame("records").T); display(ct.head(10))
# facts v8: environment of the sampling sites, risk factors (measures of association)
sp = T["sampling"]
if "env_habitats" in sp:
    h = sp.env_habitats.fillna("").str.split("; ").explode().loc[lambda x: x.ne("")]
    print("habitats (papers):", h.value_counts().to_dict())
    print({c: f"{sp[c].fillna('').ne('').mean():.0%}" for c in ("env_altitude", "env_temperature", "env_humidity", "env_season")},
          "| climate / weather data used:", f"{sp.env_climate_data_used.fillna(False).astype(bool).mean():.0%}")
rf = T.get("risk_factors", pd.DataFrame())
print(f"risk factors: {len(rf)} from {rf.oa_id.nunique() if len(rf) else 0} papers")
if len(rf):
    print("measures:", rf.measure.value_counts().to_dict(), "| adjusted:", int(rf.adjusted.sum()), "| significant:", int(rf.significant.sum()))
    display(rf[["oa_id", "outcome", "population", "factor", "measure", "value", "ci_low", "ci_high", "p_value", "adjusted", "evidence"]].head(20))

# %%
# 12 · Your check (30 papers): fill 'correct' (yes / no / unsure) and 'fix' in each sheet, save, send it back.
#      Rerunning keeps what you already typed.
SH = X.review_sheet(T, S, OUT_X / "facts_pilot_review.xlsx", n_papers=30)
print({k: len(v) for k, v in SH.items()}, "->", OUT_X / "facts_pilot_review.xlsx")
