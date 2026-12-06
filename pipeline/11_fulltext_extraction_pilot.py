# %% [markdown]
# # 11 · Full-text extraction pilot: what do Methods and Results add to the abstract extraction?
# 
# **Question.** The entity dataset (notebooks 06-07) was extracted from titles and abstracts. For ~10,000 papers we now
# also have the split full text (notebook 10). Before paying for a full run, this pilot measures, field by field,
# what the full text adds: more tick species? sampling places and dates? lab techniques? And whether what it adds is
# correct.
# 
# **Design.** 200 papers with a well-split full text (score >= 0.6), stratified by source (JATS 40%, GROBID 25%,
# PyMuPDF 20%, HTML 15%). The LLM gets exactly the same instructions and output keys as the abstract run (prompt v11,
# validator v11), plus a short note on how to use the full text. The record carries TITLE, ABSTRACT, KEYWORDS and the
# full METHODS and RESULTS sections (including "Results and discussion" and case presentations), in reading order.
# Nothing is cut, and the validator keeps every item (no 30-item cap). Introduction, Discussion, back matter and
# references are not sent. One paper per call. Prompt v7 asks for every organism named in Methods and Results with a
# ROLE (detected, tested negative, studied, reference, lab tool, background, unclear) and a short exact QUOTE; the code
# keeps the findings and stores the rest for audit (cell 7d). Before a run, the prompt must pass the regression set
# (cell 5b): about 20 short test texts built from the cases found in the audits.
# The abstract answers already in the cache are the comparison, so only the full-text calls cost money.
# 
# **Outputs** (folder `entities_pilot/fulltext_pilot/`): the comparison table, a summary per field and per source,
# and `fulltext_pilot_review.xlsx`: the items gained or lost for 40 papers, with a `correct` column for you to fill
# (is the item really what this study did or found?). Precision of the gained items decides whether a full run is
# worth it, and for which fields.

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
import gtra.entities as E, gtra.lookups as L, gtra.llm_label as LL, gtra.screen_llm as G, gtra.rescreen as R
import gtra.fulltext_extract as F, gtra.regression as RG
for mod in (G, L, E, LL, R, F, RG): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 90)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
CANON  = PRE / "dedupe/works_canonical.parquet"
OUT_A  = PRE / "abstracts"
SCREEN = PRE / "screening"
OUT_E  = PRE / "entities_pilot"
LLM_CACHE = OUT_E / "llm_cache"                 # same cache as notebooks 06-07: abstract answers are reused
OUT_FT = OUT_E / "fulltext_pilot";  OUT_FT.mkdir(parents=True, exist_ok=True)
PARSED = Path(ROOT) / "fulltext_store" / "parsed"
L.LOOKUP_DIR = PRE / "lookups"
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
N_PILOT = 200
FT_VERSION = F.FT_VERSION          # newest prompt (v7, roles); "gtra-entities-ft-pilot-v5" = reuse the last pilot answers (no cost)
INCLUDE_TABLES = False                          # True = also send tables (as text) and figure captions
PRICE_IN, PRICE_OUT = None, None                # <-- $ per 1M input / output tokens, to see the cost in cell 5

# %%
# 3 · The included papers (as in notebook 07 cell 3)
scr = pd.read_parquet(SCREEN / R.FINAL_NAME)
scr["oa_id"] = scr["oa_id"].map(G.short_id)
w = pd.read_parquet(CANON, columns=["oa_id", "oa_title", "oa_abstract", "oa_pmid", "oa_language", "oa_year"])
w["oa_id"] = w["oa_id"].map(G.short_id)
ab = pd.read_parquet(OUT_A / "abstracts_enriched.parquet", columns=["oa_id", "abstract"])
d = scr[["oa_id", "gtra_class", "gtra_include", "count_as_study"]].merge(w, on="oa_id", how="left").merge(ab, on="oa_id", how="left")
d["abstract"] = d["abstract"].fillna(d["oa_abstract"]).fillna("")
recs = d[d["gtra_include"].fillna(False).astype(bool)].reset_index(drop=True)
print(f"{len(recs):,} included papers")

# %%
# 4 · Pilot sample: papers with a Methods block from a well-split full text, stratified by source
blocks = pd.read_parquet(PARSED / "text_blocks.parquet")
docs = pd.read_parquet(PARSED / "documents.parquet", columns=["work_id", "parser", "q_score"])
SAMPLE_FILE = OUT_FT / "pilot_sample.parquet"
if SAMPLE_FILE.exists():                           # fixed once drawn, so reruns compare the same papers
    S = pd.read_parquet(SAMPLE_FILE)
else:
    S = F.draw_sample(recs, blocks, docs, n=N_PILOT)
    S.to_parquet(SAMPLE_FILE, index=False)
print(f"{len(S)} papers"); display(S.parser.value_counts().to_frame("papers"))
display(S.gtra_class.value_counts().to_frame("papers"))
# what the model reads, nothing cut: title, abstract (article's own if none), author keywords (notebook 07; else the
# article's own), full Methods + Results sections in reading order
ids = S.oa_id.tolist()
secs = pd.read_parquet(PARSED / "sections.parquet", columns=["work_id", "order", "canonical", "heading", "text"],
                       filters=[("work_id", "in", ids)])
docs_t = pd.read_parquet(PARSED / "documents.parquet", columns=["work_id", "abstract", "keywords"],
                         filters=[("work_id", "in", ids)])
KWF = PRE / "entities_full" / "keywords.parquet"
kw = pd.read_parquet(KWF) if KWF.exists() else None
if kw is None:
    print("! keywords.parquet (notebook 07 cell 4) not found: only the article's own keywords are used")
objs = pd.read_parquet(PARSED / "objects.parquet", filters=[("work_id", "in", ids)]) if INCLUDE_TABLES else None
S = F.prepare(S, secs, docs_t, kw, objs)
n = S.full_text.str.len()
print(f"Methods + Results for {n.gt(0).sum()} of {len(S)} papers | characters per paper: median {int(n.median()):,}, "
      f"90th pct {int(n.quantile(.9)):,}, max {int(n.max()):,} (≈ {int(n.max() / 4):,} tokens)")
print(f"with abstract: {S.abstract.str.len().ge(100).sum()} | with keywords: {S.kw_author.ne('').sum()} of {len(S)}")
abs_ans = LL.cached_answers(S, E.ENTITY_VERSION_V11, LLM_CACHE)["gpt_6_luna"]
print(f"abstract answers already in the cache: {len(abs_ans)} of {len(S)}")

# %%
# 5 · Estimate before paying (one paper per call; ≈ 4 characters per token)
done = LL.cached_answers(S, FT_VERSION, LLM_CACHE)["gpt_6_luna"]
todo = S[~S.oa_id.isin(done)]
per_call = [len(F.FT_PROMPT) + len(F.message_ft([r])) for r in todo.to_dict("records")]
tok_in, tok_out = sum(per_call) / 4, len(todo) * 6000 / 4
print(f"already answered: {len(done)} | to ask: {len(todo)} papers | largest call ≈ {max(per_call, default=0) / 4:,.0f} tokens")
print(f"≈ {tok_in / 1e6:,.2f} M input tokens + {tok_out / 1e6:,.2f} M output tokens")
if PRICE_IN and PRICE_OUT:
    print(f"≈ ${tok_in / 1e6 * PRICE_IN + tok_out / 1e6 * PRICE_OUT:,.2f}")
else:
    print("set PRICE_IN / PRICE_OUT in cell 2 to see the cost")

# %%
# 5b · Regression check: ~20 short test texts built from the audit cases (sequence identity = finding, cloning hosts,
#      controls, specificity panels, immune challenges, background and cited species, reference sequences, OTU labels,
#      diseases not derived...). A new prompt must pass them before the pilot run. 20 small calls, cached.
RUN_REGRESSION = False                         # True once per prompt version
REG = RG.run("entities", cache_dir=LLM_CACHE, call=RUN_REGRESSION)
REG.to_csv(OUT_FT / f"regression_{F.FT_VERSION}.csv", index=False)
REG_OK = len(REG) > 0 and bool(REG.passed.all())
display(REG[~REG.passed][["case", "why", "check", "got"]])

# %%
# 6 · Full-text extraction (set RUN_LLM = True after reading cells 5 and 5b). Safe to stop and rerun: answers are cached.
RUN_LLM = False
RUN_DESPITE_FAILED_REGRESSION = False         # True only after reading the failed checks in cell 5b
LL.WORKERS = 8
if RUN_LLM:
    assert FT_VERSION == F.FT_VERSION, "RUN_LLM uses the newest prompt: set FT_VERSION = F.FT_VERSION in cell 2"
    assert REG_OK or RUN_DESPITE_FAILED_REGRESSION, "the prompt fails regression checks (cell 5b): fix it, or read them and set RUN_DESPITE_FAILED_REGRESSION"
    LL.extract(S, F.FT_PROMPT, F.message_ft, F.validate_ft, FT_VERSION, cache_dir=LLM_CACHE,
               providers=("gpt_6_luna",), batch=1)
ft_ans = LL.cached_answers(S, FT_VERSION, LLM_CACHE)["gpt_6_luna"]
print(f"full-text answers: {len(ft_ans)} of {len(S)}")

# %%
# 7 · What does full text add? (per field; overlap = shared items / all items)
assert ft_ans, "No full-text answers yet: set RUN_LLM = True in cell 6 and run it, then run cells 7-10."
# names compared on their accepted name (same name list + your name decisions as notebook 07): synonyms,
# abbreviations ("I. ricinus") and spellings match; an abstract genus named as a species in the full text = refined
import gtra.taxa_lexicon as TX
lex = TX.load_or_build(PRE / "lexicon" / "taxa_lexicon.parquet", "/content/ncbi_taxdump")
ADD_LOCAL = PRE / "lexicon" / "curated_additions_local_v8.csv"
resolver = TX.Resolver(lex, additions=[ADD_LOCAL] if ADD_LOCAL.exists() else None)
ft_ans = {w: F.clean(o) for w, o in ft_ans.items()}     # no institutions as places, no ticks among pathogens
TEXTS = dict(zip(S.oa_id, S.oa_title.fillna("") + "\n" + S.abstract.fillna("") + "\n" + S.kw_author.fillna("") + "\n"
                 + S.full_text.fillna("")))
ft_ans = F.reapply_roles(ft_ans, TEXTS)                 # v7+: specificity-panel organisms -> lab_tool (sentence check)
CMP = F.compare(abs_ans, ft_ans, S, resolver=resolver)
REV_IDS = {w for w in ft_ans if F.is_review(abs_ans.get(w), ft_ans.get(w))}    # study design = review_synthesis
CMP["study"] = ~CMP.oa_id.isin(REV_IDS)
CMP.to_parquet(OUT_FT / "comparison.parquet", index=False)
SUM = F.summary(CMP)
SUM.to_csv(OUT_FT / "summary_by_field.csv")
print(f"papers compared: {CMP.oa_id.nunique()} | primary studies {CMP[CMP.study].oa_id.nunique()} | "
      f"reviews and other non-study papers {CMP[~CMP.study].oa_id.nunique()}")
display(SUM)
print(f"\nPrimary studies only, without the {len(REV_IDS)} reviews (they repeat what the reviewed studies found):")
display(F.summary(CMP[CMP.study]))

# %%
# 7b · Did the v4 rules remove the lab-tool organisms? Earlier pilot (v3) vs this run, same 200 papers (no cost)
TOOLS = r"escherichia coli|pichia|m13|candida albicans|micrococcus|staphylococcus aureus|uncultured|clone|plasmid"
old = LL.cached_answers(S, "gtra-entities-ft-pilot-v3", LLM_CACHE)["gpt_6_luna"]
import re
rows = []
for name, ans in (("v3 (earlier pilot)", old), (FT_VERSION, ft_ans)):
    its = [i for o in ans.values() for f in ("pathogens", "other_organisms") for i in F._items(o, f)]
    rows.append({"run": name, "papers": len(ans), "pathogen + organism items": len(its),
                 "lab-tool / label items": sum(bool(re.search(TOOLS, i)) for i in its),
                 "papers with E. coli": sum("escherichia coli" in F._items(o, "pathogens") for o in ans.values())})
display(pd.DataFrame(rows).set_index("run"))

# %%
# 7c · Grounding: are the items gained with full text written in the text the model read? (no cost)
GR = F.grounding(CMP[CMP.study], TEXTS)
GR.to_csv(OUT_FT / "grounding.csv")
display(GR)

# %%
# 7d · v7 roles and quotes (no cost): which organisms were left out, and why? Is each quote really in the text?
ROLES = F.roles_table(ft_ans)
if ROLES.empty or ROLES.role.eq("unlabelled").all():
    print(f"{FT_VERSION} answers carry no roles (v7 and later only)")
else:
    QC = F.quote_check(ROLES, TEXTS)
    QC.to_parquet(OUT_FT / "organism_roles.parquet", index=False)      # private (quotes from the papers)
    print(f"{len(QC):,} organism items in {QC.oa_id.nunique()} papers | kept as findings: {QC.included.mean():.1%} | "
          f"quote really in the text: {QC.quote_in_text.mean():.1%} | name in its quote: {QC.name_in_quote.mean():.1%}")
    display(F.role_summary(QC))
    print("Left out, most frequent names per role (check that none is a real finding):")
    display(QC[~QC.included].groupby("role").as_written.agg(lambda x: x.value_counts().head(10).to_dict()).to_frame("names"))
    print("Quotes NOT found in the text (invented or reworded):")
    display(QC[~QC.quote_in_text][["oa_id", "field", "as_written", "role", "quote"]].head(25))
    RR = F.role_review_sheet(QC, S, OUT_FT / "organism_roles_review.xlsx", n_papers=40)
    print(f"{len(RR)} left-out or unclear items to check -> organism_roles_review.xlsx")

# %%
# 8 · Same, by full-text source: is GROBID / PyMuPDF / HTML text as useful as JATS?
key = ["tick_mentions", "pathogens", "hosts", "study_places", "study_period", "lab_techniques", "drivers"]
BP = F.summary(CMP[CMP.field.isin(key)], by="parser")[["papers", "papers_gaining", "papers_losing",
                                                         "mean_items_abstract", "mean_items_fulltext"]]
display(BP.unstack("parser"))

# %%
# 9 · Examples: the papers with the largest gains
top = CMP.groupby("oa_id").n_gained.sum().sort_values(ascending=False).head(3).index
for w in top:
    m = S.set_index("oa_id").loc[w]
    print("\n==", w, m["oa_title"], "|", m["parser"], "|", "review" if w in REV_IDS else "study")
    for r in CMP[(CMP.oa_id == w) & (CMP.n_gained + CMP.n_lost > 0)].itertuples():
        print(f"  {r.field:18s} +{r.gained}" + (f"  -{r.lost}" if r.lost else "")
              + (f"  refined: {r.refined}" if r.refined else ""))

# %%
# 10 · Your check: are the gained items correct? Fill the 'correct' column (yes / no / unsure), save, and send it back.
#      Rerunning keeps what you already typed (matched on paper, field and item).
REV = F.review_sheet(CMP, S, OUT_FT / "fulltext_pilot_review.xlsx", n_papers=40)
print(f"{len(REV)} items to check -> {OUT_FT / 'fulltext_pilot_review.xlsx'}")
display(REV.groupby(["field", "change"]).size().unstack(fill_value=0))
