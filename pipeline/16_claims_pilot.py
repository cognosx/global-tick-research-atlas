# %% [markdown]
# # 16 · "First report" and new-taxon claims, pilot: first records, first detections in a tick, new hosts, new species and genotypes, invasive populations, first human cases
# 
# **Why.** Surveillance and range-expansion studies need to know *when and where something was first reported*. Papers
# state it in one sentence, with fixed words ("first record", "for the first time", "sp. nov.", "novel genotype",
# "invasive", "established population"). Collected over the whole corpus, these sentences give a dated timeline of
# first records per country and species, and a list of claims to check against earlier papers of the same corpus.
# 
# **Design (cheap).** A rule-based finder keeps only the candidate sentences (title, abstract, Introduction, Methods,
# Results, Discussion, Conclusion); the LLM reads those sentences, not the paper, five papers per call, prompt
# `gtra-claims-ft-pilot-v2`. Papers without a candidate sentence cost nothing. Regression set of 14 cases first
# (cell 4): own vs cited claims, hedging, noise ("first author", "invasive procedures"), Spanish, first study vs first
# record.
# 
# **Checks (no cost):** evidence sentence in the paper, organism in the evidence, citation marker on an "own" claim,
# and for "first record" claims the papers of the corpus published EARLIER that already report the same organism in
# the same country (occurrence / prevalence records of the pilots; abstract-level mentions of notebook 07).
# **Outputs** (`entities_pilot/claims_pilot/`): claims table (private with the sentence, public without), checks, and
# `claims_review.xlsx` (30 papers) for your check.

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
import gtra.llm_label as LL, gtra.screen_llm as G, gtra.fulltext_extract as F, gtra.fulltext_claims as C, gtra.regression as RG
for mod in (G, LL, F, C, RG): importlib.reload(mod)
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
OUT_C  = OUT_E / "claims_pilot";  OUT_C.mkdir(parents=True, exist_ok=True)
PARSED = Path(ROOT) / "fulltext_store" / "parsed"
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
CLAIMS_VERSION = C.CLAIMS_VERSION
PRICE_IN, PRICE_OUT = None, None                          # <-- $ per 1M input / output tokens, to see the cost

# %%
# 3 · The 200-paper sample: candidate sentences from title, abstract and the claim sections
S = pd.read_parquet(OUT_FT / "pilot_sample.parquet")
ids = S.oa_id.tolist()
secs = pd.read_parquet(PARSED / "sections.parquet", columns=["work_id", "order", "canonical", "heading", "text"],
                       filters=[("work_id", "in", ids), ("canonical", "in", list(C.CLAIM_SECTIONS))])
S = S.drop(columns=["full_text", "methods", "results", "back"], errors="ignore").merge(
    C.claim_text(secs).rename("full_text"), left_on="oa_id", right_index=True, how="left")
S["full_text"] = S.full_text.fillna("")
S["abstract"] = S.abstract.fillna(S.get("oa_abstract", "")).fillna("")
YEARS_ALL = pd.read_parquet(CANON, columns=["oa_id", "oa_year"]).assign(oa_id=lambda d: d.oa_id.map(G.short_id))
S = S.drop(columns=["oa_year"], errors="ignore").merge(YEARS_ALL, on="oa_id", how="left")
S["snippets"] = [C.snippets(t, a, x) for t, a, x in zip(S.oa_title.fillna(""), S.abstract, S.full_text)]
ASK = S[S.snippets.ne("")].reset_index(drop=True)
print(f"{len(S)} papers | with claim sections: {S.full_text.ne('').sum()} | with candidate sentences: {len(ASK)} | "
      f"sentences: {ASK.snippets.str.count(chr(10)).add(1).sum():,} | characters sent: {ASK.snippets.str.len().sum():,}")
display(ASK[["oa_id", "oa_title", "snippets"]].head(5))

# %%
# 4 · Regression check: 14 short test texts (own vs cited, hedged, noise, new species, new host, invasive, first human
#     case, first study vs first record, Spanish, region scope, pronoun, claim limited to a tick). 14 small calls, cached.
RUN_REGRESSION = False                         # True once per prompt version
REG = RG.run("claims", cache_dir=LLM_CACHE, call=RUN_REGRESSION)
REG.to_csv(OUT_C / f"regression_{CLAIMS_VERSION}.csv", index=False)
REG_OK = len(REG) > 0 and bool(REG.passed.all())
display(REG[~REG.passed][["case", "why", "check", "got"]])

# %%
# 5 · Estimate before paying (5 papers per call)
done = LL.cached_answers(ASK, CLAIMS_VERSION, LLM_CACHE)["gpt_6_luna"]
todo = ASK[~ASK.oa_id.isin(done)]
tin = (len(C.CLAIMS_PROMPT) * len(todo) / 5 + todo.snippets.str.len().sum() + todo.oa_title.str.len().sum()) / 4
tout = len(todo) * 600 / 4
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
    LL.extract(ASK, C.CLAIMS_PROMPT, C.message_claims, C.validate_claims, CLAIMS_VERSION, cache_dir=LLM_CACHE,
               providers=("gpt_6_luna",), batch=5)
ANS = {w: C.validate_claims(o) for w, o in LL.cached_answers(ASK, CLAIMS_VERSION, LLM_CACHE)["gpt_6_luna"].items()}
print(f"answers: {len(ANS)} of {len(ASK)} papers asked | papers with at least one claim: "
      f"{sum(bool(o['claims']) for o in ANS.values())}")

# %%
# 7 · Claims table + checks against the text; earlier papers of the corpus for "first record" claims
assert ANS, "No answers yet: run cell 6 with RUN_LLM = True."
TEXTS = dict(zip(S.oa_id, S.oa_title.fillna("") + "\n" + S.abstract + "\n" + S.full_text))
T = C.checks(C.table(ANS, S), TEXTS)
OCC = OUT_E / "occurrence_pilot" / "occurrences_checked.parquet"
PREV = OUT_E / "fulltext_facts" / "facts_prevalence.parquet"
rel = sorted((PRE / "entities_full").glob("release_*/public"))[-1]
MEN = C.mentions_from_release(pd.read_parquet(next(rel.glob("paper_organisms*.parquet"))),
                              pd.read_parquet(next(rel.glob("paper_places*.parquet"))))
T = C.earlier_in_corpus(T, pd.read_parquet(OCC) if OCC.exists() else None, pd.read_parquet(PREV) if PREV.exists() else None,
                        dict(zip(YEARS_ALL.oa_id, YEARS_ALL.oa_year)), MEN)
REFS_W = C.references_from_works(pd.read_parquet(Path(f"{ROOT}/data_raw/{RUN}/A_ticks/works.parquet"),
                                                columns=["oa_id", "oa_referenced_works"]))
T = C.citation_check(T, REFS_W)                 # do first records cite the earlier corpus papers?
cc = T[T.citation_status.ne("not_checked")]
print("first records checked against the corpus:", cc.citation_status.value_counts().to_dict())
if len(cc):
    display(cc[cc.citation_status.isin(["earlier_not_cited", "earlier_cited"])][
        ["oa_id", "oa_year", "organism", "with", "qualifier", "country", "citation_status", "earlier_papers",
         "earlier_cited_records", "earlier_mentions"]].head(25))
T.to_parquet(OUT_C / "claims_private.parquet", index=False)
C.public(T).to_csv(OUT_C / "claims_public.csv", index=False)
print(f"claims: {len(T)} from {T.oa_id.nunique()} papers | own {T.own.mean():.0%} | hedged {T.hedged.mean():.0%} | "
      f"evidence in the text {T.evidence_in_text.mean():.1%} | organism in the evidence {T.organism_in_evidence.mean():.1%}")
display(C.summary(T))
print("by section:", T.section.value_counts().to_dict())

# %%
# 8 · What to read first: own claims with a citation marker; first records already reported earlier in the corpus;
#     evidence not found in the text. Then a few claims of each type.
cols = ["oa_id", "oa_year", "type", "organism", "with", "qualifier", "place", "country", "scope", "own", "hedged", "section", "evidence"]
print("organism not named (pronoun / generic word, left out of the timeline):", T[T.organism_unresolved].organism.tolist())
print("own claims with a citation marker (probably cited, not own):")
display(T[T.own_suspect][cols])
print("first records with EARLIER papers in the corpus (records / abstract mentions):")
print(f"(checked: {int(T.earlier_checked.sum())} own first records at country level; region / locality claims are not "
      f"checked, and a claim limited to a tick needs a record in that tick)")
display(T[T.earlier_papers.ne("") | T.earlier_mentions.ne("")][cols[:9] + ["earlier_papers", "earlier_mentions"]])
print("evidence not found in the text:")
display(T[~T.evidence_in_text][cols])
for ty in C.TYPES:
    x = T[T.type.eq(ty)]
    if len(x):
        print(f"\n== {ty} ({len(x)})"); display(x[cols].head(6))

# %%
# 9 · Your check (30 papers): fill 'correct' (yes / no / unsure) and 'fix'; note missed claims in 'fix'.
#     Rerunning keeps what you typed.
REV = C.review_sheet(T, OUT_C / "claims_review.xlsx", n_papers=30)
print(f"{len(REV)} claims from {REV.oa_id.nunique()} papers -> {OUT_C / 'claims_review.xlsx'}")
