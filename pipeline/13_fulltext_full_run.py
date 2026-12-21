# %% [markdown]
# # 13 · Full-text extraction, full run: entities (v8), facts (v8), occurrence records, novelty claims, research gaps and clinical cases, then the host–tick–pathogen network
# 
# **What it does.** The prompts tested in notebooks 11 and 12 (four audits against the papers' text, regression set
# passed) run on every included paper whose full text has Methods or Results sections (notebook 10). Same inputs as in
# the pilots: entities read title, abstract, keywords and the full Methods + Results; facts also read the tables.
# One paper per call, nothing cut. Answers are cached on Drive under the pilot versions, so the 200 pilot papers cost
# nothing and a stopped run resumes where it stopped.
# 
# **After the LLM** (no cost): the clean-up and role checks of notebook 11 (organisms labelled reference, lab tool or
# background are left out of the findings but kept in `organism_roles`); the facts tables and checks of notebook 12;
# the **union** of pathogens (field prevalence records of the facts answer added to the entity answer when missing,
# with provenance); then the same dataset builder as notebook 07 (names step, papers, long tables, reference tables).
# 
# **Occurrences** (prompt validated in notebook 14): species x place x date x life stage x count per table row, with
# explicit absences; checks against the text, names expanded and resolved to NCBI taxa, Darwin Core table
# (MaterialCitation, public without quotes) for distribution models, seasonality and GBIF.
# 
# **Outputs** (`fulltext_full/`): `release_ft_v8/public` (no text from the papers) and `release_ft_v8/private`
# (with evidence quotes), `organism_roles`, `facts_*` tables (public: quotes removed), `union_added.csv`, checks.
# The abstract-based dataset of notebook 07 is not changed: both can be compared paper by paper.
# 
# **Novelty claims** (prompt validated in notebook 16): "first record", "first detection in a tick", new hosts, new
# species and genotypes, invasive populations, first human cases. Only candidate sentences are sent (title, abstract,
# Introduction to Conclusion), five papers per call; papers without full text are covered by their title and abstract.
# Each "first record" claim is checked against EARLIER papers of the corpus (records and abstract mentions).
# 
# **Facts v8** (notebooks 12, 19, 20): + the reporting-quality block (checklist), co-infections, the environment of the
# sampling sites and risk factors (measures of association).
# **Research gaps** (notebook 19, `gtra-gaps-ft-pilot-v3`): gaps, recommendations, limitations from the candidate
# sentences of the abstract, Introduction, Discussion and Conclusion, five papers per call.
# **Clinical cases** (notebook 20, `gtra-clinical-ft-pilot-v4`): case reports and series selected without cost; one
# record per patient or group, deaths per record, imported cases; public file without place, symptoms or quotes.
# 
# **First 1,000 papers.** `LIMIT = 1000` in cell 6 runs every prompt on the same random 1,000 full-text papers (the
# pilot papers included, already answered); audit those outputs before setting `LIMIT = None` for the rest.
# 
# **Network** (as notebook 15): host–tick–pathogen links with counts and papers, gaps (hosts rarely screened, ticks
# never tested, always-negative pairs), node and edge lists, in `fulltext_full/network/`.

# %%
# 1 · Setup
from google.colab import drive, userdata
drive.mount('/content/drive')
!pip -q install openai pandas pyarrow openpyxl xlsxwriter requests rapidfuzz pycountry country_converter
import os, sys, json, time, importlib
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
from gtra.secrets import load_keys
KEYS = load_keys()
import numpy as np, pandas as pd
from pathlib import Path
import gtra.entities as E, gtra.taxa_lexicon as TX, gtra.lookups as L, gtra.llm_label as LL, gtra.screen_llm as G
import gtra.rescreen as R, gtra.dataset as D
import gtra.fulltext_extract as F, gtra.fulltext_facts as X, gtra.regression as RG, gtra.fulltext_occurrence as O
import gtra.fulltext_claims as C, gtra.network as N, gtra.fulltext_gaps as GPS, gtra.fulltext_clinical as CL
import gtra.abbreviations as AB
for mod in (G, L, E, TX, LL, R, D, F, X, RG, O, C, N, GPS, CL, AB): importlib.reload(mod)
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
LLM_CACHE = OUT_E / "llm_cache"                         # same cache as notebooks 06-12: pilot answers are reused
OUT    = PRE / "fulltext_full";  OUT.mkdir(parents=True, exist_ok=True)
PARSED = Path(ROOT) / "fulltext_store" / "parsed"
ADD_LOCAL = PRE / "lexicon" / "curated_additions_local_v8.csv"
L.LOOKUP_DIR = PRE / "lookups"
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
ENT_VERSION, FACTS_VERSION = F.FT_VERSION, X.FACTS_VERSION       # v8 and v8, as validated in notebooks 11, 12, 19, 20
OCC_VERSION = O.OCC_VERSION                                         # v1, as validated in notebook 14
CLAIMS_VERSION = C.CLAIMS_VERSION                                   # as validated in notebook 16
GAPS_VERSION, CLIN_VERSION = GPS.GAPS_VERSION, CL.CLIN_VERSION       # notebooks 19 and 20
TAG = "ft_v8"
PRICE_IN, PRICE_OUT = None, None                        # <-- $ per 1M input / output tokens, to see the cost in 5
print(ENT_VERSION, "|", FACTS_VERSION, "|", OCC_VERSION, "|", CLAIMS_VERSION, "|", GAPS_VERSION, "|", CLIN_VERSION, "|", OUT)

# %%
# 3 · Included papers (as notebook 07 cell 3) + author keywords (notebook 07 cell 4)
scr = pd.read_parquet(SCREEN / R.FINAL_NAME)
scr["oa_id"] = scr["oa_id"].map(G.short_id)
w = pd.read_parquet(CANON, columns=["oa_id", "oa_title", "oa_abstract", "oa_pmid", "oa_doi", "oa_language", "oa_year"])
w["oa_id"] = w["oa_id"].map(G.short_id)
ab = pd.read_parquet(OUT_A / "abstracts_enriched.parquet", columns=["oa_id", "abstract"])
d = scr[["oa_id", "gtra_class", "gtra_include", "count_as_study"]].merge(w, on="oa_id", how="left").merge(ab, on="oa_id", how="left")
d["abstract"] = d["abstract"].fillna(d["oa_abstract"]).fillna("")
recs = d[d["gtra_include"].fillna(False).astype(bool)].reset_index(drop=True)
recs["record_no"] = range(1, len(recs) + 1)
recs["pmid"] = recs["oa_pmid"].map(L.norm_pmid).fillna("")
kw = pd.read_parquet(PRE / "entities_full" / "keywords.parquet")
recs = recs.merge(kw, on="oa_id", how="left")
recs[["kw_author", "kw_mesh"]] = recs[["kw_author", "kw_mesh"]].fillna("")
print(f"{len(recs):,} included papers")

# %%
# 4 · Which papers have Methods / Results in the full-text store, and what the model reads (nothing cut)
secs = pd.read_parquet(PARSED / "sections.parquet", columns=["work_id", "order", "canonical", "heading", "text"],
                       filters=[("canonical", "in", list(F.SECTION_KINDS))])
secs = secs[secs.work_id.isin(set(recs.oa_id))]
docs_t = pd.read_parquet(PARSED / "documents.parquet", columns=["work_id", "abstract", "keywords", "parser"])
docs_t = docs_t[docs_t.work_id.isin(set(secs.work_id))]
objs = pd.read_parquet(PARSED / "objects.parquet")
objs = objs[objs.work_id.isin(set(secs.work_id))]
base = recs[recs.oa_id.isin(set(secs.work_id))].merge(docs_t[["work_id", "parser"]].rename(columns={"work_id": "oa_id"}),
                                                      on="oa_id", how="left")
SE = F.prepare(base, secs, docs_t, kw, None)        # entities: Methods + Results (as in the pilot)
SX = F.prepare(base, secs, docs_t, kw, objs)        # facts: + tables and figure captions (as in the pilot)
SE, SX = SE[SE.full_text.str.len() > 0].reset_index(drop=True), SX[SX.full_text.str.len() > 0].reset_index(drop=True)
del secs, objs
n = SX.full_text.str.len()
print(f"papers with Methods / Results: {len(SE):,} of {len(recs):,} included ({len(SE) / len(recs):.1%})")
print(f"characters per paper (with tables): median {int(n.median()):,}, 90th pct {int(n.quantile(.9)):,}, max {int(n.max()):,}")
display(SE.parser.value_counts().to_frame("papers"))
TEXTS = dict(zip(SE.oa_id, SE.oa_title.fillna("") + "\n" + SE.abstract.fillna("") + "\n" + SE.kw_author.fillna("") + "\n"
                 + SE.full_text.fillna("")))
# novelty claims: candidate sentences of EVERY included paper (title + abstract; + Introduction..Conclusion when in the
# store), streamed from sections.parquet. Papers without a candidate sentence are not sent.
SNIP = C.snippets_from_store(PARSED / "sections.parquet", recs.oa_id, dict(zip(recs.oa_id, recs.abstract)),
                             dict(zip(recs.oa_id, recs.oa_title.fillna(""))))
SC = recs[recs.oa_id.isin(SNIP)][["oa_id", "oa_title", "abstract", "oa_year"]].copy()
SC["snippets"] = SC.oa_id.map(SNIP)
print(f"novelty claims: candidate sentences in {len(SC):,} of {len(recs):,} included papers "
      f"({SC.oa_id.isin(set(SE.oa_id)).sum():,} with full text) | characters to send {SC.snippets.str.len().sum():,}")
# research gaps: candidate sentences (abstract, Introduction, Discussion, Conclusion, Limitations) of every included paper
GSNIP = GPS.snippets_from_store(PARSED / "sections.parquet", recs.oa_id, dict(zip(recs.oa_id, recs.abstract)),
                                dict(zip(recs.oa_id, recs.oa_title.fillna(""))))
SG = recs[recs.oa_id.isin(GSNIP)][["oa_id", "oa_title", "abstract", "oa_year"]].copy()
SG["snippets"] = SG.oa_id.map(GSNIP)
print(f"research gaps: candidate sentences in {len(SG):,} papers | characters to send {SG.snippets.str.len().sum():,}")
# clinical cases: case reports / series among the full texts (no cost), with their case, methods, results, discussion
ksec = pd.read_parquet(PARSED / "sections.parquet", columns=["work_id", "order", "canonical", "text"],
                       filters=[("canonical", "in", list(CL.TEXT_SECTIONS))])
ksec = ksec[ksec.work_id.isin(set(recs.oa_id))]
have = ksec.groupby("work_id").canonical.agg(set)
cand = recs[recs.oa_id.isin(have.index)]
cand = cand[[CL.is_case_report(t, a, have.get(w, set())) for w, t, a in zip(cand.oa_id, cand.oa_title, cand.abstract)]]
SK = cand[["oa_id", "oa_title", "abstract", "oa_year"]].merge(
    CL.clinical_text(ksec[ksec.work_id.isin(set(cand.oa_id))]).rename("full_text"), left_on="oa_id", right_index=True, how="left")
SK["full_text"] = SK.full_text.fillna("")
del ksec
print(f"clinical: {len(SK):,} case reports / series with full text | characters to send {SK.full_text.str.len().sum():,}")

# %%
# 4b · Regression check of both prompts (cached: no cost if notebooks 11 and 12 ran it)
REG_E = RG.run("entities", cache_dir=LLM_CACHE, call=True)
REG_X = RG.run("facts", cache_dir=LLM_CACHE, call=True)
REG_O = RG.run("occurrence", cache_dir=LLM_CACHE, call=True)
REG_C = RG.run("claims", cache_dir=LLM_CACHE, call=True)
REG_G = RG.run("gaps", cache_dir=LLM_CACHE, call=True)
REG_K = RG.run("clinical", cache_dir=LLM_CACHE, call=True)
REGS = [REG_E, REG_X, REG_O, REG_C, REG_G, REG_K]
REG_OK = all(bool(r.passed.all()) for r in REGS)
display(pd.concat(REGS)[lambda d: ~d.passed])

# %%
# 5 · Estimate before paying (one paper per call; ≈ 4 characters per token; answers ≈ pilot size)
#     LIMIT: the same random papers for every prompt (the 200 pilot papers first, already answered); None = all
LIMIT = None
def first(S):
    if LIMIT is None or len(S) <= LIMIT:
        return S
    pilot = set(pd.read_parquet(OUT_E / "fulltext_pilot" / "pilot_sample.parquet", columns=["oa_id"]).oa_id)
    import hashlib                                   # stable order across sessions (Python's hash() is not)
    rnd = lambda w: int(hashlib.md5(f"gtra-{w}".encode()).hexdigest()[:8], 16)
    order = S.assign(_p=~S.oa_id.isin(pilot), _r=S.oa_id.map(rnd)).sort_values(["_p", "_r"])
    return order.head(LIMIT).drop(columns=["_p", "_r"])
KEEP = set(first(SX).oa_id) if LIMIT else None
lim = lambda S: S if KEEP is None else S[S.oa_id.isin(KEEP)]
SE_, SX_, SG_, SK_ = lim(SE), lim(SX), lim(SG), lim(SK)
SC_ = SC if KEEP is None else SC[SC.oa_id.isin(KEEP)]
print(f"this run: {len(SX_):,} papers with full text (LIMIT = {LIMIT})")
def est(S, prompt, msg, version, out_chars):
    done = LL.cached_answers(S, version, LLM_CACHE)["gpt_6_luna"]
    todo = S[~S.oa_id.isin(done)]
    tin = (len(prompt) * len(todo) + todo.full_text.str.len().sum() + todo.abstract.str.len().sum()) / 4
    return len(done), len(todo), tin, len(todo) * out_chars / 4
rows = {"entities": est(SE_, F.FT_PROMPT, F.message_ft, ENT_VERSION, 6000),
        "facts": est(SX_, X.FACTS_PROMPT, X.message_facts, FACTS_VERSION, 9000),
        "occurrences": est(SX_, O.OCC_PROMPT, O.message_occ, OCC_VERSION, 10000),
        "clinical": est(SK_, CL.CLIN_PROMPT, CL.message_clinical, CLIN_VERSION, 700)}
for name, S_, prompt, ver, oc in (("claims", SC_, C.CLAIMS_PROMPT, CLAIMS_VERSION, 600), ("gaps", SG_, GPS.GAPS_PROMPT, GAPS_VERSION, 500)):
    dn = LL.cached_answers(S_, ver, LLM_CACHE)["gpt_6_luna"]; tn = S_[~S_.oa_id.isin(dn)]
    rows[name] = (len(dn), len(tn), (len(prompt) * len(tn) / 5 + tn.snippets.str.len().sum()) / 4, len(tn) * oc / 4)
E5 = pd.DataFrame(rows, index=["answered", "to ask", "input tokens", "output tokens"]).T
E5["input M"], E5["output M"] = (E5["input tokens"] / 1e6).round(1), (E5["output tokens"] / 1e6).round(1)
display(E5[["answered", "to ask", "input M", "output M"]])
if PRICE_IN and PRICE_OUT:
    print(f"≈ ${(E5['input tokens'].sum() * PRICE_IN + E5['output tokens'].sum() * PRICE_OUT) / 1e6:,.0f} for both")
else:
    print("set PRICE_IN / PRICE_OUT in cell 2 to see the cost")
print(f"time ≈ {(E5.loc[['entities', 'facts', 'occurrences'], 'to ask'].sum()) * 30 / 10 / 3600:,.1f} h for the three "
      f"full-text prompts at ~30 s per call with 10 calls in parallel; claims + gaps + clinical ≈ "
      f"{(E5.loc[['claims', 'gaps'], 'to ask'].sum() / 5 * 15 + E5.loc['clinical', 'to ask'] / 5 * 40) / 10 / 3600:,.1f} h")

# %%
# 6 · LLM runs (set RUN_ENTITIES / RUN_FACTS / RUN_OCCURRENCES / RUN_CLAIMS = True after reading 4b and 5). In chunks;
#     safe to stop and rerun (one prompt per session is easiest).
RUN_ENTITIES, RUN_FACTS, RUN_OCCURRENCES, RUN_CLAIMS = True, True, True, True
RUN_GAPS, RUN_CLINICAL = True, True
CHUNK = 1000
LL.WORKERS = 10                                      # more in parallel = faster, if your OpenAI rate limit allows
if RUN_ENTITIES or RUN_FACTS or RUN_OCCURRENCES or RUN_CLAIMS or RUN_GAPS or RUN_CLINICAL:
    assert REG_OK, "a regression check fails (cell 4b): fix it before the full run"
t0 = time.time()
for name, on, S_, prompt, msg, val, ver, bs in (
        ("entities", RUN_ENTITIES, SE_, F.FT_PROMPT, F.message_ft, F.validate_ft, ENT_VERSION, 1),
        ("facts", RUN_FACTS, SX_, X.FACTS_PROMPT, X.message_facts, X.validate_facts, FACTS_VERSION, 1),
        ("occurrences", RUN_OCCURRENCES, SX_, O.OCC_PROMPT, O.message_occ, O.validate_occ, OCC_VERSION, 1),
        ("claims", RUN_CLAIMS, SC_, C.CLAIMS_PROMPT, C.message_claims, C.validate_claims, CLAIMS_VERSION, 5),
        ("gaps", RUN_GAPS, SG_, GPS.GAPS_PROMPT, GPS.message_gaps, GPS.validate_gaps, GAPS_VERSION, 5),
        ("clinical", RUN_CLINICAL, SK_, CL.CLIN_PROMPT, CL.message_clinical, CL.validate_clinical, CLIN_VERSION, 5)):
    if not on:
        continue
    for s in range(0, len(S_), CHUNK):
        LL.extract(S_.iloc[s:s + CHUNK], prompt, msg, val, ver, cache_dir=LLM_CACHE, providers=("gpt_6_luna",), batch=bs)
        print(f"  {name}: {min(s + CHUNK, len(S_)):,} / {len(S_):,} | {(time.time() - t0) / 60:,.0f} min")
ENT0 = LL.cached_answers(SE, ENT_VERSION, LLM_CACHE)["gpt_6_luna"]
ANS = LL.cached_answers(SX, FACTS_VERSION, LLM_CACHE)["gpt_6_luna"]
OANS = {w: O.validate_occ(o) for w, o in LL.cached_answers(SX, OCC_VERSION, LLM_CACHE)["gpt_6_luna"].items()}
CANS = {w: C.validate_claims(o) for w, o in LL.cached_answers(SC, CLAIMS_VERSION, LLM_CACHE)["gpt_6_luna"].items()}
GANS = {w: GPS.validate_gaps(o) for w, o in LL.cached_answers(SG, GAPS_VERSION, LLM_CACHE)["gpt_6_luna"].items()}
KANS = {w: CL.validate_clinical(o) for w, o in LL.cached_answers(SK, CLIN_VERSION, LLM_CACHE)["gpt_6_luna"].items()}
print(f"answers: entities {len(ENT0):,} of {len(SE):,} | facts {len(ANS):,} of {len(SX):,} | "
      f"occurrences {len(OANS):,} of {len(SX):,} | claims {len(CANS):,} of {len(SC):,} | gaps {len(GANS):,} of {len(SG):,} | "
      f"clinical {len(KANS):,} of {len(SK):,}")
print("(the steps below use the papers answered so far: with LIMIT they describe the first run)")

# %%
# 7 · After the LLM (no cost): clean-up and roles (as notebook 11), facts tables and checks (as notebook 12), union
ENT = F.reapply_roles({w: F.clean(o) for w, o in ENT0.items()}, TEXTS)
ROLES_PRIV = F.roles_release(ENT, public=False)
ROLES_PRIV.to_parquet(OUT / "organism_roles_private.parquet", index=False)
F.roles_release(ENT, public=True).to_parquet(OUT / "organism_roles_public.parquet", index=False)
print(f"organism items {len(ROLES_PRIV):,} | kept as findings {ROLES_PRIV.included.mean():.1%} | "
      f"relabelled by the code checks {ROLES_PRIV.relabelled.notna().sum():,}")
display(ROLES_PRIV.groupby(["field", "role"]).size().unstack(fill_value=0))

T = X.tables(ANS, SX)
for k, d_ in T.items():
    d_.to_parquet(OUT / f"facts_{k}_private.parquet", index=False)
for k, d_ in X.public_tables(T).items():
    d_.to_parquet(OUT / f"facts_{k}_public.parquet", index=False)
CHK = X.checks(T); CHK.to_csv(OUT / "facts_checks.csv", index=False); display(CHK)
GP = X.grounding(T["prevalence"], dict(zip(SX.oa_id, SX.oa_title.fillna("") + "\n" + SX.abstract.fillna("") + "\n" + SX.full_text.fillna(""))))
f_ = GP[GP.setting.eq("field") & GP.n_tested.notna() & GP.n_positive.notna()]
print(f"field prevalence records with both numbers: {len(f_):,} | both written in the text: {f_.grounded.mean():.1%}")

CC = X.cross_check(T, ENT)
ENT_U, ADDED = F.union_pathogens(ENT, CC)
ADDED.to_csv(OUT / "union_added.csv", index=False)
print(f"union: {len(ADDED):,} pathogens from field prevalence added to {ADDED.oa_id.nunique() if len(ADDED) else 0:,} papers")

# %%
# 8 · Records + names step (as notebook 07 cells 7-8c; your earlier decisions in curated_additions_local_v8.csv apply)
lex = TX.load_or_build(PRE / "lexicon" / "taxa_lexicon.parquet", "/content/ncbi_taxdump")
resolver = TX.Resolver(lex, additions=[ADD_LOCAL] if ADD_LOCAL.exists() else None)
RS = recs[recs.oa_id.isin(set(ENT_U))]
PRIV = OUT / f"entities_{TAG}_private.jsonl"
n = E.write_records(RS, ENT_U, resolver, PRIV, ENT_VERSION, TX.LEXICON_VERSION)
records_ = [json.loads(l) for l in open(PRIV)]
unres, src = E.names_from_records(records_, RS)
ncbi = L.ncbi_names(unres["cleaned"], api_key=KEYS.get("NCBI_API_KEY"))
gbif = L.gbif_names(unres["cleaned"])                 # 2nd authority (GBIF Backbone, free) for names NCBI lacks
queue = E.curation_queue(unres, ncbi, gbif)
# 3rd authority, free and often the right one: the paper's own definition ("Awat tick nairovirus (ATNV)") and the
# genus spelled out elsewhere ("B. burgdorferi" -> "Borrelia burgdorferi"), plus what an earlier review already decided
queue = AB.add_papers(queue, src)
LEXF = PRE / "lexicon" / "abbreviations_reviewed.csv"
if LEXF.exists():
    queue = AB.apply_lexicon(queue, pd.read_csv(LEXF, dtype=str).fillna(""))
queue = AB.expansions(queue, TEXTS)
print("names settled from the papers' own definitions:", int(queue.source.eq("paper_definition").sum()),
      "| from an earlier review:", int(queue.source.eq("reviewed_lexicon").sum()))
ctx = E.name_contexts(unres, src, RS)                # LLM suggestion per open name (title as context), as notebook 07;
todo = ctx.merge(queue[queue["decision"] == ""][["facet", "found_as"]], on=["facet", "found_as"])   # accepted only
if len(todo):                                        # if the lexicon or NCBI confirms it
    llmn = LL.extract(todo, E.NAMES_PROMPT, E.names_message, E.names_validate, E.NAMES_VERSION,
                      cache_dir=LLM_CACHE, providers=("gpt_6_luna",), batch=10)["gpt_6_luna"]
    queue = E.add_llm_suggestions(queue, ctx, llmn, resolver, lambda ns: L.ncbi_names(ns, api_key=KEYS.get("NCBI_API_KEY")),
                                    gbif_fn=L.gbif_names)
QUEUE = OUT / "names_to_review_fulltext.xlsx"
queue = E.save_review_queue(queue, QUEUE)   # keeps what you typed; ok = y validates the proposal, ok = a name uses it
queue = E.verify_edits(queue, lambda ns: L.ncbi_names(ns, api_key=KEYS.get("NCBI_API_KEY")), L.gbif_names)
queue = E.save_review_queue(queue, QUEUE)   # writes back the taxid / note for the names you typed
AB.lexicon(queue).to_csv(LEXF, index=False)          # reusable: the same abbreviation is never asked twice
# curated names that are not names (a sentence, a title, a sequence record, an authority): cleaned or set aside
if ADD_LOCAL.exists():
    _loc = pd.read_csv(ADD_LOCAL, dtype=str).fillna("")
    _nrep = E.name_audit(_loc)               # report only: a curated name is never rewritten without being read
    if len(_nrep):
        _nrep.to_csv(OUT / "curated_name_audit.csv", index=False)
        print(f"curated names worth a look: {len(_nrep)} "
              f"({int(_nrep.suggested.ne('').sum())} with extra words, {int(_nrep.suggested.eq('').sum())} that read "
              f"like a sentence) -> curated_name_audit.csv")
        display(_nrep.head(15))
# spellings of one organism: plural, case, ae/oe, a typo, an older name. Reported for review; nothing is applied.
if ADD_LOCAL.exists():
    import gtra.name_normalize as NN
    _cl = NN.clusters(_loc)
    if len(_cl):
        _titles = dict(zip(RS["oa_id"].map(G.short_id), RS["oa_title"].fillna("")))
        _cl = NN.with_context(_cl, _loc, _titles)
        _mix = _cl[_cl.variant != "surface"]
        _j = NN.judge(_cl[_cl.cluster.isin(_mix.cluster)], cache_dir=LLM_CACHE) if len(_mix) \
            else pd.DataFrame(columns=["cluster", "names", "variant", "terms", "titles", "same_organism", "canonical",
                                       "accepted_name", "level", "paper_specific", "why"])
    if len(_cl) and len(_j):
        _j = NN.check_accepted(_j, lambda ns: L.ncbi_names(ns, api_key=KEYS.get("NCBI_API_KEY")), L.gbif_names)
    _short = NN.short_names(_loc)
    if len(_short):
        _short.to_csv(OUT / "curated_names_too_short.csv", index=False)
        print(f"curated names with nothing left to compare ('R.', '10', 'novel'): {len(_short)} -> curated_names_too_short.csv")
    _nn = NN.review_sheet(_j, _cl, OUT / "name_variants_to_review.xlsx") if len(_cl) else None
    if _nn is not None:
        print("variant clusters: " + " | ".join(f"{k}: {v}" for k, v in
              _cl.groupby("variant").cluster.nunique().items()))
        display(_nn[_nn.variant != "surface"][["cluster", "variant", "name", "same_organism", "canonical",
                                               "paper_specific", "why"]].head(20))

# codes curated before scoping existed: tie each to the papers it was read in (<= 3 papers), list the rest for review
if ADD_LOCAL.exists():
    _loc2, _amb = AB.scope_codes(_loc, AB.papers_written(records_))  # the records, not the curation layers
    _n = int(_loc2.papers.ne("").sum()) - int(_loc.get("papers", pd.Series("", index=_loc.index)).fillna("").ne("").sum())
    if _n:
        _loc2.to_csv(ADD_LOCAL, index=False)
    print(f"codes tied to their own papers in this pass: {_n} | left ambiguous: {len(_amb)}")
    if len(_amb):
        _amb.to_csv(OUT / "codes_to_scope.xlsx".replace(".xlsx", ".csv"), index=False)
        display(_amb[["term", "facet", "name", "papers_found", "why"]].head(25))
_add_all = TX.load_additions([ADD_LOCAL] if ADD_LOCAL.exists() else None)
print(f"curated names: {len(_add_all):,} | tied to their own papers: "
      f"{int(_add_all.get('papers', pd.Series(dtype=str)).fillna('').ne('').sum()):,} | "
      f"codes still applied to every paper: {len(TX.unscoped_codes(_add_all)):,}")
E.apply_curation(pd.read_excel(QUEUE).fillna(""), ADD_LOCAL)
resolver = TX.Resolver(lex, additions=[ADD_LOCAL])
n = E.write_records(RS, ENT_U, resolver, PRIV, ENT_VERSION, TX.LEXICON_VERSION)
print(f"{n:,} records | names not known to any list: {len(unres):,} | accepted automatically: {int((queue['auto_accept'] & queue['source'].eq('ncbi_online')).sum()):,} by NCBI, {int((queue['auto_accept'] & queue['source'].eq('gbif')).sum()):,} by GBIF, {int(queue.get('verified_by', pd.Series(dtype=str)).eq('gbif').sum()):,} LLM corrections confirmed by GBIF | "
      f"left for you in {QUEUE.name}: {int((queue['decision'] == '').sum()):,} (edit, then rerun this cell and 9)")
print(f"names you typed in the ok column: {int(queue.note.fillna('').str.contains('typed by you').sum()):,} "
      f"| with a taxid from NCBI / GBIF: {int(queue.get('edit_taxid', pd.Series(dtype=str)).fillna('').ne('').sum()):,} "
      f"| rows needing another look (disease name, wrong facet, authority disagrees): "
      f"{int(queue.note.fillna('').str.contains('disease or a sign|does not start with a tick genus|calls it').sum()):,}")

# %%
# 9 · Dataset layers (same builder as notebook 07). Public = no text from the papers.
records_ = [json.loads(l) for l in open(PRIV)]
v3 = [D.to_v3(j) for j in records_]
income = D.wb_income_groups(PRE / "reference" / "wb_income_groups.csv")
B = D.build_long(v3, public=True)
REFS = D.build_reference(B, dump_dir="/content/ncbi_taxdump", income=income, additions=[ADD_LOCAL])
A = D.build_papers(v3, biblio=RS, ref_taxa=REFS["ref_taxa"], income=income)
REL = OUT / f"release_{TAG}"
D.write_release(REL / "public", A, B, REFS, v3, public=True, tag=TAG)
D.write_release(REL / "private", A, D.build_long(v3, public=False), REFS, v3, public=False, tag=TAG)
print(f"papers {A.shape} | " + " | ".join(f"{k} {len(v):,}" for k, v in B.items()))

# %%
# 9b · Occurrence records (as notebook 14): table, checks against the text, names expanded and resolved to NCBI taxa
#      with the resolver of cell 8, Darwin Core (field studies only; reviews, non-ticks and unidentified set aside)
XTEXT = dict(zip(SX.oa_id, SX.oa_title.fillna("") + "\n" + SX.abstract.fillna("") + "\n" + SX.kw_author.fillna("") + "\n"
                 + SX.full_text.fillna("")))
OCC = O.table(OANS, SX)
OCC = O.checks(OCC, XTEXT, dict(zip(SX.oa_id, SX.oa_year)))
OCC["review_paper"] = OCC.oa_id.isin({w for w, o in ENT.items() if F.is_review(o)})
KNOWN = {w: F._items(o, "tick_mentions") for w, o in ENT.items()}
GB = O.GbifNames(OUT / "gbif_names_cache.json")      # 2nd name authority (GBIF Backbone, free) for species NCBI lacks
OCC = O.scientific_names(OCC, XTEXT, resolver=resolver, known=KNOWN, gbif=GB)
# names the code cannot settle (ambiguous abbreviation, misspelling, species NCBI / GBIF lack): the LLM chooses among
# the closest valid names, or gives one it is sure of; kept only if NCBI / GBIF confirm it (10 names per call)
# for each, the closest valid tick species in NCBI + GBIF are listed; the LLM picks one from the paper's context
NQ, NDEC = O.name_queue(OCC, XTEXT, SX, KNOWN, resolver=resolver, gbif=GB), None
if len(NQ):
    NA = LL.extract(NQ, O.OCC_NAMES_PROMPT, O.occ_names_message, O.occ_names_validate, O.OCC_NAMES_VERSION,
                    cache_dir=LLM_CACHE, providers=("gpt_6_luna",), batch=10)["gpt_6_luna"]
    OCC, NDEC = O.apply_llm_names(OCC, NQ, NA, resolver, O._pool(OCC, KNOWN), gbif=GB)
    NDEC.to_csv(OUT / "occurrence_names_llm_decisions.csv", index=False)
    print(f"names left by the code: {len(NQ)} | LLM suggestion confirmed by NCBI / GBIF: {int(NDEC.accepted.sum())} | "
          f"still unmatched: {int((~NDEC.accepted).sum())}")
    display(NDEC.sort_values("accepted").head(25))
# your decisions (kept between reruns), then the final rule: a name that is not a recognised species -> its genus + remark
NREV = O.names_review_sheet(OCC, NDEC, NQ, OUT / "occurrence_names_to_review.xlsx")
OCC = O.apply_names_review(OCC, NREV, resolver, O._pool(OCC, KNOWN), gbif=GB)
print(f"names to check by hand: {len(NREV)} rows in occurrence_names_to_review.xlsx "
      f"({int(NREV.decision.ne('').sum())} decided) -- edit, then rerun this cell")
print("how names were settled:", OCC[OCC.taxon_group.eq("tick")].name_method.value_counts().to_dict())
# a written name is never reported finer than it can support ("Hyalomma spp." is not a species record)
OCC, LVREP = O.level_audit(OCC, fix=True)
print(f"level lowered to what the name supports: {int(LVREP.records.sum()):,} records")
if len(LVREP):
    display(LVREP.head(20))
    LVREP.to_csv(OUT / "level_audit.csv", index=False)
print("tick records by level:", OCC[OCC.taxon_group.eq("tick")].level.value_counts().to_dict())
OCC.to_parquet(OUT / "occurrences_checked_private.parquet", index=False)
display(O.summary(OCC[~OCC.review_paper]))
FIELD = OCC[~OCC.review_paper]
DWC = O.to_dwc(FIELD, RS, public=True)
DWC.to_csv(OUT / f"occurrence_dwc_{TAG}_public.csv", index=False)
O.to_dwc(FIELD, RS, public=False).to_csv(OUT / f"occurrence_dwc_{TAG}_private.csv", index=False)
print(f"Darwin Core: {len(DWC):,} records from {DWC.occurrenceID.str.split(':').str[1].nunique():,} papers | "
      f"taxon (NCBI {DWC.taxonID.str.startswith('NCBI').mean():.1%}, GBIF {DWC.taxonID.str.startswith('GBIF').mean():.1%}) | coordinates {DWC.decimalLatitude.notna().mean():.1%} | "
      f"eventDate {DWC.eventDate.ne('').mean():.1%} | absences {DWC.occurrenceStatus.eq('absent').sum():,}")
print("names without a taxon (see occurrence_names_to_review.xlsx):",
      FIELD[FIELD.taxon_group.eq("tick") & FIELD.taxonID.eq("")].scientificName.value_counts().head(20).to_dict())

# %%
# 9c · Novelty claims (as notebook 16): table, checks against the sentences, earlier papers of the corpus for
#      "first record" claims (records of this run + abstract mentions of notebook 07)
YEARS_ALL = pd.read_parquet(CANON, columns=["oa_id", "oa_year"]).assign(oa_id=lambda d: d.oa_id.map(G.short_id))
rel07 = sorted((PRE / "entities_full").glob("release_*/public"))[-1]
MEN = C.mentions_from_release(pd.read_parquet(next(rel07.glob("paper_organisms*.parquet"))),
                              pd.read_parquet(next(rel07.glob("paper_places*.parquet"))))
CT = C.checks(C.table(CANS, SC), dict(zip(SC.oa_id, SC.oa_title.fillna("") + "\n" + SC.snippets)))
CT = C.earlier_in_corpus(CT, FIELD, T["prevalence"], dict(zip(YEARS_ALL.oa_id, YEARS_ALL.oa_year)), MEN)
REFS_W = C.references_from_works(pd.read_parquet(Path(f"{ROOT}/data_raw/{RUN}/A_ticks/works.parquet"),
                                                columns=["oa_id", "oa_referenced_works"]))
CT = C.citation_check(CT, REFS_W)                 # do first records cite the earlier corpus papers?
cc = CT[CT.citation_status.ne("not_checked")]
print("first records checked against the corpus:", cc.citation_status.value_counts().to_dict())
if len(cc):
    display(cc[cc.citation_status.isin(["earlier_not_cited", "earlier_cited"])][
        ["oa_id", "oa_year", "organism", "with", "qualifier", "country", "citation_status", "earlier_papers",
         "earlier_cited_records", "earlier_mentions"]].head(25))
CT.to_parquet(OUT / "claims_private.parquet", index=False)
C.public(CT).to_csv(OUT / f"claims_{TAG}_public.csv", index=False)
if len(CT):
    print(f"claims: {len(CT):,} from {CT.oa_id.nunique():,} papers | own {CT.own.mean():.0%} | hedged {CT.hedged.mean():.0%} | "
          f"evidence in the sentences {CT.evidence_in_text.mean():.1%} | own with a citation marker {int(CT.own_suspect.sum())}")
    display(C.summary(CT))
    if "qualifier_category" in CT:
        print("qualifiers by category:", CT.qualifier_category.replace("", "(none)").value_counts().to_dict(),
              "| script:", CT.qualifier_script.replace("", "(none)").value_counts().to_dict())
        oth = CT[CT.qualifier_category.eq("other")].qualifier.str.lower().str.slice(0, 40).value_counts()
        print(f"most frequent 'other' qualifiers (short phrases; {len(oth)} distinct):", oth.head(40).to_dict())
    fr = CT[CT.type.eq("first_record") & CT.own & CT.country.ne("")]
    print("own first records per publication decade (tick / pathogen):")
    display(fr.assign(decade=(fr.oa_year // 10 * 10)).groupby(["decade", "organism_kind"]).size().unstack(fill_value=0))

# %%
# 9d · Host–tick–pathogen network (as notebook 15) from the facts tables (cell 7) and the occurrences (cell 9b)
NET_OUT = OUT / "network";  NET_OUT.mkdir(parents=True, exist_ok=True)
KNOWN_N = {w: [N.pathogen_name(k[0].upper() + k[1:]) for k in list(F._items(o, "tick_mentions"))
               + list(F._items(o, "pathogens")) if k] for w, o in ENT.items()}
NET = N.edges(T, FIELD, resolver=resolver, known=KNOWN_N)
NET = N.evidence_levels(NET, XTEXT)          # detection is not transmission: level 1-5 per pathogen-tick record
NET.to_parquet(NET_OUT / "network_links_private.parquet", index=False)
N.public(NET).to_csv(NET_OUT / "network_links_public.csv", index=False)
NS = N.summary(NET); NS.to_csv(NET_OUT / "network_summary.csv", index=False)
HG, TG, NP = N.host_gaps(NET), N.tick_gaps(NET, FIELD), N.negative_pairs(NET)
HG.to_csv(NET_OUT / "gaps_hosts.csv", index=False); TG.to_csv(NET_OUT / "gaps_ticks.csv", index=False)
NP.to_csv(NET_OUT / "gaps_always_negative.csv", index=False)
N.nodes(NET).to_csv(NET_OUT / "network_nodes.csv", index=False); N.graph_edges(NS).to_csv(NET_OUT / "network_edges.csv", index=False)
print("links by kind:", NET.kind.value_counts().to_dict(), "| pathogen -> tick -> host basis:",
      NET[NET.kind.eq("pathogen_tick_host")].basis.value_counts().to_dict())
_pt = NET[NET.kind.isin(["pathogen_tick", "pathogen_tick_experiment"])]
print("evidence level of pathogen-in-tick records:", _pt.evidence_label.value_counts().to_dict())
_ls = NS[NS.kind.eq("pathogen_tick")]
print(f"pathogen-tick links: {len(_ls):,} | with vector evidence (level 4-5): {int((_ls.evidence_level >= 4).sum()):,} | "
      f"found only (level 1-3): {int(_ls.evidence_level.between(1, 3).sum()):,} | never positive: {int((_ls.evidence_level == 0).sum()):,}")
print("write 'found in' for levels 1-3 and 'vector' only for levels 4-5")
_ev_f = NET_OUT / "evidence_levels_check.xlsx"          # 60 random level 4-5 records with their sentence (private)
_EV = N.evidence_check_sheet(NET)
if _ev_f.exists():                                       # answers already typed are kept
    _old = pd.read_excel(_ev_f, dtype=str).fillna("").set_index(["oa_id", "pathogen", "tick"])[["ok", "note"]].to_dict("index")
    for i, r in _EV.iterrows():
        k = _old.get((r.oa_id, r.pathogen, r.tick))
        if k: _EV.loc[i, ["ok", "note"]] = [k["ok"], k["note"]]
    _keep = pd.read_excel(_ev_f, dtype=str).fillna("")
    _EV = pd.concat([_EV, _keep[~_keep.set_index(["oa_id", "pathogen", "tick"]).index.isin(_EV.set_index(["oa_id", "pathogen", "tick"]).index)]])
_EV.to_excel(_ev_f, index=False)
print(f"check sheet: {_ev_f.name} | {len(_EV)} level 4-5 records | answered {int(_EV.ok.ne('').sum())} "
      f"| precision of levels 4-5 so far: {(_EV.ok.str.lower().eq('y').sum() / max(_EV.ok.ne('').sum(), 1)):.2f}")
for k in ("tick_host", "pathogen_tick", "pathogen_tick_host", "pathogen_host"):
    print(f"\n{k}: most documented links")
    display(NS[NS.kind.eq(k)].head(8)[["pathogen", "tick", "host_group", "papers", "records", "n_positive", "n_tested",
                                       "prevalence_pct", "n_infested", "n_examined", "countries"]])
print("hosts rarely / never screened:"); display(HG.head(15))
print("ticks never tested:"); display(TG[TG.status.eq("never tested")].head(15))

# %%
# 9e · Research gaps (as notebook 19), reporting checklist, clinical cases (as notebook 20), co-infections
GT = GPS.checks(GPS.table(GANS, SG), dict(zip(SG.oa_id, SG.oa_title.fillna("") + "\n" + SG.snippets)))
EQP = PRE / "funding_equity" / "equity_per_paper.parquet"
if EQP.exists():
    SCN = dict(pd.read_parquet(EQP, columns=["oa_id", "study_countries"]).values)
    GT["country_paper"] = GT.oa_id.map(SCN).fillna(""); GT["country_any"] = GT.country.where(GT.country.ne(""), GT.country_paper)
GT.to_parquet(OUT / "gaps_private.parquet", index=False); GPS.public(GT).to_csv(OUT / f"gaps_{TAG}_public.csv", index=False)
if len(GT):
    print(f"gaps: {len(GT):,} items from {GT.oa_id.nunique():,} papers | evidence in the text {GT.evidence_in_text.mean():.1%} | "
          f"summary copied {GT.summary_copied.mean():.1%} | open gaps {GT.status.eq('open').sum():,}")
    display(pd.crosstab(GT.topic, GT.kind, margins=True).sort_values("All", ascending=False).head(14))
RULES_P = OUT_E / "fulltext_facts" / "facts_rules.parquet"      # notebook 12 scans every paper of the store
SEQP = PRE / "sequences_resistance" / "sequences_per_paper.parquet"
SQ = pd.read_parquet(SEQP) if SEQP.exists() else pd.DataFrame(columns=["oa_id", "n_own"])
fl = sorted((PRE / "funding_equity").glob("statement_flags*.parquet"))
ETH = set(pd.read_parquet(fl[-1]).query("ethics_approval").oa_id) if fl else set()
seqd = set(T["lab_work"].oa_id[T["lab_work"].step.eq("sequencing")]) | set(SQ.oa_id[SQ.n_own.gt(0)])
RL = pd.read_parquet(RULES_P) if RULES_P.exists() else pd.DataFrame()
coords = set(RL.work_id[RL.n_coordinates.gt(0)]) if "n_coordinates" in RL else set()
CLST = X.checklist(T["sampling"], coords, seqd, set(SQ.oa_id[SQ.n_own.gt(0)]), ETH)
CLST.to_parquet(OUT / "reporting_checklist.parquet", index=False)
if len(CLST):
    print(f"checklist: {len(CLST):,} papers | field studies {int(CLST.field_study.sum()):,} | mean score {CLST.score.mean():.2f}")
    display(pd.DataFrame({c: [CLST[c].dropna().astype(bool).mean(), CLST[c].notna().sum()] for c in X.CHECKLIST},
                         index=["met", "applicable"]).T.round(3).sort_values("met"))
KT = CL.checks(CL.table(KANS, SK), dict(zip(SK.oa_id, SK.oa_title.fillna("") + "\n" + SK.abstract.fillna("") + "\n" + SK.full_text)))
KT.to_parquet(OUT / "clinical_private.parquet", index=False); CL.public(KT).to_csv(OUT / f"clinical_{TAG}_public.csv", index=False)
if len(KT):
    print(f"clinical: {len(KT):,} records, {int(KT.n_patients.sum()):,} patients from {KT.oa_id.nunique():,} papers | deaths "
          f"{int(pd.to_numeric(KT.n_died, errors='coerce').fillna(0).sum()):,} | imported "
          f"{int((KT.home_country.ne('') & KT.home_country.ne(KT.country)).sum()):,} | conditions {KT.condition.value_counts().to_dict()}")
    display(CL.summary(KT).head(15))
    nd = pd.to_numeric(KT.n_died, errors="coerce").fillna(0)
    surv = KT.design.eq("clinical_survey") if "design" in KT else pd.Series(False, index=KT.index)
    print(f"deaths: case reports / series {int(nd[~surv].sum()):,} | clinical surveys (sick animals sampled) {int(nd[surv].sum()):,} | "
          f"records with more deaths than patients: {int(KT.get('died_le_patients', pd.Series(dtype=object)).eq(False).sum())}")
    big = KT.assign(n_died=nd)[nd.ge(10)].sort_values("n_died", ascending=False)
    if len(big):
        print("records with 10+ deaths (check them in the paper):")
        display(big[[c for c in ("oa_id", "design", "patient", "condition", "pathogen", "n_patients", "n_died", "country",
                                 "died_le_patients") if c in big]].head(15))
LVF = X.lab_vs_field(T, ENT)                     # where the lab work was done vs where the ticks were collected
LVF.to_parquet(OUT / "lab_vs_field.parquet", index=False)
print(f"papers saying where lab work was done: {len(LVF):,} | a research step abroad: {int(LVF.research_abroad.sum()):,} | "
      f"only a commercial service abroad: {int((LVF.outsourced_abroad & ~LVF.research_abroad).sum()):,}")
RF = T.get("risk_factors", pd.DataFrame())
print(f"risk factors: {len(RF):,} from {RF.oa_id.nunique() if len(RF) else 0:,} papers"
      + (f" | adjusted {int(RF.adjusted.sum()):,} | measures {RF.measure.value_counts().to_dict()}" if len(RF) else ""))
if len(RF) and "measure_detail" in RF:
    print("measures in detail ('other' read from the numbers and the evidence):", RF.measure_detail.value_counts().to_dict())
SPL = T["sampling"]
if "env_habitats" in SPL:
    print("habitats (papers):", SPL.env_habitats.fillna("").str.split("; ").explode().loc[lambda x: x.ne("")].value_counts().head(8).to_dict(),
          "| climate data used:", f"{SPL.env_climate_data_used.fillna(False).astype(bool).mean():.0%}")
K = T.get("coinfections", pd.DataFrame())
print(f"co-infections: {len(K):,} records from {K.oa_id.nunique() if len(K) else 0:,} papers")

# %%
# 10 · Checks: full text vs the abstract dataset of notebook 07, on the same papers
pct = lambda s: f"{100 * s.mean():.1f} %"
ABS = pd.read_parquet(sorted((PRE / "entities_full").glob("release_*/public/papers*.parquet"))[-1])
ABS = ABS[ABS.rec_oa_id.isin(set(A.rec_oa_id))]
rows = []
for name, col in (("tick species", lambda x: x.tick_n_species > 0), ("pathogen named", lambda x: x.path_n > 0),
                  ("host group", lambda x: x.host_groups != ""), ("country", lambda x: x.geo_n_countries > 0),
                  ("study years", lambda x: x.time_start.notna()), ("drivers", lambda x: x.drv_n > 0),
                  ("control", lambda x: x.ctrl_any)):
    rows.append({"field": name, "abstract (07)": pct(col(ABS)), "full text (13)": pct(col(A))})
display(pd.DataFrame(rows).set_index("field"))
print("study design:", A["study_design"].value_counts(normalize=True).round(3).head(8).to_dict())
org = B["paper_organisms"]
print("names not confirmed (kept as written):", f"{(~org['org_confirmed']).sum():,} of {len(org):,}")
print("top pathogens:", org[org.org_type == "pathogen"]["org_name"].value_counts().head(15).to_dict())
