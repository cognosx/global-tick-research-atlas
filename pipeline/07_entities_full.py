# Auto-generated mirror of notebooks/01_corpus/07_entities_full.ipynb

# <a href="https://colab.research.google.com/github/cognosx/global-tick-research-atlas/blob/main/notebooks/01_corpus/07_entities_full.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

# # 07 · Entity extraction on the full corpus (≈ 33,259 included papers)
#
# Same method as the pilot (notebook 06, prompt **v11**), without the layer comparison and the coding sheet.
#
# | Step | Cell | Time (rough) | Cost |
# |---|---|---|---|
# | Corpus + author keywords | 3–4 | 30–90 min the first time (PubMed / Europe PMC, cached) | free |
# | Name list (lexicon) | 5 | 1 min | free |
# | **LLM extraction** | 6 | many hours, in chunks; resumes after a disconnect | **paid** — cell 6a estimates it first |
# | Records, first pass | 7 | 30–60 min | free |
# | Names step + decisions | 8, 8b | minutes | small |
# | Records, final pass (with your name decisions) | 8c | 30–60 min | free |
# | Dataset layers | 9 | minutes | free |
# | Checks | 10 | seconds | free |
#
# **Resuming.** Every LLM answer is saved on Drive as it arrives (same cache as the pilot, so the 299 pilot papers are not
# asked again). After a disconnect: rerun cells 1–5, then cell 6 — it continues where it stopped.
#
# **Order.** *Run all* works from top to bottom: 1 → 6 (with `RUN_LLM = False` it only loads the saved answers) → 7 → 8
# → 8b → 8c → 9 → 10. The first time, run 6a and then 6 with `RUN_LLM = True`.
# **Reviewing names later:** edit the decisions in `names_to_review_full.xlsx`, then rerun 8b → 8c → 9 → 10 (no LLM cost).

# 1 · Setup
from google.colab import drive, userdata
drive.mount('/content/drive')
!pip -q install openai pandas pyarrow openpyxl xlsxwriter requests rapidfuzz pycountry country_converter
import os, sys, glob, json, importlib
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra pull -q
sys.path.insert(0, '/content/gtra/src')
from gtra.secrets import load_keys
KEYS = load_keys()      # accepts your secret names (e.g. NCBI_KEY, OPENALEX_KEY)
import numpy as np, pandas as pd
from pathlib import Path
import gtra.entities as E, gtra.taxa_lexicon as TX, gtra.lookups as L, gtra.doc_types as T, gtra.abstract_enrich as A, gtra.llm_label as LL
import gtra.screen_llm as G, gtra.rescreen as R, gtra.validation as V, gtra.record_kind as RK, gtra.grobid as GB
import gtra.dataset as D
for mod in (G, L, E, TX, T, A, LL, R, V, RK, GB, D): importlib.reload(mod)   # new code after every pull
pd.set_option('display.max_columns', None); pd.set_option('display.max_colwidth', 100)

# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"   # <-- yours
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
CANON  = PRE / "dedupe/works_canonical.parquet"
OUT_A  = PRE / "abstracts"
SCREEN = PRE / "screening"
OUT_E  = PRE / "entities_pilot"                        # pilot folder: shared LLM cache + your name decisions
OUT_F  = PRE / "entities_full";  OUT_F.mkdir(parents=True, exist_ok=True)
LLM_CACHE = OUT_E / "llm_cache"                        # same cache as the pilot -> the 299 pilot papers are reused
ADD_LOCAL = PRE / "lexicon" / "curated_additions_local_v8.csv"
TAG = "v11"                                            # prompt version used everywhere below
L.LOOKUP_DIR = PRE / "lookups"
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
G.PRIMARY, G.TIEBREAK = ["gpt_6_luna", "deepseek"], "gpt_6_luna"
print(OUT_F)

# 3 · The frozen v1.0 corpus (all included papers): FINAL decisions (03c + 03b + your decisions) + enriched abstracts
scr = pd.read_parquet(SCREEN / R.FINAL_NAME)
assert R.check_final(scr, SCREEN).empty, "final table is not up to date: run 03b cells 7 and 7b"
scr["oa_id"] = scr["oa_id"].map(G.short_id)
w = pd.read_parquet(CANON, columns=["oa_id", "oa_title", "oa_abstract", "oa_pmid", "oa_doi", "oa_language", "oa_year"])
w["oa_id"] = w["oa_id"].map(G.short_id)
ab = pd.read_parquet(OUT_A / "abstracts_enriched.parquet", columns=["oa_id", "abstract"])
d = scr[["oa_id", "gtra_class", "gtra_include", "count_as_study"]].merge(w, on="oa_id", how="left").merge(ab, on="oa_id", how="left")
d["abstract"] = d["abstract"].fillna(d["oa_abstract"]).fillna("")
d = d[d["gtra_include"].fillna(False).astype(bool)]
print(f"{len(d):,} included records | studies {d['count_as_study'].sum():,} | with abstract {(d['abstract'].str.len() >= 100).mean():.1%}")
recs = d.reset_index(drop=True).copy()
recs["record_no"] = range(1, len(recs) + 1)
recs["pmid"] = recs["oa_pmid"].map(L.norm_pmid).fillna("")
print(f"{len(recs):,} papers to extract | with PMID {(recs['pmid'] != '').sum():,} | "
      f"title only {(recs['abstract'].str.len() < 100).sum():,}")

# 4 · Author keywords (PubMed for papers with a PMID, Europe PMC for the others with a DOI). Cached in lookups/,
#     so a second run is fast. MeSH is fetched but NOT used (E.USE_MESH = False).
KW = OUT_F / "keywords.parquet"
if KW.exists():
    kw = pd.read_parquet(KW)
else:
    pmt = L.pubmed_terms(recs.loc[recs["pmid"] != "", "pmid"], api_key=KEYS.get("NCBI_API_KEY"))
    nodoi = recs.loc[(recs["pmid"] == "") & recs["oa_doi"].fillna("").ne(""), "oa_doi"].map(L.norm_doi)
    ept = L.europepmc_terms(nodoi).reindex(columns=["doi", "ep_keywords", "ep_mesh"])
    pmt = pmt.reindex(columns=["pmid", "pm_mesh", "pm_keywords", "pm_chemicals"])
    kw = recs[["oa_id", "pmid", "oa_doi"]].merge(pmt, on="pmid", how="left").assign(_doi=recs["oa_doi"].map(L.norm_doi))
    kw = kw.merge(ept.rename(columns={"doi": "_doi"}), on="_doi", how="left").drop(columns="_doi")
    kw["kw_author"] = kw["pm_keywords"].fillna("").where(kw["pm_keywords"].fillna("") != "", kw["ep_keywords"].fillna(""))
    kw["kw_mesh"] = kw["pm_mesh"].fillna("").where(kw["pm_mesh"].fillna("") != "", kw["ep_mesh"].fillna(""))
    kw = kw[["oa_id", "kw_author", "kw_mesh"]]
    kw.to_parquet(KW, index=False)
recs = recs.drop(columns=["kw_author", "kw_mesh"], errors="ignore").merge(kw, on="oa_id", how="left")
recs[["kw_author", "kw_mesh"]] = recs[["kw_author", "kw_mesh"]].fillna("")
print(f"author keywords: {(recs['kw_author'] != '').sum():,} of {len(recs):,} papers")

# 5 · Name list (lexicon from NCBI Taxonomy, saved on Drive) + resolver with the repo list and your decisions
LEX = PRE / "lexicon" / "taxa_lexicon.parquet"
lex = TX.load_or_build(LEX, "/content/ncbi_taxdump")
resolver = TX.Resolver(lex, additions=[ADD_LOCAL])
print(f"{len(lex):,} names | lexicon {TX.LEXICON_VERSION}")

# 6a · Estimate before paying: papers still to ask, tokens (≈ 4 characters per token) and the cost at YOUR prices.
PRICE_IN, PRICE_OUT = None, None        # <-- $ per 1M input / output tokens for gpt-6-luna (your OpenAI pricing page)
BATCH = 3                               # as in the pilot (quality checked at 3 papers per call)
done = LL.cached_answers(recs, E.ENTITY_VERSION_V11, LLM_CACHE)["gpt_6_luna"]
todo = recs[~recs["oa_id"].map(G.short_id).isin(done)]
n_calls = -(-len(todo) // BATCH)
probe = [E.llm_message_v3(todo.iloc[i:i + BATCH].to_dict("records")) for i in range(0, min(len(todo), 600), BATCH)]
per_call = len(E.ENTITY_PROMPT_V11) + (sum(map(len, probe)) / max(1, len(probe)))
tok_in, tok_out = n_calls * per_call / 4, len(todo) * 2700 * 1.3 / 4     # pilot: ~2,700 characters of answer per paper
print(f"already answered: {len(done):,} | to ask: {len(todo):,} papers in {n_calls:,} calls")
print(f"≈ {tok_in / 1e6:,.1f} M input tokens + {tok_out / 1e6:,.1f} M output tokens")
print(f"≈ {n_calls * 25 / LL.WORKERS / 3600:,.0f} h at ~25 s per call with {LL.WORKERS} calls in parallel (LL.WORKERS)")
if PRICE_IN and PRICE_OUT:
    print(f"≈ ${tok_in / 1e6 * PRICE_IN + tok_out / 1e6 * PRICE_OUT:,.0f} (before any prompt-caching discount)")
else:
    print("set PRICE_IN / PRICE_OUT above to see the cost")

# 6 · LLM extraction, prompt v11, in chunks. Safe to stop and rerun: every answer is saved as it arrives.
RUN_LLM = True                         # <-- set True after reading the estimate in 6a
CHUNK = 1500
LL.WORKERS = 10                       # more calls in parallel = faster, if your OpenAI rate limit allows
if RUN_LLM:
    import time
    t0 = time.time()
    for s in range(0, len(recs), CHUNK):
        LL.extract(recs.iloc[s:s + CHUNK], E.ENTITY_PROMPT_V11, E.llm_message_v3, E.llm_validate_v11,
                   E.ENTITY_VERSION_V11, cache_dir=LLM_CACHE, providers=("gpt_6_luna",), batch=BATCH)
        print(f"  {min(s + CHUNK, len(recs)):,} / {len(recs):,} papers | {(time.time() - t0) / 60:,.0f} min")
llm = LL.cached_answers(recs, E.ENTITY_VERSION_V11, LLM_CACHE)          # what is saved so far (no API call)
print(f"LLM answers available: {len(llm['gpt_6_luna']):,} of {len(recs):,}")

# 7 · Records, first pass (gtra-entities JSON, private = with evidence quotes) for every paper with an LLM answer.
#     Needed by the names step (8), which looks for the names no list knows yet.
PRIV = OUT_F / f"entities_full_{TAG}_private.jsonl"
n = E.write_records(recs, llm["gpt_6_luna"], resolver, PRIV, E.ENTITY_VERSION_V11, TX.LEXICON_VERSION)
print(PRIV, "|", f"{n:,} records (first pass)")

# 8 · Names step on the full corpus: names no list knows, organisms without a kind, hosts without a group.
#     NCBI first, then GBIF for names NCBI lacks (exact match in the right group = accepted automatically), then the LLM (title of one paper as context);
#     an LLM correction is accepted only if the lexicon or NCBI confirms it. Review names_to_review_full.xlsx.
records = [json.loads(l) for l in open(PRIV)]
unres, src = E.names_from_records(records, recs)
ncbi = L.ncbi_names(unres["cleaned"], api_key=KEYS.get("NCBI_API_KEY"))
gbif = L.gbif_names(unres["cleaned"])                 # 2nd authority (GBIF Backbone, free) for names NCBI lacks
queue = E.curation_queue(unres, ncbi, gbif)
ctx = E.name_contexts(unres, src, recs)
todo = ctx.merge(queue[queue["decision"] == ""][["facet", "found_as"]], on=["facet", "found_as"])
if len(todo):
    llmn = LL.extract(todo, E.NAMES_PROMPT, E.names_message, E.names_validate, E.NAMES_VERSION,
                      cache_dir=LLM_CACHE, providers=("gpt_6_luna",), batch=10)["gpt_6_luna"]
    queue = E.add_llm_suggestions(queue, ctx, llmn, resolver, lambda ns: L.ncbi_names(ns, api_key=KEYS.get("NCBI_API_KEY")),
                                    gbif_fn=L.gbif_names)
QUEUE = OUT_F / "names_to_review_full.xlsx"
if QUEUE.exists():        # keep the decisions you typed before (Run all must never erase your review)
    old = pd.read_excel(QUEUE).fillna("")
    old = old[old["decision"] != ""].drop_duplicates(["facet", "found_as"], keep="last").set_index(["facet", "found_as"])
    cols = [c for c in ("decision", "edit_name", "edit_facet", "edit_level", "edit_kind", "note") if c in old]
    k = queue.set_index(["facet", "found_as"]).index
    keep = k.isin(old.index) & queue["decision"].eq("").to_numpy()
    queue.loc[keep, cols] = old.loc[k[keep], cols].to_numpy()
    print(f"kept {int(keep.sum())} decisions from your earlier review")
queue.to_excel(QUEUE, index=False)
print(f"{len(unres):,} names | needs: {unres['need'].value_counts().to_dict()} | "
      f"{int((queue['auto_accept'] & queue['source'].eq('ncbi_online')).sum())} accepted by NCBI, {int((queue['auto_accept'] & queue['source'].eq('gbif')).sum())} by GBIF, {int(queue.get('verified_by', pd.Series(dtype=str)).eq('gbif').sum())} LLM corrections confirmed by GBIF | {int((queue['decision'] == '').sum())} left for you")
queue[queue["decision"] == ""].reindex(columns=["facet", "found_as", "need", "suggested_name", "llm_kind", "llm_name", "llm_reason"])

# 8b · Apply the name decisions (the automatic ones from 8 + any you typed in names_to_review_full.xlsx; empty decision
#      = left for later) to your local list, then 8c rebuilds the records with them.
#      To review later: edit the xlsx, then rerun 8b -> 8c -> 9 -> 10 (no LLM cost).
queue = pd.read_excel(QUEUE).fillna("")
E.apply_curation(queue, ADD_LOCAL)
resolver = TX.Resolver(lex, additions=[ADD_LOCAL])
print(f"decisions applied: {(queue['decision'] != '').sum():,} | left for later: {(queue['decision'] == '').sum():,}")

# 8c · Records, final pass: rebuilt with your name decisions (same LLM answers, no cost)
n = E.write_records(recs, llm["gpt_6_luna"], resolver, PRIV, E.ENTITY_VERSION_V11, TX.LEXICON_VERSION)
print(PRIV, "|", f"{n:,} records (with the name decisions)")


# 9 · Dataset layers (data dictionary): papers (wide), long tables, reference tables. Public = no verbatim text.
# !git -C /content/gtra pull -q   (in Colab: fetch the latest code even if cell 1 was not rerun)
for mod in (G, E, TX, LL, D): importlib.reload(mod)
if ADD_LOCAL.exists() and ADD_LOCAL.stat().st_mtime > PRIV.stat().st_mtime:
    raise RuntimeError("Your name decisions (8b) are newer than the records: run cell 8c first, then this cell.")
records = [json.loads(l) for l in open(PRIV)]
v3 = [D.to_v3(j) for j in records]
(PRE / "reference").mkdir(parents=True, exist_ok=True)
income = D.wb_income_groups(PRE / "reference" / "wb_income_groups.csv")
B = D.build_long(v3, public=True)
C = D.build_reference(B, dump_dir="/content/ncbi_taxdump", income=income, additions=[ADD_LOCAL])
A = D.build_papers(v3, biblio=recs, ref_taxa=C["ref_taxa"], income=income)
REL = OUT_F / f"release_{TAG}"
D.write_release(REL / "public", A, B, C, v3, public=True, tag=f"full_{TAG}")
D.write_release(REL / "private", A, D.build_long(v3, public=False), C, v3, public=False, tag=f"full_{TAG}")
print(f"papers {A.shape} | " + " | ".join(f"{k} {len(v):,}" for k, v in B.items()))
print("reference:", {k: len(v) for k, v in C.items()})

# 10 · Checks on the full run (compare with the pilot: same order of magnitude expected)
pct = lambda s: f"{100 * s.mean():.1f} %"
print(f"papers {len(A):,} of {len(recs):,} included ({len(recs) - len(A):,} without an LLM answer yet)")
print("tick named (species/complex):", pct(A["tick_n_species"] > 0), "| genus only:", pct((A["tick_n_species"] == 0) & (A["tick_n_genera"] > 0)),
      "| guessed vector:", pct(A["tick_likely_vector"] != ""))
print("pathogen named:", pct(A["path_n"] > 0), "| any pathogen/microbe:", pct(A["path_any"]), "| host group:", pct(A["host_groups"] != ""), "| country:", pct(A["geo_n_countries"] > 0),
      "| study years:", pct(A["time_start"].notna()), "| drivers:", pct(A["drv_n"] > 0), "| control:", pct(A["ctrl_any"]))
print("\nstudy design:", A["study_design"].value_counts(normalize=True).round(3).to_dict())
print("unclear design among title-only papers:", pct(A.loc[~A["rec_has_abstract"], "study_design"].eq("unclear")))
org = B["paper_organisms"]
print("\nnames not confirmed (kept as written):", f"{(~org['org_confirmed']).sum():,} of {len(org):,}")
print("\ntop tick species:", org[(org.org_type == "tick") & (org.org_role == "studied") & (org.org_level == "species")]
      ["org_name"].value_counts().head(15).to_dict())
print("\ntop countries:", A["geo_countries"].str.split("|").explode().replace("", None).dropna().value_counts().head(15).to_dict())
