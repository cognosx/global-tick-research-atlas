# %% [markdown]
# # 17 · Who pays and who did the science where: funding and "parachute science" (no LLM)
# 
# **Why.** Funding shows who pays for tick research, by region and pathogen, and can be compared with disease burden.
# Authorship joined with *where the study was done* shows whether researchers from the study country take part,
# lead (first / last author), or only appear in the acknowledgements; lab steps abroad and permit statements show
# whether samples left the country and under which rules.
# 
# **Sources, all already on Drive (no LLM, no cost):**
# - OpenAlex harvest: `authorships.parquet` (byline order, countries) and `awards.parquet`, plus the funders of
#   `works_canonical.parquet`; OpenAlex `/funders` for funder countries and alternate names (cached).
# - Study countries: full-text dataset of notebook 13 (Methods) when there is a full text, else the abstract dataset
#   of notebook 07.
# - Lab steps per country: facts tables of notebook 13 (`lab_work`), via `lab_vs_field`.
# - Full text: structured funding (`documents.parquet`), funding / acknowledgement sections (funders by name or
#   acronym, grant numbers, "no funding" statements), and Methods / ethics / acknowledgements for permits, export,
#   Nagoya / benefit-sharing, material transfer agreements, samples sent abroad, local people thanked.
# 
# **Definitions** (per paper; also one row per paper x study country):
# `local_any / local_first / local_last` = an author with an affiliation in a study country (in that position);
# `parachute` = no local author, among papers whose authors all have a known country; `hic_lead_lmic` = first or last
# author only from high-income countries, study in a low / middle-income country, no local lead;
# `research_abroad` = a research lab step in a country where no sampling took place (commercial sequencing is
# reported apart as `outsourced_abroad`); `foreign_funded_only` = all funders based outside the study countries.
# 
# **LLM help (cells 8b-8d; short inputs only: funder names and funding sentences):** funder type, public / private
# and sector for every funder (rules settle the clear cases: "University", "Ministry", "Ltd", "European Commission");
# names still unmatched linked by choosing among OpenAlex candidates (never invented); funders and grant numbers from
# the funding sentences where the rules found none. Every row keeps how it was found (`basis`).
# **Funder registry** (`funder_registry.parquet` / `.xlsx`): one row per funder with its name, acronyms, alternate
# names, country, type, sector, OpenAlex / Crossref / ROR ids, homepage, names as written in the papers, papers, grants
# and years; your corrections in the `review_*` columns are kept from run to run.
# 
# **Outputs** (`funding_equity/`): `equity_per_paper.parquet`, `equity_per_country.parquet`,
# `funding_rows.parquet`, `funding_per_paper.parquet`, `funding_flows.csv` (funder country -> study country),
# summaries, and `equity_funding_review.xlsx` (40 papers) for your check.

# %%
# 1 · Setup
from google.colab import drive, userdata
drive.mount('/content/drive')
!pip -q install openai pandas pyarrow openpyxl requests rapidfuzz pycountry country_converter
import os, sys, json, importlib
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import numpy as np, pandas as pd, requests
from pathlib import Path
import gtra.screen_llm as G, gtra.rescreen as R, gtra.dataset as D, gtra.fulltext_facts as X
import gtra.funding as FU, gtra.equity as Q, gtra.funding_llm as FUL, gtra.llm_label as LL, gtra.regression as RG
import gtra.awards as AWD
for mod in (AWD, G, R, D, X, FU, Q, FUL, LL, RG): importlib.reload(mod)
from gtra.secrets import load_keys
KEYS = load_keys()
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 100)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
RAW    = Path(ROOT) / "data_raw" / RUN / "A_ticks"            # harvest of notebook 01: authorships, awards
CANON  = PRE / "dedupe/works_canonical.parquet"
SCREEN = PRE / "screening"
FT     = PRE / "fulltext_full"                                # notebook 13
PARSED = Path(ROOT) / "fulltext_store" / "parsed"
OUT    = PRE / "funding_equity";  OUT.mkdir(parents=True, exist_ok=True)
LLM_CACHE = PRE / "entities_pilot" / "llm_cache"              # same LLM cache as notebooks 06-16
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
SESSION = requests.Session()
OA_KEY = os.environ.get("OPENALEX_API_KEY", "")                     # optional: a Colab secret of that name
import time
def fetch(url):
    """OpenAlex call with a pause between calls and back-off on 429 / 5xx. None when it keeps failing: failed
    searches are not cached and are asked again next run."""
    url = url + (f"&api_key={OA_KEY}" if OA_KEY else "")
    for k in range(7):
        try:
            r = SESSION.get(url, timeout=60)
        except Exception:
            time.sleep(min(60, 2 ** k)); continue
        if r.status_code == 200:
            time.sleep(0.12)
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(60, 2 ** k)); continue
        return None
    return None
print(RAW, "|", OUT)

# %%
# 3 · Included papers, years, income groups, continents
scr = pd.read_parquet(SCREEN / R.FINAL_NAME); scr["oa_id"] = scr.oa_id.map(G.short_id)
W = pd.read_parquet(CANON, columns=["oa_id", "oa_year", "oa_funders", "oa_funder_ids"])
W["oa_id"] = W.oa_id.map(G.short_id)
IDS = set(scr[scr.gtra_include.fillna(False).astype(bool)].oa_id)
W = W[W.oa_id.isin(IDS)].reset_index(drop=True)
YEARS = dict(zip(W.oa_id, W.oa_year))
INCOME = D.wb_income_groups(PRE / "reference" / "wb_income_groups.csv")
import country_converter as coco
CC = coco.CountryConverter()
def continent(iso3s):
    return dict(zip(iso3s, CC.convert(list(iso3s), src="ISO3", to="continent", not_found="")))
print(f"{len(W):,} included papers | income groups for {len(INCOME)} countries")

# %%
# 4 · Authors: ISO3 countries per author (OpenAlex author countries -> institution countries -> the country named at
#     the end of the raw affiliation), then one row per paper
AU = pd.read_parquet(RAW / "authorships.parquet")
AU = AU[AU.oa_id.map(G.short_id).isin(IDS)]
A = Q.authors(AU)
PA = Q.paper_authors(A)
print(f"authors: {len(A):,} in {A.oa_id.nunique():,} papers | country from: {A.country_source.value_counts(normalize=True).round(3).to_dict()}")
print(f"papers whose authors all have a country: {(PA.n_with_country == PA.n_authors).mean():.1%} | single-author papers: {PA.single_author.mean():.1%}")

# %%
# 5 · Where the study was done: full-text dataset (notebook 13, Methods) when there is a full text, else the abstract
#     dataset (notebook 07); lab steps per country from the facts tables of notebook 13
rel07 = sorted((PRE / "entities_full").glob("release_*/public"))[-1]
P07 = pd.read_parquet(next(rel07.glob("paper_places*.parquet")))
P07 = P07[P07.geo_level.eq("country")]
ft_rel = sorted(FT.glob("release_*/public"))
P13 = pd.read_parquet(next(ft_rel[-1].glob("paper_places*.parquet"))) if ft_rel else P07.iloc[0:0]
P13 = P13[P13.geo_level.eq("country")]
T = {k: pd.read_parquet(FT / f"facts_{k}_private.parquet") for k in ("prevalence", "lab_work")}
ent_like = {G.short_id(w): {"study_countries": sorted(set(g.geo_iso3))} for w, g in P13.groupby("rec_oa_id")}
LAB = X.lab_vs_field(T, ent_like)
field = pd.concat([LAB[["oa_id", "field_countries"]],
                   pd.DataFrame({"oa_id": list(ent_like), "field_countries": ["; ".join(v["study_countries"]) for v in ent_like.values()]})]
                  ).drop_duplicates("oa_id")
SC = Q.study_countries(P07, field)
SC = SC[SC.oa_id.isin(IDS)]
print(f"papers with study countries: {len(SC):,} of {len(IDS):,} ({SC.study_source.value_counts().to_dict()}) | "
      f"with lab steps by country: {len(LAB):,}")

# %%
# 6 · Statements in the full text (rules): permits, export, Nagoya / benefit-sharing, MTA, samples sent, local people thanked
ST_TXT = Q.statement_text_from_store(PARSED / "sections.parquet", IDS)
SFLAGS = Q.statement_flags(ST_TXT)
SFLAGS.to_parquet(OUT / "statement_flags.parquet", index=False)
print(f"full texts read: {len(SFLAGS):,}"); display(SFLAGS.drop(columns="oa_id").mean().round(3).to_frame("share of full texts"))

# %%
# 7 · Who did the science where: per paper and per study country; shares by income group, continent and decade
EQ = Q.per_paper(PA, SC, LAB, SFLAGS, INCOME, YEARS)
cont = continent(sorted({c for s in EQ.study_countries for c in s.split("|")}))
EQ["study_continent"] = EQ.study_countries.map(lambda s: "|".join(sorted({cont.get(c, "") for c in s.split("|")} - {""})))
EQ["decade"] = (EQ.oa_year // 10 * 10).astype("Int64")
EQ.to_parquet(OUT / "equity_per_paper.parquet", index=False)
PC = Q.per_country(PA, SC, INCOME)
PC["continent"] = PC.country.map(continent(sorted(set(PC.country))))
PC.to_parquet(OUT / "equity_per_country.parquet", index=False)
print(f"papers: {len(EQ):,} | local author {EQ.local_any.mean():.1%} | local first {EQ.local_first.mean():.1%} | "
      f"parachute {EQ.parachute.dropna().astype(bool).mean():.1%} (+ {EQ.parachute_unknown.mean():.1%} unknown) | "
      f"high-income lead in a lower-income country {EQ.hic_lead_lmic.mean():.1%}")
print("\nby income group of the study country (poorest one when several):")
S1 = Q.summary(EQ, "study_income"); S1.to_csv(OUT / "equity_by_income.csv"); display(S1)
print("by study country (single-country studies only), income group:")
one = PC[PC.n_study_countries.eq(1) & PC.all_authors_known]
display(one.groupby("income")[["local_any", "local_first", "local_last"]].mean().round(3).assign(papers=one.groupby("income").size()))
print("by continent and decade (single-continent studies):")
S2 = Q.summary(EQ[~EQ.study_continent.str.contains(r"\|")], ["study_continent", "decade"]); S2.to_csv(OUT / "equity_by_continent_decade.csv")
display(S2[["papers", "local_any", "local_first", "local_last", "parachute"]].unstack(0).round(2).tail(4))
print(f"papers on dependent territories (New Caledonia, Réunion, Puerto Rico ...; often coded as the sovereign state, "
      f"left out of the ranking): {EQ.territory.sum():,}")
print("countries studied most often without a local author (single-country studies, all authors known):")
display(one[~one.territory].groupby("country").agg(papers=("oa_id", "size"), local_share=("local_any", "mean")).query("papers >= 20")
        .sort_values("local_share").head(20).round(3))

# %%
# 8 · Funding: OpenAlex (funders + awards), structured funding of the full text, and the funding / acknowledgement text
AW = pd.read_parquet(RAW / "awards.parquet"); AW = AW[AW.oa_id.map(G.short_id).isin(IDS)]
F_OA = FU.from_openalex(W, AW)
docs = pd.read_parquet(PARSED / "documents.parquet", columns=["work_id", "funders"])
F_TXT_SRC = FU.funding_text_from_store(PARSED / "sections.parquet", IDS)
META = FU.FunderMeta(OUT / "funders_meta.json", fetch)
META.lookup(F_OA.funder_id.unique())                                    # names, alternate names, countries
DIC = FU.Dictionary(META.data, F_OA.groupby("funder_id").oa_id.nunique().to_dict())
C2 = Q.iso2_by_paper(A)                                               # author countries: choose between funders sharing a name
# structured funding (JATS) and names found in the text: dictionary (whole name, part before ':', acronym in
# brackets), then the OpenAlex funder search with the authors' countries
F_JATS = FU.link_names(FU.from_documents(docs[docs.work_id.isin(IDS)]), DIC, META, C2)
F_TXT = FU.link_names(FU.from_text(F_TXT_SRC, DIC, C2), DIC, META, C2)
F_OA = FU.recheck_openalex(F_OA, META, C2)                            # OpenAlex links to the wrong "HEC", "MRC" ...
print(f"OpenAlex calls that failed (asked again next run): {META.failed}")
print(f"OpenAlex rows moved to a funder of the authors' country: {F_OA.reassigned.ne('').sum():,}")
display(F_OA[F_OA.reassigned.ne("")].assign(old=lambda d: d.reassigned.map(lambda f: META.data.get(f, {}).get("name", "")))
        .groupby(["old", "funder_name"]).oa_id.nunique().sort_values(ascending=False).head(10))
STAT = FU.status(F_TXT_SRC)
FR = FU.combine(F_OA, F_JATS, F_TXT, meta=META)
FR.to_parquet(OUT / "funding_rows.parquet", index=False)
FP = FU.per_paper(FR, STAT, sorted(IDS))
FP.to_parquet(OUT / "funding_per_paper.parquet", index=False)
print(f"funder rows: {len(FR):,} | papers with a funder: {FP.n_funders.gt(0).mean():.1%} | funded (any sign): {FP.funded.mean():.1%} | "
      f"funder country known: {FR.funder_country.ne('').mean():.1%}")
display(FU.coverage(FR, FP))
print("statement in the full text:", FP.statement.value_counts().to_dict())
print("names (text and JATS) not matched to an OpenAlex funder, most frequent (the LLM step 8c takes these):")
UNL = pd.concat([F_TXT, F_JATS]); UNL = UNL[UNL.funder_id.eq("") & UNL.funder_name.ne("")]
print(f"{len(UNL):,} rows, {UNL.funder_name.nunique():,} names"); display(UNL.funder_name.value_counts().head(20))

# %%
# 8b · LLM help for funding: regression checks (3 prompts, 15 short cases) and what would be sent
RUN_REGRESSION = False                                     # True once per prompt version (15 small calls)
REG = pd.concat([RG.run(k, cache_dir=LLM_CACHE, call=RUN_REGRESSION) for k in ("funder_type", "funder_pick", "funding_sentences")])
REG_OK = len(REG) > 0 and bool(REG.passed.all())
display(REG[~REG.passed][["case", "why", "check", "got"]])
# pass 3 first: papers whose funding text says "funded" but where no funder was identified
have = set(FR[FR.funder_id.ne("")].oa_id)
SENT_REC = FUL.sentence_records(F_TXT_SRC, C2, [w for w, s in STAT.items() if s == "funded" and w not in have])
# pass 2: names written in the text, not matched (after the OpenAlex search)
PAIRS, BYKEY = FUL.sentence_index(F_TXT, F_TXT_SRC)
print(f"pass 3 (funding sentences): {len(SENT_REC):,} papers, {SENT_REC.sentences.map(lambda x: sum(map(len, x))).sum() if len(SENT_REC) else 0:,} characters | "
      f"pass 2 (names to link): {F_TXT.funder_id.eq('').mul(F_TXT.funder_name.ne('')).sum():,} rows | "
      f"pass 1 (funders to type): about {FR.funder_id.replace('', None).nunique() + FR[FR.funder_id.eq('')].funder_name.nunique():,}")

# %%
# 8c · LLM runs (set RUN_FUNDER_LLM = True after reading 8b). Order: sentences -> names -> types. Cached; safe to rerun.
RUN_FUNDER_LLM = False
LL.WORKERS = 8
if RUN_FUNDER_LLM:
    assert REG_OK, "a funder prompt fails its regression checks (cell 8b)"
    if len(SENT_REC):
        LL.extract(SENT_REC, FUL.SENT_PROMPT, FUL.message_sent, FUL.validate_sent, FUL.SENT_VERSION, cache_dir=LLM_CACHE,
                   providers=("gpt_6_luna",), batch=10)
SENT_ANS = {w: FUL.validate_sent(o) for w, o in LL.cached_answers(SENT_REC, FUL.SENT_VERSION, LLM_CACHE)["gpt_6_luna"].items()} if len(SENT_REC) else {}
F_SENT = FU.resolve_names(FUL.sentence_rows(SENT_ANS, SENT_REC), META, C2)       # OpenAlex search first
TEXT_ROWS = pd.concat([F_TXT.assign(written=F_TXT.funder_name), F_JATS.assign(written=F_JATS.funder_name), F_SENT],
                      ignore_index=True)
TODO = TEXT_ROWS[TEXT_ROWS.funder_id.eq("") & TEXT_ROWS.funder_name.ne("")]
CAND = META.candidates(TODO.funder_name.unique())
PAIRS.update({(w, n): " ".join(SENT_REC.set_index("oa_id").sentences.get(w, []))[:500]
              for w, n in zip(F_SENT.oa_id, F_SENT.funder_name)} if len(SENT_REC) else {})
PICK_REC = FUL.pick_records(TODO, CAND, META.data, C2, PAIRS)
if RUN_FUNDER_LLM and len(PICK_REC):
    LL.extract(PICK_REC, FUL.PICK_PROMPT, FUL.message_pick, FUL.validate_pick, FUL.PICK_VERSION, cache_dir=LLM_CACHE,
               providers=("gpt_6_luna",), batch=10)
PICKS = {k: FUL.validate_pick(o) for k, o in LL.cached_answers(PICK_REC, FUL.PICK_VERSION, LLM_CACHE)["gpt_6_luna"].items()} if len(PICK_REC) else {}
TEXT_ROWS = FUL.apply_picks(TEXT_ROWS, PICKS, PICK_REC, C2)
TEXT_ROWS["source"] = TEXT_ROWS.source + TEXT_ROWS.basis.fillna("").map(lambda b: f"+{b}" if b in ("llm_pick", "llm_unlinked") else "")
FR2 = FU.combine(F_OA, TEXT_ROWS.drop(columns=[c for c in ("basis", "written", "llm_country", "llm_type", "evidence_ok") if c in TEXT_ROWS]), meta=META)
TYPE_REC = FUL.type_records(FR2, META.data, BYKEY)
if RUN_FUNDER_LLM and len(TYPE_REC):
    LL.extract(TYPE_REC, FUL.TYPE_PROMPT, FUL.message_type, FUL.validate_type, FUL.TYPE_VERSION, cache_dir=LLM_CACHE,
               providers=("gpt_6_luna",), batch=25)
TYPE_ANS = {k: FUL.validate_type(o) for k, o in LL.cached_answers(TYPE_REC, FUL.TYPE_VERSION, LLM_CACHE)["gpt_6_luna"].items()}
print(f"answers: sentences {len(SENT_ANS):,} of {len(SENT_REC):,} | picks {len(PICKS):,} of {len(PICK_REC):,} | "
      f"types {len(TYPE_ANS):,} of {len(TYPE_REC):,}")
print("how the text names were linked:", TEXT_ROWS.basis.replace("", "rule / search").value_counts().to_dict())

# %%
# 8d · Funder registry (one row per funder, your review_* columns kept), funding rows and papers with the LLM help,
#      funding by funder type
BEFORE = FP.n_funders.gt(0).mean()
TYPED = {r["oa_id"]: FUL.settle_type(r, TYPE_ANS.get(r["oa_id"])) for r in TYPE_REC.to_dict("records")}
REG_FILE = FUL.registry_reviews(OUT)
FREG = FUL.build_registry(FR2.merge(TEXT_ROWS[["oa_id", "funder_name", "written", "llm_country"]].drop_duplicates(["oa_id", "funder_name"]),
                                   on=["oa_id", "funder_name"], how="left"), META.data, TYPED, YEARS, REG_FILE)
FUL.save_registry(FREG, OUT)
FR = FR2.assign(funder_key=FR2.funder_id.where(FR2.funder_id.ne(""), FR2.funder_name.map(FUL.key)))
FR = FR.merge(FREG[["funder_key", "type", "public_private", "sector"]], on="funder_key", how="left")
FR.to_parquet(OUT / "funding_rows.parquet", index=False)
STAT2 = {**STAT, **{w: "declared_unfunded" for w, o in SENT_ANS.items() if o.get("unfunded") and not o.get("funders")}}
FP = FU.per_paper(FR.drop(columns=["type", "public_private", "sector", "funder_key"]), STAT2, sorted(IDS))
FP = FP.merge(FR.groupby("oa_id").type.agg(lambda s: "; ".join(sorted(set(s.dropna()) - {""}))).rename("funder_types"),
              on="oa_id", how="left").fillna({"funder_types": ""})
FP.to_parquet(OUT / "funding_per_paper.parquet", index=False)
print(f"registry: {len(FREG):,} funders ({FREG.openalex_id.ne('').sum():,} in OpenAlex) -> {OUT / 'funder_registry.xlsx'}")
print("type basis:", FREG.type_basis.value_counts().to_dict(), "| to review (LLM and rule disagree):", int(FREG.type_basis.eq("llm_vs_rule").sum()))
display(FREG.head(15)[["name", "acronyms", "country", "type", "public_private", "sector", "type_basis", "n_papers", "first_year", "last_year"]])
print(f"papers with a funder: before the LLM {BEFORE:.1%} (cell 8) -> now {FP.n_funders.gt(0).mean():.1%}")
print("funder types (papers):")
display(FR.groupby("type").oa_id.nunique().sort_values(ascending=False).to_frame("papers"))

# %%
# 8e · OpenAlex vs the papers' own text. For every funder that ONLY OpenAlex gives, what the paper says:
#      confirmed (in a funding sentence) / thanked_only (named for samples, facilities, help) / not_in_text /
#      contradicted (the paper says it had no funding) / no_text (nothing to check against). 'text' = found in the text.
#      A strict view keeps text + confirmed + no_text rows: use it for the main figures, the full view as a sensitivity test.
FR = FU.check_openalex(FR, F_TXT_SRC, STAT2, META)
FR.to_parquet(OUT / "funding_rows.parquet", index=False)
print("rows by check:", FR.oa_check.value_counts().to_dict())
k = FR[FR.oa_check.ne("text") & FR.oa_check.ne("no_text")]
display(pd.crosstab(k.type.fillna(""), k.oa_check, margins=True).sort_values("All", ascending=False).head(10))
STRICT = FR[FR.oa_check.isin(["text", "confirmed", "no_text"])]
FP_STRICT = FU.per_paper(STRICT.drop(columns=["type", "public_private", "sector", "funder_key", "oa_check"]), STAT2, sorted(IDS))
FP_STRICT.to_parquet(OUT / "funding_per_paper_strict.parquet", index=False)
print(f"papers with a funder: full {FP.n_funders.gt(0).mean():.1%} | strict {FP_STRICT.n_funders.gt(0).mean():.1%}")
print("funder types (papers), full vs strict:")
display(pd.concat([FR.groupby("type").oa_id.nunique().rename("full"), STRICT.groupby("type").oa_id.nunique().rename("strict")],
                  axis=1).fillna(0).astype(int).sort_values("full", ascending=False))
print("paper statements:", pd.Series(STAT2).value_counts().to_dict())

# %%
# 8f · Grant details and timing (OpenAlex awards): title, funder, scheme, type, amount, currency, start / end
#      years, lead investigator country; awards of the harvest + awards found from the award numbers in the text.
#      Timing = publication year vs grant years: before_start (often a wrong link or a continuation grant),
#      during, 0-2 years after the end, 3+ years after (a grant thanked long after it ended).
def aw_fetch(url, params):
    from urllib.parse import urlencode
    r = fetch(url + "?" + urlencode({k: v for k, v in params.items() if k != "api_key"}))
    if r is None:
        raise RuntimeError("OpenAlex call failed")
    return r
AC = AWD.AwardCache(OUT / "openalex_awards_cache.json", aw_fetch)
PA_ = AW[["oa_id", "award_id"]].assign(oa_id=lambda d: d.oa_id.map(G.short_id), source="openalex").dropna()
PA_ = PA_[PA_.award_id.fillna("").ne("")]
n1 = AC.by_ids(PA_.award_id)
txt = FR[FR.sources.fillna("").str.contains("text|jats") & FR.award.fillna("").ne("") & FR.funder_id.fillna("").str.startswith("F")]
pairs = [(f, a) for f, aw in zip(txt.funder_id, txt.award) for a in str(aw).split("; ") if a.strip()]
n2 = AC.by_funder_award(pairs)
found = [(w, AC.data["pairs"].get(f"{f}|{AWD.norm_number(a)}", "")) for w, f, aw in zip(txt.oa_id, txt.funder_id, txt.award)
         for a in str(aw).split("; ") if a.strip()]
PT = pd.DataFrame([(w, g) for w, g in found if g], columns=["oa_id", "award_id"]).assign(source="text")
PAW = pd.concat([PA_, PT]).drop_duplicates(["oa_id", "award_id"])
YRS = dict(zip(W.oa_id, W.oa_year))
GT = AWD.table(PAW, AC, YRS)
GT.to_parquet(OUT / "grants_private.parquet", index=False); AWD.public(GT).to_parquet(OUT / "grants_public.parquet", index=False)
GPP = AWD.per_paper(GT); GPP.to_parquet(OUT / "grants_per_paper.parquet", index=False)
print(f"asked OpenAlex: {n1:,} awards by id, {n2:,} (funder, number) pairs from the text | failed calls: {AC.failed}")
print(f"grant records: {len(GT):,} for {GT.oa_id.nunique():,} papers ({GT.award_id.nunique():,} awards) | by source: "
      f"{GT.source.value_counts().to_dict()} | text numbers matched to an award: {len(PT):,} of {len(found):,}")
if len(GT):
    print("filled:", {c: f"{GT[c].notna().mean() if c in ('amount', 'start_year', 'end_year') else GT[c].fillna('').ne('').mean():.0%}"
                      for c in ("amount", "start_year", "end_year", "funding_type", "funder_scheme", "pi_country")})
    print("timing (paper vs grant):", GT.timing.value_counts().to_dict())
    print("years from grant start to paper (median):", GT.years_from_start.median(), "| years after the end (median, papers after it):",
          GT[GT.years_after_end.gt(0)].years_after_end.median())
    display(GT.groupby("funder_name").agg(awards=("award_id", "nunique"), papers=("oa_id", "nunique"),
                                          median_years_from_start=("years_from_start", "median"),
                                          before_start=("timing", lambda s: int(s.eq("before_start").sum())))
            .sort_values("papers", ascending=False).head(15))
    E = EQ[["oa_id", "study_countries", "study_income"]] if "study_income" in EQ else None
    if E is not None:
        g2 = GT.merge(E, on="oa_id", how="left")
        g2["pi_in_study_country"] = [bool(p) and p in G.S(s).split("|") for p, s in zip(g2.pi_country, g2.study_countries)]
        print("lead investigator based in a study country (grants with a PI country), by income group:")
        display(g2[g2.pi_country.ne("")].groupby("study_income").pi_in_study_country.agg(["size", "mean"]).round(3))
    for cur in GT.currency.fillna("").loc[lambda s: s.ne("")].value_counts().head(3).index:
        print(f"award totals in {cur} (whole award, not per paper):", GT[GT.currency.eq(cur)].amount.describe()[["count", "50%", "max"]].round(0).to_dict())
    print("note: PI countries come mostly from funders that publish them (NIH, NSF, EU, JSPS...): the shares above describe those grants, not all")

# %%
# 9 · Funding x study place: who pays for research where; foreign-only funding by income group; top funders by continent
#     USE_STRICT = True drops OpenAlex-only funders that the paper's own text does not confirm (cell 8e); set False
#     for the full view (sensitivity test). Files of the full view carry no suffix, the strict ones '_strict'.
USE_STRICT = True
FPV, FRV, SFX = (FP_STRICT.merge(FP[['oa_id', 'funder_types']], on='oa_id', how='left'), STRICT, '_strict') if USE_STRICT else (FP, FR, '')
print('view:', 'strict' if USE_STRICT else 'full')
X9 = EQ[["oa_id", "study_countries", "study_income", "study_continent", "decade", "local_any", "parachute"]].merge(
    FPV[["oa_id", "n_funders", "funder_countries", "funded", "statement"]], on="oa_id", how="left")
# international funders (EU programmes, WHO, World Bank, CGIAR...: type international_multilateral) are neither
# domestic nor foreign: they form a third group. National funders: those with a country, other types.
_INTL = FRV.type.fillna("").eq("international_multilateral")
NAT = FRV[~_INTL & FRV.funder_country.ne("")].groupby("oa_id").funder_country.agg(lambda s: {Q.to_iso3(x) for x in s})
INTL = set(FRV[_INTL].oa_id)
X9["funder_iso3"] = X9.oa_id.map(NAT).map(lambda v: v if isinstance(v, set) else set())
X9["has_funder_country"] = X9.funder_iso3.map(bool)
X9["international_funder"] = X9.oa_id.isin(INTL)
X9["domestic_funder"] = [bool(f & set(s.split("|"))) for f, s in zip(X9.funder_iso3, X9.study_countries)]
X9["foreign_funder"] = [bool(f - set(s.split("|"))) for f, s in zip(X9.funder_iso3, X9.study_countries)]
X9["foreign_funded_only"] = X9.has_funder_country & ~X9.domestic_funder
X9["funding_origin"] = ["domestic" if d else "foreign_and_international" if f and i else "foreign_only" if f
                        else "international_only" if i else "" for d, f, i in
                        zip(X9.domestic_funder, X9.foreign_funder, X9.international_funder)]
X9.drop(columns="funder_iso3").to_parquet(OUT / f"equity_funding_per_paper{SFX}.parquet", index=False)
X9["funded_any"] = X9.oa_id.isin(set(FP[FP.funded].oa_id))
print("share of papers with any funding sign, by income group of the study country (the denominator of the table below):",
      X9[X9.study_income.ne("")].groupby("study_income").funded_any.mean().round(3).to_dict())
k = X9[X9.funding_origin.ne("") & X9.study_income.ne("")]
S3 = pd.crosstab(k.study_income, k.funding_origin, normalize="index").round(3)[
    [c for c in ["domestic", "foreign_only", "foreign_and_international", "international_only"] if c in set(k.funding_origin)]]
S3.insert(0, "papers", k.groupby("study_income").size())
S3.to_csv(OUT / f"funding_origin_by_income{SFX}.csv")
print("funding origin by income group of the study country (papers with a located or international funder;")
print("domestic = at least one funder from a study country, whatever else):"); display(S3)
print("with any international funder:", k.groupby("study_income").international_funder.mean().round(3).to_dict())
print("foreign-only funding vs a local author (all income groups):")
display(pd.crosstab(k.funding_origin, k.local_any, normalize="index").round(3))
NAMED = FRV[FRV.funder_name.ne("") & ~FRV.funder_name.str.lower().isin(["unknown", "none"])]
FL9 = NAMED[NAMED.funder_country.ne("") & NAMED.type.fillna("").ne("international_multilateral")].merge(SC, on="oa_id")
FL9 = FL9.assign(study=FL9.study_countries.str.split("|")).explode("study")
FLOWS = FL9.groupby(["funder_country", "study"]).oa_id.nunique().rename("papers").reset_index().sort_values("papers", ascending=False)
FLOWS["funder_country"] = FLOWS.funder_country.map(Q.to_iso3)
FLOWS["foreign"] = FLOWS.funder_country.ne(FLOWS.study)
FLOWS.to_csv(OUT / f"funding_flows{SFX}.csv", index=False)
print("largest foreign flows (funder country -> study country, papers):"); display(FLOWS[FLOWS.foreign].head(20))
if "funder_types" in FPV:
    TY = X9[["oa_id", "study_income"]].merge(FRV[["oa_id", "type"]].dropna(), on="oa_id")
    TY = TY[TY.type.ne("") & TY.study_income.ne("")]
    print("funder types by income group of the study country (share of funded papers with at least one funder of the type):")
    display(pd.crosstab(TY.study_income, TY.type, values=TY.oa_id, aggfunc="nunique")
            .div(TY.groupby("study_income").oa_id.nunique(), axis=0).round(3))
IN9 = FRV[FRV.type.fillna("").eq("international_multilateral")].merge(X9[["oa_id", "study_income"]], on="oa_id")
print("international funders, papers by income group of the study country:")
display(IN9.groupby(["funder_name", "study_income"]).oa_id.nunique().unstack(fill_value=0)
        .assign(total=lambda d: d.sum(axis=1)).sort_values("total", ascending=False).head(12))
TOP = NAMED.merge(EQ[["oa_id", "study_continent"]], on="oa_id")
TOP = TOP[~TOP.study_continent.str.contains(r"\|") & ~TOP.study_continent.isin(["", "Antarctica"])]
print("top funders by continent of the study:")
display(TOP.groupby(["study_continent", "funder_name"]).oa_id.nunique().rename("papers").reset_index()
        .sort_values(["study_continent", "papers"], ascending=[True, False]).groupby("study_continent").head(5))

# %%
# 10 · Your check (40 papers with a full text): authors, study countries, verdicts, funders, statement flags.
#      Fill 'correct' (yes / no / unsure) and 'fix'. Rerunning keeps what you typed.
path = OUT / "equity_funding_review.xlsx"
pool = X9[X9.oa_id.isin(SFLAGS.oa_id)]
smp = pool.sample(min(40, len(pool)), random_state=17).oa_id
au = {w: " | ".join(f"{p}:{n} [{c}]" for p, n, c in zip(g.author_position, g.author_name, g.iso3)) for w, g in A.groupby("oa_id")}
REV = (EQ[EQ.oa_id.isin(smp)][["oa_id", "study_countries", "study_source", "local_any", "local_first", "local_last",
                                "parachute", "hic_lead_lmic", "research_abroad", "outsourced_abroad"]]
       .merge(FP[["oa_id", "funders", "funder_countries", "statement"]], on="oa_id", how="left")
       .merge(SFLAGS, on="oa_id", how="left"))
REV.insert(1, "authors", REV.oa_id.map(au))
REV["correct"], REV["fix"] = "", ""
if path.exists():
    old = pd.read_excel(path).fillna("").set_index("oa_id")
    for c in ("correct", "fix"):
        REV[c] = REV.oa_id.map(old[c]).fillna("") if c in old else ""
REV.to_excel(path, index=False)
print(f"{len(REV)} papers -> {path}")
