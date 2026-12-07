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
# **Outputs** (`funding_equity/`): `equity_per_paper.parquet`, `equity_per_country.parquet`,
# `funding_rows.parquet`, `funding_per_paper.parquet`, `funding_flows.csv` (funder country -> study country),
# summaries, and `equity_funding_review.xlsx` (40 papers) for your check.

# %%
# 1 · Setup
from google.colab import drive
drive.mount('/content/drive')
!pip -q install pandas pyarrow openpyxl requests rapidfuzz pycountry country_converter
import os, sys, json, importlib
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import numpy as np, pandas as pd, requests
from pathlib import Path
import gtra.screen_llm as G, gtra.rescreen as R, gtra.dataset as D, gtra.fulltext_facts as X
import gtra.funding as FU, gtra.equity as Q
for mod in (G, R, D, X, FU, Q): importlib.reload(mod)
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
SESSION = requests.Session()
def fetch(url):
    for _ in range(4):
        r = SESSION.get(url, timeout=60)
        if r.status_code == 200:
            return r.json()
    return {}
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
FL = Q.statement_flags(ST_TXT)
FL.to_parquet(OUT / "statement_flags.parquet", index=False)
print(f"full texts read: {len(FL):,}"); display(FL.drop(columns="oa_id").mean().round(3).to_frame("share of full texts"))

# %%
# 7 · Who did the science where: per paper and per study country; shares by income group, continent and decade
EQ = Q.per_paper(PA, SC, LAB, FL, INCOME, YEARS)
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
F_JATS = FU.from_documents(docs[docs.work_id.isin(IDS)])
F_TXT_SRC = FU.funding_text_from_store(PARSED / "sections.parquet", IDS)
META = FU.FunderMeta(OUT / "funders_meta.json", fetch)
META.lookup(F_OA.funder_id.unique())                                    # names, alternate names, countries
DIC = FU.Dictionary(META.data, F_OA.groupby("funder_id").oa_id.nunique().to_dict())
C2 = Q.iso2_by_paper(A)                                               # author countries: choose between funders sharing a name
F_TXT = FU.resolve_names(FU.from_text(F_TXT_SRC, DIC, C2), META, C2)  # OpenAlex funder search for names as written
F_OA = FU.recheck_openalex(F_OA, META, C2)                            # OpenAlex links to the wrong "HEC", "MRC" ...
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
print("names found in the text but not matched to an OpenAlex funder (most frequent):")
display(F_TXT[F_TXT.funder_id.eq("") & F_TXT.funder_name.ne("")].funder_name.value_counts().head(20))

# %%
# 9 · Funding x study place: who pays for research where; foreign-only funding by income group; top funders by continent
X9 = EQ[["oa_id", "study_countries", "study_income", "study_continent", "decade", "local_any", "parachute"]].merge(
    FP[["oa_id", "n_funders", "funder_countries", "funded", "statement"]], on="oa_id", how="left")
X9["funder_iso3"] = X9.funder_countries.fillna("").map(lambda s: {Q.to_iso3(x.strip()) for x in s.split(";") if x.strip()})
X9["has_funder_country"] = X9.funder_iso3.map(bool)
X9["foreign_funded_only"] = [bool(f) and not (f & set(s.split("|"))) for f, s in zip(X9.funder_iso3, X9.study_countries)]
X9["domestic_funder"] = [bool(f & set(s.split("|"))) for f, s in zip(X9.funder_iso3, X9.study_countries)]
X9.drop(columns="funder_iso3").to_parquet(OUT / "equity_funding_per_paper.parquet", index=False)
k = X9[X9.has_funder_country]
S3 = k.groupby("study_income").agg(papers=("oa_id", "size"), domestic_funder=("domestic_funder", "mean"),
                                   foreign_funded_only=("foreign_funded_only", "mean")).round(3)
print("papers with a funder of known country, by income group of the study country:"); display(S3)
print("foreign-only funding vs a local author (all income groups):")
display(pd.crosstab(k.foreign_funded_only, k.local_any, normalize="index").round(3))
NAMED = FR[FR.funder_name.ne("") & ~FR.funder_name.str.lower().isin(["unknown", "none"])]
FL9 = NAMED[NAMED.funder_country.ne("")].merge(SC, on="oa_id")
FL9 = FL9.assign(study=FL9.study_countries.str.split("|")).explode("study")
FLOWS = FL9.groupby(["funder_country", "study"]).oa_id.nunique().rename("papers").reset_index().sort_values("papers", ascending=False)
FLOWS["funder_country"] = FLOWS.funder_country.map(Q.to_iso3)
FLOWS["foreign"] = FLOWS.funder_country.ne(FLOWS.study)
FLOWS.to_csv(OUT / "funding_flows.csv", index=False)
print("largest foreign flows (funder country -> study country, papers):"); display(FLOWS[FLOWS.foreign].head(20))
TOP = NAMED.merge(EQ[["oa_id", "study_continent"]], on="oa_id")
TOP = TOP[~TOP.study_continent.str.contains(r"\|") & ~TOP.study_continent.isin(["", "Antarctica"])]
print("top funders by continent of the study:")
display(TOP.groupby(["study_continent", "funder_name"]).oa_id.nunique().rename("papers").reset_index()
        .sort_values(["study_continent", "papers"], ascending=[True, False]).groupby("study_continent").head(5))

# %%
# 10 · Your check (40 papers with a full text): authors, study countries, verdicts, funders, statement flags.
#      Fill 'correct' (yes / no / unsure) and 'fix'. Rerunning keeps what you typed.
path = OUT / "equity_funding_review.xlsx"
pool = X9[X9.oa_id.isin(FL.oa_id)]
smp = pool.sample(min(40, len(pool)), random_state=17).oa_id
au = {w: " | ".join(f"{p}:{n} [{c}]" for p, n, c in zip(g.author_position, g.author_name, g.iso3)) for w, g in A.groupby("oa_id")}
REV = (EQ[EQ.oa_id.isin(smp)][["oa_id", "study_countries", "study_source", "local_any", "local_first", "local_last",
                                "parachute", "hic_lead_lmic", "research_abroad", "outsourced_abroad"]]
       .merge(FP[["oa_id", "funders", "funder_countries", "statement"]], on="oa_id", how="left")
       .merge(FL, on="oa_id", how="left"))
REV.insert(1, "authors", REV.oa_id.map(au))
REV["correct"], REV["fix"] = "", ""
if path.exists():
    old = pd.read_excel(path).fillna("").set_index("oa_id")
    for c in ("correct", "fix"):
        REV[c] = REV.oa_id.map(old[c]).fillna("") if c in old else ""
REV.to_excel(path, index=False)
print(f"{len(REV)} papers -> {path}")
