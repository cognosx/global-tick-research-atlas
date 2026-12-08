# %% [markdown]
# # 21 · Publication profile: open access and fees, journals, language, citations and reach, retractions, open data,
# #      permits, figures, tested-absent records, identification keys (no LLM, no cost)
# 
# **Why.** Who can read tick research, where it is published, in which language, who cites whom, and how open its
# data are, by study region and income group. These are equity questions the atlas can answer from metadata and
# rules alone.
# 
# **Inputs.** OpenAlex metadata of the included papers (harvest), study countries and income groups (notebook 17),
# the rules of notebook 12 (permits, data / code links, figure kinds: rerun its cell 3 once), prevalence and
# occurrence records of notebook 13 (tested-absent).
# 
# **Outputs** (`publication_profile/`): `profile_per_paper.parquet`, summaries by income group, `internal_citations
# .csv` (who cites whom inside the corpus), `tested_absent_private.parquet` and a public table without places.
# Retracted papers are listed for removal from the analyses.

# %%
# 1 · Setup
from google.colab import drive
drive.mount('/content/drive')
!pip -q install pandas pyarrow openpyxl pycountry country_converter
import os, sys, json, importlib
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import numpy as np, pandas as pd
from pathlib import Path
import gtra.screen_llm as G, gtra.rescreen as R, gtra.metadata_profile as M, gtra.fulltext_facts as X, gtra.id_keys as K
for mod in (G, R, M, X, K): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 80)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
HARV   = Path(f"{ROOT}/data_raw/{RUN}/A_ticks/works.parquet")
SCREEN = PRE / "screening"
EQP    = PRE / "funding_equity" / "equity_per_paper.parquet"         # notebook 17
RULES  = PRE / "entities_pilot" / "fulltext_facts" / "facts_rules.parquet"   # notebook 12, cell 3
FT     = PRE / "fulltext_full"                                         # notebook 13
OUT    = PRE / "publication_profile";  OUT.mkdir(parents=True, exist_ok=True)

# %%
# 3 · Included papers: OpenAlex metadata + study countries / income groups
scr = pd.read_parquet(SCREEN / R.FINAL_NAME); scr["oa_id"] = scr.oa_id.map(G.short_id)
IDS = set(scr[scr.gtra_include.fillna(False).astype(bool)].oa_id)
W = pd.read_parquet(HARV); W["oa_id"] = W.oa_id.map(G.short_id)
W = W[W.oa_id.isin(IDS)].drop_duplicates("oa_id").reset_index(drop=True)
EQ = pd.read_parquet(EQP) if EQP.exists() else pd.DataFrame(columns=["oa_id", "study_countries", "study_income"])
P = M.profile(W).merge(EQ[[c for c in ("oa_id", "study_countries", "study_income", "study_continent") if c in EQ]],
                       on="oa_id", how="left")
P["study_income"] = P.study_income.fillna("")
P["decade"] = (P.year // 10 * 10).astype("Int64")
P.to_parquet(OUT / "profile_per_paper.parquet", index=False)
print(f"{len(P):,} included papers | with study income group: {P.study_income.ne('').sum():,} | retracted: {int(P.retracted.sum())}")

# %%
# 4 · Open access and fees by income group of the study country and by decade
INC = ["low", "lower_middle", "upper_middle", "high"]
k = P[P.study_income.isin(INC)]
display(pd.crosstab(k.study_income, k.oa_route, normalize="index").round(3).reindex(INC))
print("APC list price (USD) of papers in journals with an APC, median by income group:")
display(k[k.apc_list_usd.gt(0)].groupby("study_income").apc_list_usd.agg(["size", "median"]).round(0).reindex(INC))
display(pd.crosstab(P.decade, P.oa_route, normalize="index").round(3))
OA = pd.crosstab(P.study_income, P.oa_route); OA.to_csv(OUT / "open_access_by_income.csv")

# %%
# 5 · Journals: kind, regional journals, language
display(pd.crosstab(k.study_income, k.journal_kind, normalize="index").round(3).reindex(INC))
print("regional journals / non-English papers by income group:")
display(k.groupby("study_income")[["regional_journal", "non_english"]].mean().round(3).reindex(INC))
print("languages:", P.language.value_counts().head(12).to_dict())
JOURNAL_TYPES = {"journal", "conference", "book series", "ebook platform", "book"}
in_journal = P.source_type.fillna("").str.lower().isin(JOURNAL_TYPES) & P.journal.fillna("").ne("")
print(f"papers whose main OpenAlex record is a journal: {in_journal.mean():.1%} | a repository (PubMed, Europe PMC, preprint "
      f"servers...): {P.source_type.fillna('').str.lower().eq('repository').mean():.1%} | no source: {P.journal.fillna('').eq('').mean():.1%}")
print("top journals:"); display(P[in_journal].journal.value_counts().head(20).rename("papers").to_frame())
P.groupby(["journal", "journal_kind", "regional_journal"]).size().rename("papers").reset_index() \
 .sort_values("papers", ascending=False).to_csv(OUT / "journals.csv", index=False)

# %%
# 6 · Citations and reach: by income group; who cites whom inside the corpus (study income group of citing and
#     cited paper); retracted papers to remove
display(k.groupby("study_income")[["cited_by", "fwci", "citation_pct"]].median().round(2).reindex(INC))
grp = dict(zip(P.oa_id, P.study_income.replace("", None)))
IC = M.internal_citations(W, grp); IC.to_csv(OUT / "internal_citations.csv", index=False)
display(IC.pivot(index="citing", columns="cited", values="share_of_citing").reindex(index=INC, columns=INC).round(3))
RET = P[P.retracted][["oa_id", "year", "journal"]]; RET.to_csv(OUT / "retracted.csv", index=False)
print(f"retracted papers among the included: {len(RET)} -> retracted.csv (remove from the analyses)")
# Where did the harvest's retracted papers go? OpenAlex prefixes their titles with "RETRACTED:", which the notice rule
# of the screening can take for a retraction notice and exclude.
RH = pd.read_parquet(HARV, columns=["oa_id", "oa_title", "oa_year", "oa_is_retracted"]); RH["oa_id"] = RH.oa_id.map(G.short_id)
RH = RH[RH.oa_is_retracted.map(lambda x: x is True or str(x).lower() == "true")].drop_duplicates("oa_id")
keep = [c for c in ("gtra_include", "gtra_class", "gtra_record_kind", "record_kind", "gtra_doc_type", "gtra_decision_from") if c in scr]
RH = RH.merge(scr[["oa_id"] + keep].drop_duplicates("oa_id"), on="oa_id", how="left")
RH["title_starts_retracted"] = RH.oa_title.fillna("").str.match(r"(?i)\s*retracted\b")
RH.drop(columns="oa_title").to_csv(OUT / "retracted_in_harvest.csv", index=False)
print(f"retracted works in the harvest: {len(RH)} | title starts with 'RETRACTED': {int(RH.title_starts_retracted.sum())} | "
      f"included: {int(RH.get('gtra_include', pd.Series(dtype=bool)).fillna(False).astype(bool).sum())}")
if len(RH):
    display(RH.drop(columns="oa_title").groupby([c for c in ["title_starts_retracted"] + keep if c != "gtra_decision_from"], dropna=False).size().rename("works").to_frame())

# %%
# 7 · Permits, data / code links, figure kinds (rules of notebook 12, papers with full text)
if not RULES.exists():
    print("rerun notebook 12, cell 3 (rules)")
else:
    RU = pd.read_parquet(RULES).rename(columns={"work_id": "oa_id"})
    RU = RU[RU.oa_id.isin(IDS)]
    if "permits" not in RU:
        print("old rules file: rerun notebook 12, cell 3 (it adds permits, data links, figure kinds)")
    else:
        RU = RU.merge(P[["oa_id", "study_income", "decade"]], on="oa_id", how="left")
        for c in ("permits", "data_links", "figure_kinds"):
            e = RU[["oa_id", c]].assign(v=RU[c].fillna("").str.split("; ")).explode("v").loc[lambda d: d.v.ne("")]
            print(f"\n{c} (share of {len(RU):,} full texts):", (e.v.value_counts() / len(RU)).round(3).to_dict())
        RU["export_permit"] = RU.permits.fillna("").str.contains("export_import")
        RU["field_permit"] = RU.permits.fillna("").str.contains("field_permit")
        RU["any_link"] = RU.data_links.fillna("").ne("")
        RU["map"] = RU.figure_kinds.fillna("").str.contains("map")
        display(RU[RU.study_income.isin(INC)].groupby("study_income")[["field_permit", "export_permit", "any_link", "map"]]
                .mean().round(3).reindex(INC))
        display(RU.groupby("decade")[["field_permit", "export_permit", "any_link", "map"]].mean().round(3))

# %%
# 8 · Tested-absent records (notebook 13): pathogens tested with no positive, ticks searched and not found
PV = FT / "facts_prevalence_private.parquet"; OC = FT / "occurrences_checked_private.parquet"
if not PV.exists():
    print("no notebook 13 facts yet")
else:
    TA = M.tested_absent(pd.read_parquet(PV), pd.read_parquet(OC) if OC.exists() else None)
    TA.to_parquet(OUT / "tested_absent_private.parquet", index=False)
    TA.drop(columns=["place"]).to_csv(OUT / "tested_absent_public.csv", index=False)
    print(f"tested-absent records: {len(TA):,} from {TA.oa_id.nunique():,} papers | by source: {TA.source.value_counts().to_dict()}")
    display(TA[TA.source.eq("prevalence")].groupby(["pathogen", "country"]).n_tested.agg(["size", "sum"])
            .sort_values("sum", ascending=False).head(20))

# %%
# 9 · Identification keys (facts: sampling.identification_key): standardised names, age of the newest key used,
#     keys made for the study's own region, by study continent. Full run of notebook 13 if present, else the pilot.
SPF = FT / "facts_sampling_private.parquet"
SPF = SPF if SPF.exists() else PRE / "entities_pilot" / "fulltext_facts" / "facts_sampling.parquet"
SAMP = pd.read_parquet(SPF)
REG = dict(zip(P.oa_id, P.get("study_continent", pd.Series("", index=P.index)).fillna("")))
YR = dict(zip(P.oa_id, P.year))
KT = K.table(SAMP, YR, REG); KT.to_parquet(OUT / "identification_keys.parquet", index=False)
KP = K.per_paper(KT); KP.to_parquet(OUT / "identification_keys_per_paper.parquet", index=False)
ident = SAMP[SAMP.identification.fillna("").str.contains("morpholog")][["oa_id"]].assign(study_region=lambda d: d.oa_id.map(REG).fillna(""))
print(f"papers identifying ticks by morphology: {len(ident):,} | naming a key: {KP.oa_id.nunique():,} | "
      f"key names: {KT.key.nunique():,} ({SPF.parent.name})")
display(KT.groupby(["key", "kind", "key_region"]).oa_id.nunique().rename("papers").sort_values(ascending=False).head(25).to_frame())
BR = K.by_region(KP, ident); BR.to_csv(OUT / "identification_keys_by_region.csv"); display(BR)
print("median age of the newest key by publication decade:")
display(KP.assign(decade=KP.paper_year // 10 * 10).groupby("decade").newest_key_age.agg(["size", "median"]))
