# %% [markdown]
# # 25 · Patents on ticks and tick-borne diseases (Lens.org and / or Google Patents on BigQuery; no LLM)
# 
# **Sources: either one works, and both together are merged.**
# - **Lens.org**: Colab secret `LENS_TOKEN` (or `LENS_API_KEY`). Free for academic use (request at lens.org > API).
# - **Google Patents (BigQuery)**: Colab secret `GCP_PROJECT` holding your Google Cloud project ID. Colab asks you to sign
#   in with Google. The query reads a large table: cell 4 shows its size first (dry run) and stops above `MAX_GB`
#   (the free tier covers 1 TB of queries per month).
# 
# **What.** Patents whose title or abstract mentions ticks, tick genera, tick-borne diseases or their pathogens. Each
# hit gets a relevance label: core / pathogen / ticks near a pest-or-animal word are kept. Acaricides with no tick word
# (mostly crop mites) and the rest are moved to their own group, not deleted. Records are merged by publication
# number and grouped into patent families.
# 
# **Questions.** What is patented (vaccines, diagnostics, ectoparasiticides, repellents, biocontrol, devices,
# therapeutics), by whom (company / university / public research / individual), from which countries, where protection
# is sought (patent offices in endemic low- and middle-income countries?), and which corpus papers patents cite (by the
# paper's study region).

# %%
# 1 · Setup
from google.colab import drive
drive.mount('/content/drive')
!pip -q install pandas pyarrow openpyxl requests pycountry country_converter db-dtypes google-cloud-bigquery
import os, sys, json, importlib, time
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import numpy as np, pandas as pd, requests
from pathlib import Path
import gtra.screen_llm as G, gtra.rescreen as R, gtra.patents as P, gtra.dataset as D, gtra.policy as PO
for mod in (G, R, P, D, PO): importlib.reload(mod)
from gtra.secrets import load_keys
KEYS = load_keys(["LENS_TOKEN", "GCP_PROJECT"])
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 90)

# %%
# 2 · Configuration: which sources are available
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
HARV   = Path(f"{ROOT}/data_raw/{RUN}/A_ticks/works.parquet")
SCREEN = PRE / "screening"
EQP    = PRE / "funding_equity" / "equity_per_paper.parquet"
OUT    = PRE / "patents";  OUT.mkdir(parents=True, exist_ok=True)
LENS_TOKEN, GCP_PROJECT = KEYS.get("LENS_TOKEN"), KEYS.get("GCP_PROJECT")
INCOME = D.wb_income_groups(PRE / "reference" / "wb_income_groups.csv")
LMIC = {"low", "lower_middle", "upper_middle"}
print("Lens.org:", "yes" if LENS_TOKEN else "no token", "| Google Patents (BigQuery):", "yes" if GCP_PROJECT else "no project")
if not (LENS_TOKEN or GCP_PROJECT):
    print("add a Colab secret LENS_TOKEN or GCP_PROJECT, then rerun from cell 1 (saved results below still load)")

# %%
# 3 · Lens.org (if LENS_TOKEN): every hit on title + abstract, scrolled 100 at a time and appended to lens_raw.jsonl.
#     Test with MAX_LENS = 500 first; None = all. A stopped run can be rerun: records already saved are kept.
RUN_LENS, MAX_LENS = True, 500
LENS_FIELDS = ["title", "abstract"]                # add "claim" for a wider search (more noise, more requests)
LC = P.LensClient(LENS_TOKEN or "", None, OUT / "lens_raw.jsonl")
if LENS_TOKEN and RUN_LENS:
    S = requests.Session()
    def post(url, body, head):
        r = S.post(url, json=body, headers=head, timeout=120)
        return r.status_code, (r.json() if r.content and r.status_code != 204 else {}), r.headers
    LC.post = post
    print("new Lens records:", LC.search(P.lens_query(LENS_FIELDS), MAX_LENS))
LROWS = pd.DataFrame([P.from_lens(x) for x in LC.records()])
print(f"Lens records saved: {len(LROWS):,}")

# %%
# 4 · Google Patents on BigQuery (if GCP_PROJECT): one query; dry run first. WITH_NPL adds the cited non-patent
#     literature (needed to link patents to our papers, but makes the query read more).
RUN_BQ, WITH_NPL, MAX_GB = True, True, 900
BQF = OUT / "google_patents_raw.parquet"
if GCP_PROJECT and RUN_BQ and not BQF.exists():
    from google.colab import auth; auth.authenticate_user()
    from google.cloud import bigquery
    client = bigquery.Client(project=GCP_PROJECT)
    sql = P.bigquery_sql(with_npl=WITH_NPL)
    dry = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
    print(f"this query reads {dry.total_bytes_processed / 1e9:,.0f} GB (free tier: 1,000 GB per month)")
    BQ, gb = P.run_bigquery(client, sql, MAX_GB)
    for c in ("assignees", "inventors", "cpc", "npl"):          # arrays -> JSON text so parquet keeps them simply
        if c in BQ: BQ[c] = BQ[c].map(lambda v: json.dumps([dict(x) if not isinstance(x, str) else x for x in (v if v is not None else [])], default=str))
    BQ.to_parquet(BQF, index=False)
GROWS = pd.DataFrame()
if BQF.exists():
    BQ = pd.read_parquet(BQF)
    for c in ("assignees", "inventors", "cpc", "npl"):
        if c in BQ: BQ[c] = BQ[c].map(json.loads)
    GROWS = pd.DataFrame([P.from_bigquery(r) for r in BQ.to_dict("records")])
print(f"Google Patents records: {len(GROWS):,}")

# %%
# 5 · Merge, families, relevance. Review sheet: a random sample of kept and moved families to check by hand.
ROWS = pd.concat([LROWS, GROWS], ignore_index=True)
assert len(ROWS), "no patent records yet: run cell 3 or 4"
ROWS, FAM = P.families(ROWS)
FAM["applicant_income"] = FAM.applicant_country.map(INCOME).fillna("")
from gtra import equity as Q
FAM["filed_in_lmic"] = FAM.jurisdictions.map(lambda s: any(INCOME.get(Q.to_iso3(j), "") in LMIC for j in s.split("|") if j))
FAM["decade"] = FAM.priority_year // 10 * 10
ROWS.drop(columns=["text"]).to_parquet(OUT / "patent_publications.parquet", index=False)
FAM.to_parquet(OUT / "patent_families.parquet", index=False)
print(f"publications {len(ROWS):,} -> families {len(FAM):,} | by source: {FAM.sources.value_counts().to_dict()}")
print("relevance:", FAM.relevance.value_counts().to_dict(), f"| kept {FAM.kept.sum():,}")
rs = np.random.RandomState(1)
samp = pd.concat([FAM[FAM.kept].sample(min(150, FAM.kept.sum()), random_state=rs),
                  *[FAM[FAM.relevance.eq(k)].sample(min(50, FAM.relevance.eq(k).sum()), random_state=rs) for k in ("acaricide_only", "none")]])
ab = ROWS.groupby("family").abstract.first()
samp.assign(abstract=samp.family.map(ab).str[:600], is_tick_patent="", note="")[
    ["family", "relevance", "kept", "title", "abstract", "main_topic", "first_applicant", "applicant_type", "is_tick_patent", "note"]
].to_excel(OUT / "patents_review.xlsx", index=False)
print("review sheet:", OUT / "patents_review.xlsx")

# %%
# 6 · Who patents what, from where, and where protection is sought (kept families only)
K = FAM[FAM.kept].copy()
print(f"tick patent families: {len(K):,} | granted somewhere {K.granted.mean():.0%} | applicant in a low- or middle-income "
      f"country {K.applicant_income.isin(LMIC).mean():.1%} | filed in at least one LMIC office {K.filed_in_lmic.mean():.0%}")
display(K.groupby(["decade", "main_topic"]).size().unstack(fill_value=0))
display(K.groupby("main_topic").agg(families=("family", "size"), company=("applicant_type", lambda s: round(s.eq("company").mean(), 2)),
        university=("applicant_type", lambda s: round(s.eq("university").mean(), 2)),
        lmic_applicant=("applicant_income", lambda s: round(s.isin(LMIC).mean(), 3)), granted=("granted", "mean")).round(2)
        .sort_values("families", ascending=False))
print("applicant type:", K.applicant_type.value_counts().to_dict())
print("applicant countries:", K.applicant_country.replace("", "unknown").value_counts().head(20).to_dict())
print("patent offices:", K.jurisdictions.str.split("|").explode().value_counts().head(20).to_dict())
print("top applicants:", K.first_applicant.value_counts().head(15).to_dict())
for by in ("main_topic", "applicant_type", "applicant_country", "decade"):
    K.groupby(by).size().rename("families").to_csv(OUT / f"patents_by_{by}.csv")

# %%
# 7 · Patents citing our papers (DOIs / PMIDs in their non-patent literature), by the paper's study region
scr = pd.read_parquet(SCREEN / R.FINAL_NAME); scr["oa_id"] = scr.oa_id.map(G.short_id)
IDS = set(scr[scr.gtra_include.fillna(False).astype(bool)].oa_id)
W = pd.read_parquet(HARV, columns=["oa_id", "oa_doi", "oa_pmid", "oa_title", "oa_year", "oa_subfield"]); W["oa_id"] = W.oa_id.map(G.short_id)
W = W[W.oa_id.isin(IDS)].drop_duplicates("oa_id")
d2o = {PO.norm_doi(d): w for d, w in zip(W.oa_doi.fillna(""), W.oa_id) if d}
p2o = {p: w for p, w in zip(W.oa_pmid.fillna("").astype(str).str.extract(r"(\d+)")[0].fillna(""), W.oa_id) if p}
LK = P.npl_links(ROWS, d2o, p2o).merge(FAM[["family", "kept", "priority_year", "main_topic", "applicant_type"]], on="family")
LK.to_parquet(OUT / "patent_paper_links.parquet", index=False)
PAP = W[["oa_id", "oa_title", "oa_year", "oa_doi"]].rename(columns={"oa_title": "paper_title"})
DET = P.paper_details(LK, FAM, PAP, ROWS)                     # one row per paper x citing patent family, with details
DET.to_parquet(OUT / "patent_paper_details.parquet", index=False); DET.to_excel(OUT / "patent_paper_details.xlsx", index=False)
P.per_paper_summary(DET).to_parquet(OUT / "patents_per_paper_details.parquet", index=False)
display(DET[["paper_title", "oa_year", "patent_title", "priority_year", "first_applicant", "applicant_type", "applicant_country",
             "jurisdictions", "granted", "main_topic", "kept", "lens_id"]].head(15))
print(f"citations patent family -> corpus paper: {len(LK):,} | papers cited: {LK.oa_id.nunique():,} "
      f"({LK.oa_id.nunique() / len(W):.2%} of the corpus) | families citing: {LK.family.nunique():,} "
      f"(of which tick families: {LK[LK.kept].family.nunique():,})")
PP = W[["oa_id", "oa_year", "oa_subfield"]].copy()
PP["patent_cited"] = PP.oa_id.isin(set(LK.oa_id))
first = LK.groupby("oa_id").priority_year.min()
PP["lag_years"] = PP.oa_id.map(first) - PP.oa_year
if EQP.exists():
    PP = PP.merge(pd.read_parquet(EQP, columns=["oa_id", "study_income", "study_continent"]), on="oa_id", how="left")
PP["decade"] = PP.oa_year // 10 * 10
PP.to_parquet(OUT / "patents_per_paper.parquet", index=False)
for by in ("study_income", "study_continent", "decade", "oa_subfield"):
    if by in PP:
        t = PP[PP[by].notna() & PP[by].astype(str).ne("")].groupby(by).agg(papers=("oa_id", "size"), cited_by_patents=("patent_cited", "mean"))
        t = t[t.papers >= 30].sort_values("cited_by_patents", ascending=False).round(4)
        t.to_csv(OUT / f"patent_cited_by_{by}.csv"); print(f"\nby {by}:"); display(t.head(15))
print("lag paper -> first citing patent (priority year, years):", PP.lag_years.describe()[["count", "50%", "mean"]].round(1).to_dict())
print("note: Google Patents NPL is free text: DOIs only when written; Lens also resolves references to PMIDs / DOIs")
