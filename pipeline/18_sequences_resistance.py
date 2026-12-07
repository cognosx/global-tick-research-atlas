# %% [markdown]
# # 18 · Sequences deposited (GenBank / ENA / DDBJ) and the acaricide resistance map (no LLM)
# 
# **Why.** Sequence accessions show what was sequenced (tick, pathogen, host), whether the data were shared, and
# whether the record says where the sample came from. Comparing the GenBank country with the study country and the
# dates (collection -> deposit -> paper) tells how reusable the data are. Acaricide resistance results are among the
# most practical findings for veterinary services: which tick resists which drug, where and since when.
# 
# **What is read (no LLM, no cost):**
# - Full-text store of notebook 11: every section except funding / acknowledgements (grant numbers look like
#   accessions), table text and figure captions. An accession counts only next to a cue (GenBank, accession,
#   deposited, sequence...). Ranges (`MN123456-MN123470`, `OP244856-61`) are expanded.
# - **Own vs cited:** phylogenies cite many sequences of other studies. *own* = a deposit cue ("deposited in GenBank
#   under", "obtained in this study", a data availability statement, a table row "this study"); *cited* = a reference
#   cue ("retrieved from GenBank", "reference sequences", "identical to", "et al."); else *unclear*. NCBI then settles
#   the unclear ones by date: created more than 3 years before the paper -> cited, from 2 years before to 1 year after
#   -> own_likely. An own record created long before the paper is own_old (re-used sequences), not counted as new.
# - NCBI E-utilities (your `NCBI_KEY` secret): organism, taxonomy (tick / bacteria / virus / protozoa / host),
#   country, host, collection date and create date of each record, cached on Drive.
# - Acaricide resistance: the `control` facts of notebook 13 (resistance ratios, efficacy, mutations).
# 
# **Outputs** (`sequences_resistance/`): `accession_rows.parquet` (one row per paper x accession), `sequences_per_paper
# .parquet`, summaries, `resistance_results.parquet`, `resistance_map.csv`, and `sequences_review.xlsx` (30 papers) for
# your check. Accession numbers are public identifiers; no text from the papers is stored.

# %%
# 1 · Setup
from google.colab import drive, userdata
drive.mount('/content/drive')
!pip -q install pandas pyarrow openpyxl requests pycountry country_converter
import os, sys, json, importlib, time
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import numpy as np, pandas as pd, requests
from pathlib import Path
import gtra.screen_llm as G, gtra.rescreen as R, gtra.dataset as D, gtra.equity as Q
import gtra.genbank as GB, gtra.resistance as RS
for mod in (G, R, D, Q, GB, RS): importlib.reload(mod)
from gtra.secrets import load_keys
KEYS = load_keys()
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 80)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
CANON  = PRE / "dedupe/works_canonical.parquet"
SCREEN = PRE / "screening"
FT     = PRE / "fulltext_full"                                # notebook 13 (facts)
EQF    = PRE / "funding_equity" / "equity_per_paper.parquet"  # notebook 17 (study countries, income)
PARSED = Path(ROOT) / "fulltext_store" / "parsed"
OUT    = PRE / "sequences_resistance";  OUT.mkdir(parents=True, exist_ok=True)
NCBI_CACHE = OUT / "ncbi_cache.json"
NCBI_KEY = os.environ.get("NCBI_API_KEY", "")
LOOKUP_CITED = False          # True: also look up cited accessions in NCBI (many more calls; not needed for the counts)
SESSION = requests.Session()
def ncbi_fetch(url, params):
    """NCBI call: <= 10 / s with a key (3 / s without), back-off on 429 / 5xx; raises when it keeps failing (the
    batch is then not cached and asked again next run)."""
    for k in range(6):
        try:
            r = SESSION.post(url, data=params, timeout=120)
        except Exception:
            time.sleep(min(60, 2 ** k)); continue
        if r.status_code == 200:
            time.sleep(0.11 if NCBI_KEY else 0.35)
            return r.json() if params.get("retmode") == "json" else r.text
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(60, 2 ** k)); continue
        break
    raise RuntimeError(f"NCBI {r.status_code}")
print("NCBI key:", "set" if NCBI_KEY else "missing (slower)", "|", OUT)

# %%
# 3 · Included papers, years, study countries and income groups (notebook 17)
scr = pd.read_parquet(SCREEN / R.FINAL_NAME); scr["oa_id"] = scr.oa_id.map(G.short_id)
IDS = set(scr[scr.gtra_include.fillna(False).astype(bool)].oa_id)
W = pd.read_parquet(CANON, columns=["oa_id", "oa_year"]); W["oa_id"] = W.oa_id.map(G.short_id)
YEARS = dict(zip(W.oa_id, W.oa_year))
EQ = pd.read_parquet(EQF, columns=["oa_id", "study_countries", "study_income"])
STUDY = dict(zip(EQ.oa_id, EQ.study_countries)); INC = dict(zip(EQ.oa_id, EQ.study_income))
print(f"{len(IDS):,} included papers | with study countries: {sum(bool(STUDY.get(w)) for w in IDS):,}")

# %%
# 4 · Accessions in the full texts (sections, tables, figure captions), own / cited / unclear
import pyarrow.dataset as ds
d = ds.dataset(str(PARSED / "sections.parquet"))
parts, n_txt = [], set()
for b in d.to_batches(columns=["work_id", "order", "canonical", "text"], filter=ds.field("work_id").isin(list(IDS))):
    s = b.to_pandas(); n_txt.update(s.work_id)
    s = s[~s.canonical.isin(GB.SKIP_SECTIONS) & s.text.str.contains(r"[A-Z]{1,6}\d{5,10}|PRJ|SRR|ERR", regex=True, na=False)]
    if len(s): parts.append(GB.from_store(s))
objs = pd.read_parquet(PARSED / "objects.parquet", columns=["work_id", "kind", "caption", "text"])
objs = objs[objs.work_id.isin(IDS)]
objs = objs[(objs.caption.fillna("") + objs.text.fillna("")).str.contains(r"[A-Z]{1,6}\d{5,10}|PRJ|SRR", regex=True)]
parts.append(GB.from_store(pd.DataFrame(columns=["work_id", "order", "canonical", "text"]), objs))
ROWS = pd.concat(parts)
ROWS["_r"] = ROWS.role.map({"own": 0, "cited": 1, "unclear": 2})
ROWS = ROWS.sort_values(["oa_id", "accession", "_r"]).drop_duplicates(["oa_id", "accession"]).drop(columns="_r").reset_index(drop=True)
ROWS.to_parquet(OUT / "accession_rows_raw.parquet", index=False)
print(f"full texts read: {len(n_txt):,} | papers with an accession: {ROWS.oa_id.nunique():,} ({ROWS.oa_id.nunique() / max(1, len(n_txt)):.1%})")
print("rows:", len(ROWS), "| by kind:", ROWS.kind.value_counts().to_dict(), "| by role:", ROWS.role.value_counts().to_dict())
display(ROWS.groupby("section").role.value_counts().unstack(fill_value=0))

# %%
# 5 · NCBI: nucleotide summaries (own + unclear accessions; cited too if LOOKUP_CITED) and taxonomy lineages, cached
NC = GB.Ncbi(NCBI_CACHE, ncbi_fetch, api_key=NCBI_KEY)
want = ROWS[ROWS.kind.isin(["nucleotide", "refseq"]) & (ROWS.role.ne("cited") | LOOKUP_CITED)].accession
t0 = time.time()
asked = NC.nucleotides(want)
tax = NC.taxa([v.get("taxid") for v in NC.data["nuc"].values() if v])
print(f"asked NCBI for {asked:,} accessions and {tax:,} taxa in {time.time() - t0:,.0f} s | failed batches: {NC.failed} (asked again next run)")
known = sum(bool(NC.data["nuc"].get(a)) for a in want.unique())
print(f"accessions found in NCBI: {known:,} of {want.nunique():,} ({known / max(1, want.nunique()):.1%})")

# %%
# 6 · Own sequences per paper: groups, GenBank country vs study country, years from collection to deposit to paper
A = GB.settle_roles(GB.annotate(ROWS, NC), YEARS, STUDY)
A.to_parquet(OUT / "accession_rows.parquet", index=False)
SP = GB.per_paper(A, STUDY, sorted(n_txt))
SP["year"] = SP.oa_id.map(YEARS); SP["decade"] = (SP.year // 10 * 10).astype("Int64"); SP["study_income"] = SP.oa_id.map(INC).fillna("")
SP.to_parquet(OUT / "sequences_per_paper.parquet", index=False)
print("roles after the NCBI dates:", A.role_final.value_counts().to_dict(), "| by kind:", A.kind.value_counts().to_dict())
print("not in NCBI (own / unclear nucleotide):", int(A[A.kind.eq("nucleotide") & A.in_ncbi.eq(False)].shape[0]),
      "- mostly accessions released after the lookup (new prefixes) or typos in the paper")
own = A[A.role_final.isin(["own", "own_likely"]) & A.kind.eq("nucleotide")]
print(f"own sequences: {len(own):,} in {own.oa_id.nunique():,} papers | in NCBI {own.in_ncbi.mean():.1%} | "
      f"with a country in GenBank {own.genbank_country.ne('').mean():.1%} | with a host {own.host.ne('').mean():.1%} | "
      f"with a collection date {own.collection_year.notna().mean():.1%}")
print("own sequences by group:"); display(own.group.value_counts().to_frame("sequences").join(own.groupby("group").oa_id.nunique().rename("papers")))
print("share of full-text papers that deposit sequences, by decade / study income group:")
SP["deposits"] = SP.n_own.gt(0)
display(SP.groupby("decade").agg(papers=("oa_id", "size"), deposit=("deposits", "mean")).round(3).T)
display(SP[SP.study_income.ne("")].groupby("study_income").agg(papers=("oa_id", "size"), deposit=("deposits", "mean")).round(3).T)
print("GenBank country vs study country (papers with own sequences):")
display(SP[SP.country_check.ne("")].country_check.value_counts(normalize=True).round(3).to_frame("share"))
MM = SP[SP.country_check.eq("mismatch")].assign(study=lambda d: d.oa_id.map(STUDY))
MM[["oa_id", "study", "genbank_countries", "n_own", "own_groups"]].to_csv(OUT / "sequences_country_mismatch.csv", index=False)
print(f"mismatches -> sequences_country_mismatch.csv ({len(MM)} papers; few sequences = usually cited ones read as own)")
o = own.assign(py=own.oa_id.map(YEARS))
o["collect_to_deposit"] = o.create_year - o.collection_year; o["deposit_to_paper"] = o.py - o.create_year
print("years from collection to deposit / deposit to paper (median, per sequence):",
      o.collect_to_deposit.median(), "/", o.deposit_to_paper.median())
S = own.assign(year=own.oa_id.map(YEARS)).groupby((own.oa_id.map(YEARS) // 5 * 5).rename("period")).agg(
    sequences=("accession", "size"), papers=("oa_id", "nunique"),
    with_country=("genbank_country", lambda s: s.ne("").mean())).round(3)
S.to_csv(OUT / "sequences_by_period.csv"); display(S.T)

# %%
# 7 · Acaricide resistance map (control facts of notebook 13): resistance ratios, efficacy below 95 %, mutations
CTRL = pd.read_parquet(FT / "facts_control_private.parquet")
PAP = pd.DataFrame({"oa_id": sorted(set(CTRL.oa_id))}); PAP["year"] = PAP.oa_id.map(YEARS); PAP["study_countries"] = PAP.oa_id.map(STUDY).fillna("")
RES = RS.results(CTRL, PAP)
RES.to_parquet(OUT / "resistance_results.parquet", index=False)
MAP = RS.resistance_map(RES); MAP.to_csv(OUT / "resistance_map.csv", index=False)
syn = RES[RES["class"].ne("")]
print(f"control results: {len(CTRL):,} from {CTRL.oa_id.nunique():,} papers | synthetic acaricides: {len(syn):,} results, "
      f"{syn.oa_id.nunique():,} papers | country known: {syn.country.ne('').mean():.1%} | tick named: {syn.tick.ne('').mean():.1%}")
print("status of the synthetic-acaricide results:", syn.status.value_counts().to_dict())
display(pd.crosstab(syn["class"], syn.status.replace("", "not classified")))
print("resistance map (country x tick x class), most papers with resistance first:")
display(MAP.head(25))

# %%
# 8 · Your check: 30 papers with accessions (own / cited / unclear) -> sequences_review.xlsx
rng = np.random.default_rng(18)
pool = sorted(A.oa_id.unique())
pick = list(rng.choice(pool, size=min(30, len(pool)), replace=False))
REV = (A[A.oa_id.isin(pick)].groupby(["oa_id", "role_final"])
       .agg(n=("accession", "size"), examples=("accession", lambda s: ", ".join(list(s)[:6])),
            sections=("section", lambda s: ", ".join(sorted(set(s)))), cue=("cue", lambda s: "; ".join(sorted(set(x for x in s if x))[:3])),
            organisms=("organism", lambda s: ", ".join(sorted(set(x for x in s if x))[:4])),
            genbank_countries=("genbank_country", lambda s: ", ".join(sorted(set(x for x in s if x)))))
       .reset_index())
REV["study_countries"] = REV.oa_id.map(STUDY).fillna("")
REV["doi_or_id"] = "https://openalex.org/" + REV.oa_id
for c in ("correct", "fix"): REV[c] = ""
path = OUT / "sequences_review.xlsx"
if path.exists():
    old = pd.read_excel(path).fillna("")
    key = lambda d: d.oa_id + "|" + d.role_final
    m = dict(zip(key(old), old.to_dict("records")))
    for c in ("correct", "fix"):
        REV[c] = [m.get(k, {}).get(c, "") for k in key(REV)]
REV.to_excel(path, index=False)
print(f"{REV.oa_id.nunique()} papers -> {path}  (correct: yes / no for the role; fix: what is wrong)")
