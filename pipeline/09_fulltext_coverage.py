# %% [markdown]
# # 09 · Full-text coverage: what we got, what is missing, and is the missing part different?
# 
# Reads the store (no downloading). Answers four questions:
# 1. **How much** full text, in which format, from which kind of source, and how sure we are it is the right paper.
# 2. **Why the rest is missing**: no open copy anywhere, paywall, a website blocking robots, dead links, wrong paper.
# 3. **Is coverage biased?** Coverage by year, open-access status, publisher, language, document type and any
#    column of your own (for ticks: screening layer, study design, country, income group). A covariate with a
#    large spread and a small chi-square p-value means analyses on full text alone would not represent the corpus.
# 4. **What to fetch by hand**: missing works grouped by publisher, with DOI links and the file name to use
#    in the inbox, for someone with library access.

# %%
# 1 · Setup (rerun after every change in the repo: it pulls and reloads the code)
from google.colab import drive, userdata
drive.mount('/content/drive')
!pip -q install pymupdf trafilatura lxml beautifulsoup4 pyarrow requests scipy boto3
import os, sys, importlib, json, time
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra pull -q
sys.path.insert(0, '/content/gtra/src')
from gtra.secrets import load_keys
KEYS = load_keys(["OPENALEX_API_KEY", "NCBI_API_KEY", "S2_API_KEY", "CORE_API_KEY", "GROBID_URL", "HF_TOKEN",
                  "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"])
import fulltext, fulltext.util, fulltext.net, fulltext.store, fulltext.validate, fulltext.resolve
import fulltext.sources, fulltext.harvest, fulltext.legacy, fulltext.coverage, fulltext.rxiv_meca
import fulltext.parse.taxonomy, fulltext.parse.model, fulltext.parse.jats, fulltext.parse.tei
import fulltext.parse.pdf, fulltext.parse.html, fulltext.parse.legacy, fulltext.parse.split
for m in [m for n, m in list(sys.modules.items()) if n.startswith("fulltext")]:
    importlib.reload(m)
from fulltext.store import Store
from fulltext.net import Client, set_ncbi_key
from fulltext import resolve as R, harvest as H, legacy as LG, coverage as CV
from fulltext.parse import split as SP
import pandas as pd, numpy as np
from pathlib import Path
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 80)
print("fulltext toolkit", fulltext.__version__)

# %%
# 2 · Configuration: the ONLY cell to change for another project
PROJECT   = "GTRA ticks"
MAILTO    = "cognosxx@gmail.com"            # sent to the APIs (polite pools); use a project address
ROOT      = Path("/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research")
RUN       = "openalex_2026-11-26"
STORE_DIR = ROOT / "fulltext_store"          # one store per project: raw files + manifest (private)
STAGE_DIR = "/content/_ft_stage"             # local disk; files go to Drive in batches (Drive dislikes many small writes)

def load_works() -> pd.DataFrame:
    """Return the works to cover: work_id + any of doi, pmid, pmcid, title, year (more ids = more coverage).
    For another project, replace this function body (any table with those columns works)."""
    rel = ROOT / "preprocessing_data" / RUN / "entities_full" / "release_v11" / "private" / "papers_full_v11.parquet"
    p = pd.read_parquet(rel, columns=["rec_oa_id", "rec_doi", "rec_pmid", "rec_title", "rec_year"])
    p = p.rename(columns={"rec_oa_id": "work_id", "rec_doi": "doi", "rec_pmid": "pmid", "rec_title": "title", "rec_year": "year"})
    p["work_id"] = p.work_id.astype(str).str.rsplit("/", n=1).str[-1]
    return p

# Older harvests to import first (folders holding raw/, raw2/, sections/ and old manifests). [] = none.
OLD = Path("/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/RESEARCH/TICKS/ticks")
LEGACY_DIRS = [OLD / "fulltext", OLD / "fulltext2", OLD / "fulltext3"]
# Old input tables that map old ids to DOI / PMID (helps when an OpenAlex id changed). [] = none.
LEGACY_ID_TABLES = []      # e.g. [pd.read_parquet(".../screened_llm.parquet", columns=["oa_id", "oa_doi", "oa_pmid"])]

MODE        = "balanced"   # fast | balanced | max   (speed <-> coverage; see the note above)
RXIV_ARCHIVE = "auto"      # bioRxiv / medRxiv official text-mining archive on AWS: "auto" = used when the secrets
                           # AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY exist (requester pays: a few cents), "off"
WORKERS     = 16           # parallel works; each website still gets at most 2 requests at a time
MAX_MINUTES = 240          # time budget for one session; rerun the notebook to continue
LOOKUPS     = {"fast": ["openalex", "idconv", "epmc", "s2"],
               "balanced": ["openalex", "idconv", "epmc", "preprints", "pmclink", "s2", "unpaywall"],
               "max": ["openalex", "idconv", "epmc", "preprints", "pmclink", "title", "s2", "unpaywall", "crossref",
                       "core"]}[MODE]

# %%
# 3 · Load the store and the covariates
STORE = Store(STORE_DIR, stage=None)
m = STORE.frame()
ids = R.load_cache(STORE)
oa = pd.DataFrame([{"work_id": w, "oa_type": (c.get("openalex") or {}).get("type", ""),
                    "language": (c.get("openalex") or {}).get("language", ""),
                    "publisher": CV.publisher_of(STORE.get(w).get("doi"), c)}
                   for w, c in ids.items()])

def load_meta() -> pd.DataFrame:
    """Your own covariates keyed by work_id (optional). For ticks: from the entity release."""
    rel = ROOT / "preprocessing_data" / RUN / "entities_full" / "release_v11" / "private" / "papers_full_v11.parquet"
    cols = ["rec_oa_id", "rec_class", "rec_has_abstract", "rec_language", "study_design", "geo_continents", "geo_income_groups"]
    p = pd.read_parquet(rel, columns=cols).rename(columns={"rec_oa_id": "work_id"})
    p["work_id"] = p.work_id.astype(str).str.rsplit("/", n=1).str[-1]
    p["continent"] = p.geo_continents.astype("string").str.split("|").str[0]
    p["income_group"] = p.geo_income_groups.astype("string").str.split("|").str[0]
    return p.drop(columns=["geo_continents", "geo_income_groups"])

meta = oa.merge(load_meta(), on="work_id", how="outer") if len(oa) else load_meta()
d = CV.joined(m, meta)
print(f"{len(d):,} works | full text {d.covered.mean():.1%}")

# %%
# 4 · What we have
for k, v in CV.summary(m).items():
    print(f"\n{k}:\n{v.to_string()}")

# %%
# 5 · Why the rest is missing
display(CV.failures(m))

# %%
# 6 · Is coverage biased? One line per covariate (sorted by spread), then the detail of the largest ones
COVARIATES = ["year_bin", "oa_status", "oa_type", "language", "rec_class", "rec_has_abstract",
              "study_design", "continent", "income_group", "publisher"]
B = CV.bias(d, COVARIATES)
display(B)
for c in B.covariate.head(4):
    print(f"\n== coverage by {c}")
    display(CV.by_group(d, c))

# %%
# 7 · Coverage over time, by OA status (figure)
import matplotlib.pyplot as plt
t = d.assign(y=pd.to_numeric(d.year, errors="coerce")).query("y >= 1970")
g = t.groupby(["y", t.oa_status.fillna("unknown")]).covered.mean().unstack()
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
t.groupby("y").covered.mean().rolling(3, center=True).mean().plot(ax=ax[0], color="#1f6f8b", lw=2)
ax[0].set(title="Share of works with full text (3-year mean)", xlabel="", ylim=(0, 1))
g[[c for c in ["gold", "diamond", "hybrid", "green", "bronze", "closed"] if c in g]].rolling(3, center=True).mean().plot(ax=ax[1], lw=1.5)
ax[1].set(title="by open-access status", xlabel="", ylim=(0, 1)); ax[1].legend(fontsize=8, frameon=False)
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()

# %%
# 8 · Websites: where downloads succeed and where they are refused
att = STORE.attempts()
if len(att):
    hs = CV.hosts(att)
    print("most refused (candidates for manual download or a later 'max' run):")
    display(hs.sort_values("refused", ascending=False).head(20))
    print("most productive:")
    display(hs.sort_values("success", ascending=False).head(15))

# %%
# 9 · Missing works to fetch by hand (with library access): save to Excel, put the PDFs in <store>/inbox/
ML = CV.manual_list(m, meta[["work_id"] + [c for c in ["rec_class", "study_design"] if c in meta]], ids)
out = STORE_DIR / "coverage"
out.mkdir(exist_ok=True)
ML.to_excel(out / "missing_for_manual_download.xlsx", index=False)
B.to_csv(out / "coverage_bias.csv", index=False)
CV.failures(m).to_csv(out / "coverage_failures.csv", index=False)
print(f"{len(ML):,} missing works with a DOI -> {out / 'missing_for_manual_download.xlsx'}")
display(ML.publisher.value_counts().head(15).rename("missing works by publisher"))
