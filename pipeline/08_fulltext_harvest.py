# %% [markdown]
# # 08 · Full-text harvest (reusable for any science-of-science project)
# 
# **What it does.** For a table of works (OpenAlex id, DOI, PMID, PMCID, title, year), it finds open full texts
# and keeps the raw files once, in one store per project, with a manifest that says what was found, where, and how
# good it is. Parsing into sections is a separate notebook (10), so the downloads never have to be redone.
# 
# **Order of work** (cheapest and best first):
# 1. **Old harvests** are imported first: every file is re-checked (format sniffed from the bytes, identity check
#    against the title) and copied into the store, so nothing already downloaded is fetched again.
# 2. **Lookups in batches**: OpenAlex (50 works per call), NCBI ID converter (200 per call), Semantic Scholar
#    (500 per call), then Unpaywall and Europe PMC per DOI. Cached in `ids.parquet`.
# 3. **JATS lane**: PMC in batches of 100 articles per request, then Europe PMC, bioRxiv / medRxiv, preprints
#    whose text Europe PMC holds, and the publishers that serve XML directly (PLOS, Pensoft). Best structure.
# 4. **Web lane**: ranked links per work (published PDF > accepted > preprint > landing page), 16 works in
#    parallel, at most 2 requests at a time per website, stops at the first valid PDF.
# 
# **Server-specific official routes.**
# - *PubMed Central*: efetch (100 articles per request), then the PMC cloud copy (`s3://pmc-oa-opendata`, public,
#   no account; XML and PDF of open-access articles and author manuscripts), the official bulk route since PMC
#   retired its FTP service in August 2026. It also gives the PDF when efetch returns an XML without body.
# - *bioRxiv / medRxiv*: the API gives the version date and the JATS file, but www.biorxiv.org / www.medrxiv.org sit
#   behind a bot wall for scripts. Their official text-mining route is the monthly archive on AWS
#   (`s3://biorxiv-src-monthly`, `s3://medrxiv-src-monthly`, .meca zips with XML + PDF, "requester pays").
#   Add two Colab secrets `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` (an IAM user that can read S3) and the
#   notebook uses it: the month is indexed once (a few cents), then only the needed parts of each zip are read.
#   Europe PMC also holds the text of many bioRxiv / medRxiv preprints (tried first, free).
# - *arXiv*: PDFs from `export.arxiv.org` (the host arXiv asks scripts to use), one request every 3 seconds.
# 
# **Preprint servers.** A work that is itself a preprint, or a published work whose preprint is linked in Europe PMC
# (from Crossref "is preprint of" links), is also tried on its server: bioRxiv and medRxiv (JATS API), Europe PMC
# (full text of preprints it holds), Research Square, SSRN, Preprints.org, Authorea, OSF servers (OSF Preprints,
# AfricArXiv, PsyArXiv, SocArXiv...), EcoEvoRxiv, SciELO Preprints, Zenodo, arXiv, PeerJ Preprints, ARPHA Preprints,
# ScienceOpen, F1000Research / Wellcome Open Research / Open Research Europe, ChemRxiv, TechRxiv, JMIR Preprints.
# A preprint text is marked `version = preprint` in the manifest (it may differ from the published paper).
# 
# **Modes** (`MODE` in cell 2): `fast` (direct PDF links only), `balanced` (adds landing pages, PDF discovery,
# publisher URL rewrites), `max` (adds Crossref, CORE, doi.org pages; retries earlier failures).
# Run `balanced` first, then `max` on what is left.
# 
# **Expected speed and coverage** (live test, 300 random included tick papers, `balanced`, no old files):
# lookups 0.9 min + harvest 2.6 min, i.e. about 85 works per minute; full text for 43% of all works and 68% of
# the open-access ones (gold 82%, diamond 79%, hybrid 69%, green 55%, bronze 29%, closed 1%), every file
# identity-checked. For the ~22,000 works the old harvests did not cover: about 4-5 hours, so one or two sessions.
# 
# Some websites refuse scripted downloads whatever we do (bot protection: SciELO, ScienceDirect, the PMC and
# Europe PMC web pages from some cloud machines). They are skipped after 25 refusals and listed by notebook 09
# for manual download; the APIs (PMC efetch, Europe PMC REST) cover most of the same papers.
# 
# **Quality checks on every file**: a PDF must open and hold text (scanned PDFs are flagged), JATS must have a
# body, an HTML page must hold the full text (not an abstract page, paywall or bot check), and the document must
# match the expected title (language-aware; a DOI in the text confirms it).
# 
# **Resume**: rerun any time. Works already `ok` are skipped; `MAX_MINUTES` stops cleanly and the next run
# continues. Files you get by hand go in `<store>/inbox/` (named `<work id>.pdf` or `<DOI with / as _>.pdf`).
# 
# Full texts are copyrighted: the store stays private; only derived fields are published.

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
# 3 · The store and the works
STORE = Store(STORE_DIR, stage=STAGE_DIR)
CLIENT = Client(MAILTO, user_agent=f"sos-fulltext/{fulltext.__version__} ({PROJECT})")
set_ncbi_key(bool(KEYS.get("NCBI_API_KEY")))
works = load_works()
STORE.register(works)
STORE.verify()          # after a Colab disconnect: works whose file never reached Drive go back to 'pending'
STORE.save()
m = STORE.frame()
print(f"{len(works):,} works | in the store: {len(m):,} | ids: DOI {m.doi.notna().mean():.0%}, "
      f"PMID {m.pmid.notna().mean():.0%}, PMCID {m.pmcid.notna().mean():.0%}")
print(m.status.value_counts().to_string())

# %%
# 4 · Import the old harvests. Runs once: afterwards a marker file makes this cell skip itself
#     (the import reads ~11,000 files from Drive, about 3 hours). FORCE_LEGACY = True to run it again,
#     e.g. after adding a new old folder to LEGACY_DIRS; files already in the store are never copied twice.
FORCE_LEGACY = False
MARK = STORE_DIR / "legacy_import_done.json"
_m = STORE.frame()
_n_leg = int(sum(_m[f"source_{f}"].astype("string").fillna("").str.startswith("legacy").sum()
                 for f in ("jats", "pdf", "html", "legacy_sections")))
if not MARK.exists() and _n_leg and not FORCE_LEGACY:      # imported before this marker existed
    MARK.write_text(json.dumps({"done": "before marker", "files_imported": _n_leg}))
if MARK.exists() and not FORCE_LEGACY:
    print("old harvests already imported:", json.loads(MARK.read_text()))
elif LEGACY_DIRS:
    t = time.time()
    files = LG.scan(LEGACY_DIRS)
    olds = LG.old_manifests(LEGACY_DIRS)
    xwalk = LG.crosswalk(STORE, files.legacy_id.unique(), [olds] + list(LEGACY_ID_TABLES))
    verdicts = LG.import_files(STORE, files, xwalk, olds, workers=8)
    LG.import_sections(STORE, files, xwalk)
    print(f"legacy import: {(time.time() - t) / 60:.1f} min")
    if len(verdicts):
        display(verdicts.groupby(["origin", "kind", "verdict"]).size().unstack(fill_value=0))
    MARK.write_text(json.dumps({"done": time.strftime("%Y-%m-%d %H:%M"), "folders": [str(d) for d in LEGACY_DIRS],
                                "matched_ids": len(xwalk), "files_imported": int((verdicts.verdict == "imported").sum())
                                if len(verdicts) else 0}))
print(STORE.frame().status.value_counts().to_string())

# %%
# 5 · Lookups: identifiers and open-access locations (batched, cached in ids.parquet; 5-30 min the first time).
#     Only services not asked yet run again (a new service added to LOOKUPS runs alone). PMCIDs come from
#     OpenAlex, Europe PMC (by DOI / PMID), NCBI elink (by PMID) and, in max mode, a title search.
#     "preprints": for works still without full text, their preprint (Research Square, bioRxiv, medRxiv,
#     Preprints.org, Authorea, SSRN, OSF servers, SciELO Preprints, Zenodo...) via Europe PMC's links.
REFRESH_LOOKUPS = False     # True to ask the services again (e.g. months later: new OA copies appear)
ids = R.resolve(STORE, CLIENT, LOOKUPS, MAILTO, KEYS, refresh=REFRESH_LOOKUPS, workers=8)
STORE.save()
m = STORE.frame()
print(f"PMCID known for {m.pmcid.notna().mean():.1%} of works | OA status:",
      m.oa_status.value_counts(dropna=False).to_dict())

# %%
# 6 · Harvest (stops cleanly after MAX_MINUTES; rerun to continue)
MECA = None
if RXIV_ARCHIVE == "auto" and KEYS.get("AWS_ACCESS_KEY_ID") and KEYS.get("AWS_SECRET_ACCESS_KEY"):
    try:
        from fulltext.rxiv_meca import Meca
        MECA = Meca(STORE_DIR, KEYS["AWS_ACCESS_KEY_ID"], KEYS["AWS_SECRET_ACCESS_KEY"])
        MECA.month_folder("biorxiv", "2024-01-15")          # one cheap listing: checks the keys
        print("bioRxiv / medRxiv archive: on (AWS requester pays)")
    except Exception as e:
        MECA = None
        print(f"bioRxiv / medRxiv archive: off ({type(e).__name__}: {str(e)[:120]})")
HV = H.Harvester(STORE, CLIENT, KEYS, MAILTO, mode=MODE, workers=WORKERS, meca=MECA)
m = HV.run(max_minutes=MAX_MINUTES)
if HV.blocked:
    print("websites skipped in this run (they refused every request):", sorted(HV.blocked))

# %%
# 7 · Where we stand (details and bias checks: notebook 09)
m = STORE.frame()
ok = m.status.eq("ok")
print(f"full text for {ok.sum():,} of {len(m):,} works ({ok.mean():.1%})")
for k, v in CV.summary(m).items():
    print(f"\n{k}:\n{v.to_string()}")
