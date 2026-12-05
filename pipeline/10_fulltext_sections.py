# %% [markdown]
# # 10 · Split full texts into sections (reusable for any science-of-science project)
# 
# Every stored document is split into **canonical sections** with the same labels for every project:
# 
# | group | labels |
# |---|---|
# | front | title, abstract, keywords, highlights |
# | body | introduction, methods, results, results_discussion, discussion, conclusion, limitations, case_report, other |
# | back | acknowledgements, funding, conflicts, author_contrib, data_availability, code_availability, ethics, consent, abbreviations, supplementary, appendix, references |
# 
# Subsections inherit their parent's label ("2.3 Tick collection" under "Materials and methods" -> methods);
# the column `inherited` says so. Headings are recognised in English, French, Spanish, Portuguese, Italian and German.
# 
# **Parsers, best first** (the best one each work's files allow; a missing abstract is filled from another):
# 1. **JATS** (PMC, Europe PMC, bioRxiv): real section tags, typed back matter, structured funders and references.
# 2. **GROBID** (PDF -> TEI): set up in cell 3 (local server in Colab, or your `GROBID_URL` secret). The TEI is
#    kept in the store, so GROBID never runs twice on the same PDF.
# 3. **PyMuPDF layout parser** (PDF, no server needed): fonts, bold, numbering, two-column order, running
#    headers removed, table cells kept out of headings.
# 4. **HTML** (trafilatura main content), 5. **old section JSON** from earlier harvesters.
# 
# **Outputs** (private, next to the store): `documents.parquet` (one row per work: parser, quality flags
# has_methods / has_results / has_funding / has_data_availability..., abstract, funders), `sections.parquet`,
# `references.parquet` (with DOIs), `objects.parquet` (tables as TSV, figure captions).
# Resumable: works already split with the same parser version are skipped.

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
# 3 · GROBID (recommended for PDFs). "auto": your GROBID_URL secret if it answers (a sleeping Hugging Face Space is
#     woken; HF_TOKEN is sent for a private Space), else a server started in this Colab (Java 17 installed if
#     needed; first time 10-15 min). "secret" | "local" | "off" (PyMuPDF only: fast, a bit less precise).
USE_GROBID = "auto"
from fulltext import grobid_server as GS
importlib.reload(GS)
GROBID, GROBID_TOKEN = GS.connect(KEYS, USE_GROBID)
print("GROBID:", GROBID or "not used: PDFs go to the PyMuPDF layout parser")

# %%
# 4 · Split (resumable; ~0.2 s per JATS/PDF without GROBID, 1-3 s per PDF with GROBID)
STORE = Store(STORE_DIR, stage=STAGE_DIR)
OUT = STORE_DIR / "parsed"
STRATEGY = "first_good"      # or "best": run every parser the files allow and keep the best score (slower)
# with GROBID, PDFs that an earlier run split with PyMuPDF (no GROBID then) are split again with GROBID
REDO = ("pymupdf",) if GROBID else ()
T = SP.run(STORE, OUT, grobid_url=GROBID, grobid_token=GROBID_TOKEN, workers=4 if GROBID else 2, chunk=500,
           strategy=STRATEGY, redo_parsers=REDO)

# %%
# 5 · How well did it split?
D = pd.read_parquet(OUT / "documents.parquet")
Sx = pd.read_parquet(OUT / "sections.parquet", columns=["work_id", "canonical", "inherited", "n_chars", "source"])
print(D.parser.value_counts().to_string(), "\n")
flags = [c for c in D.columns if c.startswith("has_")]
display(D.groupby("parser")[flags + ["q_score"]].mean().round(3))
print("\nshare of works with each section type:")
display((Sx.groupby("canonical").work_id.nunique() / D.work_id.nunique()).sort_values(ascending=False).round(3).to_frame("works"))

# %%
# 6 · Look at one document (change WORK)
WORK = D.sort_values("q_score").work_id.iloc[len(D) // 2]
S1 = pd.read_parquet(OUT / "sections.parquet", filters=[("work_id", "==", WORK)])
print(D.set_index("work_id").loc[WORK, ["parser", "title", "q_score"]].to_string())
for r in S1.itertuples():
    print(f"  L{r.level} {r.canonical:18s}{'*' if r.inherited else ' '} {str(r.heading)[:60]:60s} {r.n_chars:>7,}")

# %%
# 7 · Ready-made text blocks for extraction: methods + results per work (and abstract when OpenAlex had none)
def block(kinds, max_chars=20000):
    s = pd.read_parquet(OUT / "sections.parquet", columns=["work_id", "order", "canonical", "heading", "text"])
    s = s[s.canonical.isin(kinds)].sort_values(["work_id", "order"])
    s["block"] = "## " + s.heading.fillna("").astype(str) + "\n" + s.text.fillna("").astype(str)
    return s.groupby("work_id")["block"].agg(lambda b: "\n\n".join(b)[:max_chars])

BLOCKS = pd.DataFrame({"methods": block(["methods"]), "results": block(["results", "results_discussion"]),
                       "back": block(["funding", "data_availability", "ethics", "conflicts", "author_contrib"], 6000)})
BLOCKS = BLOCKS.join(D.set_index("work_id")[["abstract", "parser", "q_score"]], how="right")
BLOCKS.to_parquet(OUT / "text_blocks.parquet")
print(f"text blocks for {len(BLOCKS):,} works -> {OUT / 'text_blocks.parquet'}")
print({c: int(BLOCKS[c].notna().sum()) for c in ["methods", "results", "back", "abstract"]})
