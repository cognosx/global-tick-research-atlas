# `fulltext` — full-text toolkit for science-of-science projects

Project-agnostic: nothing here knows about ticks. Give it a table of works and a folder; it downloads the
open full texts once, tells you what is missing and whether that matters, and splits every document into the
same canonical sections for every project.

| Step | Notebook | Module | What you get |
|---|---|---|---|
| 1. Harvest | `notebooks/05_fulltext/08_fulltext_harvest.ipynb` | `store`, `resolve`, `harvest`, `legacy` | raw JATS / PDF / HTML files + `manifest.parquet` |
| 2. Coverage | `09_fulltext_coverage.ipynb` | `coverage` | coverage tables, bias checks, failure reasons, a list to fetch by hand |
| 3. Sections | `10_fulltext_sections.ipynb` | `parse.*` | `documents`, `sections`, `references`, `objects` tables |

## Use it for another project

Change only cell 2 of each notebook: `MAILTO`, `STORE_DIR`, and `load_works()` returning a DataFrame with
`work_id` plus any of `doi`, `pmid`, `pmcid`, `title`, `year`. More identifiers means more coverage; the title is
used to check that each file is the right paper. In code:

```python
from fulltext.store import Store
from fulltext.net import Client
from fulltext import resolve as R, harvest as H
from fulltext.parse import split as SP

store = Store("/path/to/project/fulltext_store", stage="/tmp/ft_stage")
store.register(works)                                   # work_id, doi, pmid, pmcid, title, year
client = Client("you@example.org")
R.resolve(store, client, ["openalex", "idconv", "epmc", "s2", "unpaywall"], "you@example.org", keys)
H.Harvester(store, client, keys, "you@example.org", mode="balanced").run(max_minutes=240)
SP.run(store, "/path/to/project/fulltext_store/parsed", grobid_url=None)
```

## The store

```
<store>/manifest.parquet        one row per work: ids, status, formats, sources, quality, history
<store>/ids.parquet             cached lookups (OpenAlex, Europe PMC, Semantic Scholar, Unpaywall, ...)
<store>/files/<format>/<2 hex>/<key>.<ext>     jats .xml | pdf .pdf | html .html | tei .tei.xml
<store>/inbox/                  files fetched by hand: <work id>.pdf or <DOI with / as _>.pdf
<store>/logs/attempts_*.jsonl   one line per download attempt
<store>/parsed/                 the section tables (step 3)
```

`status`: `ok` (full text stored) · `partial` (only an HTML abstract page or old section JSON) · `no_oa` (no open
copy known) · `failed` (open links known, none gave a valid full text) · `pending` (not tried).

## Design choices

- **Download once, parse many times.** Raw files are kept; parsing is a separate, resumable step, so a better
  parser later never means downloading again.
- **Batch first.** OpenAlex (50 works per call), Europe PMC (50 DOIs per query), Semantic Scholar (500 per call)
  and PMC full text (100 articles per request) before any per-paper call.
- **Best format first, stop early.** JATS > published PDF > accepted PDF > preprint PDF > landing page.
- **Polite and fast.** 16 works in parallel, but at most 2 requests at a time and about 1 per second to any one
  website; APIs have their own limits (`net.HOST_LIMITS`). A site that refuses 25 times in a row without a single
  success is skipped for the rest of the run.
- **Every file is checked.** A PDF must open and hold text (scanned PDFs are flagged), JATS must have a body,
  HTML must hold the full text (not an abstract page, paywall, cookie wall or bot check), and the document must
  match the expected title. The match is language-aware: a translated title is "uncertain", never rejected; a DOI
  found in the text confirms the paper.
- **Drive-safe.** Files are written to local disk and copied to the store in batches with retries; the manifest
  is replaced atomically.
- **Resume anywhere.** `ok` works are skipped; failures are retried in a higher mode or after 14 days.
- **Copyright.** The store is private. Publish only derived fields (section presence, counts, extracted entities).

## Canonical sections (`parse/taxonomy.py`)

front: title, abstract, keywords, highlights · body: introduction, methods, results, results_discussion,
discussion, conclusion, limitations, case_report, other · back: acknowledgements, funding, conflicts,
author_contrib, data_availability, code_availability, ethics, consent, abbreviations, supplementary, appendix,
references. Headings are recognised in English, French, Spanish, Portuguese, Italian and German; a subsection
with a topic heading inherits its parent's label (`inherited = True`).

Parsers: JATS (`parse/jats.py`) > GROBID TEI (`parse/tei.py`, server via `grobid_server.start_local()`) >
PyMuPDF layout (`parse/pdf.py`) > HTML (`parse/html.py`) > old section JSON (`parse/legacy.py`).
