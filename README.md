# Global Tick Research Atlas (GTRA)

An open, deduplicated and enriched map of the world's research on ticks: who studies ticks, where, with whose
money, with what methods, and what the papers report.

**Question behind the atlas:** does global tick research go where ticks and tick-borne diseases do harm, and who
leads it?

> Status: under construction. Release `v1.0` is in preparation.

## Key numbers (OpenAlex run `openalex_2026-11-26`, working version)

| Item | Value |
| --- | --- |
| Records screened by the LLMs | 76,339 |
| Included tick papers (ticks are the subject of study) | 33,259 |
| Papers with a parsed full text | 14,064 (42 %) |
| Screening accuracy (598 records, weighted) | sensitivity 98.9 %, specificity 99.1 % |

## What is inside

- **Corpus** (notebooks 01–05): OpenAlex harvest, deduplication, document types, abstract enrichment, two-model LLM
  screening with re-screening and a weighted validation.
- **Content** (06–16): entities from abstracts; full-text harvest, sections and extraction (facts, occurrence records,
  "first report" claims, host-tick-pathogen network).
- **Equity and context** (17–25): funding and local leadership, sequences deposited and acaricide resistance, research
  gaps and reporting quality, clinical cases, publication profile, author contributions, policy citations, clinical
  trials, patents.
- **Quality** (26–27): precision of every extractor from hand checks; representativeness of the full-text subset and
  correction weights.

## Repository layout

```
src/gtra/          the GTRA code (screening, extraction, equity, funding, validation...)
src/fulltext/      reusable full-text toolkit (harvest, store, section parsing)
notebooks/         Colab notebooks: 01_corpus/ and 05_fulltext/ (generated from the code)
pipeline/          the same notebooks as plain Python scripts (same numbers)
tests/             pytest tests and LLM regression cases
data/              small shared tables used by the notebooks
docs/              PIPELINE.md (run order, cost, state), DATA_MODEL.md (how the release is organised), decisions.md
```

## Quick start

```bash
pip install -e ".[all]"
pytest tests
```

In Colab, run the numbered notebooks in the order of [`docs/PIPELINE.md`](docs/PIPELINE.md), opening them from
GitHub. API keys are read from Colab secrets or environment variables, never from files in this repository.

## Data

The release is organised as linked tables by what one row is (papers, authorships, funding, tick records,
countries, indicators, quality): see [`docs/DATA_MODEL.md`](docs/DATA_MODEL.md); notebook 28 builds it. The full dataset is too large for GitHub and will be published on Zenodo with a DOI for each release. Only
identifiers and openly licensed metadata are shared. Abstracts, full texts, quotes from papers, inferred gender and
ORCID-derived data are not redistributed.

## How to cite

See [`CITATION.cff`](CITATION.cff). A dataset DOI will be added at the v1.0 release.

## Team

Led by Maxime Descartes Mbogning Fonkou (CognosX), with domain expertise from tick researchers in Africa.

## Licence

- Code: MIT (see `LICENSE`)
- Derived data and documentation: CC BY 4.0 (see `DATA_LICENSE`)

## Earlier work

Files from the first build (rule screen, three-model screen, 56,051-paper gold set, engine package, enrichment and
topic notebooks) were removed on 2026-12-08. They are kept on the branch `archive/first-build`.
