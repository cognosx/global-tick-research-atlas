# Data

Small tables read by the current notebooks. Every table joins on the OpenAlex work ID (`oa_id`, e.g. `W2755950973`).
No abstracts, full texts or quotes are shared.

| File | What it is | Used by |
| --- | --- | --- |
| `gold/gold_included_ids.parquet` | IDs of the papers included by the first build (56,051), kept as a comparison set | notebooks 03, 04 |
| `lexicon/curated_additions.csv` | Tick names added by hand to the taxon lexicon | `src/gtra/taxa_lexicon.py` |
| `validation/gtra_v1_validation_labels.parquet` | Human labels of the 598-record screening validation (no abstracts) | notebooks 03b, 05 |

Older tables (first-build validation sheets, topics, GBD, World Bank, GBIF, funder lists) are on the branch
`archive/first-build`.
