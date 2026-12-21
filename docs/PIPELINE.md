# Current pipeline (GTRA v1, OpenAlex run `openalex_2026-11-26`)

This is the build used for the papers. The first build (56,051-paper gold set, 2026-11-25) and its notebooks are on
the branch `archive/first-build`.

Every notebook below is generated from code in `src/gtra/` and mirrored as a plain script in `pipeline/` (same
number). Open notebooks **from GitHub** in Colab (File > Open notebook > GitHub): a notebook saved back from Colab
can overwrite a newer version. Paths: `ROOT` = `.../ticks_research`, `PRE` = `ROOT/preprocessing_data/openalex_2026-11-26`.
Keys come from Colab secrets only (see `src/gtra/secrets.py` for the accepted names).

Cost: **free** = no paid API; **LLM** = paid language-model calls (estimate printed before running);
**key** = needs an access key or account.

| # | Notebook | What | Cost | Output (under `PRE` unless noted) | State 2026-12-08 |
| --- | --- | --- | --- | --- | --- |
| 01 | `01_corpus/01_OpenAlexHarvester_Ticks_v2` | Harvest: title + abstract + keywords search; works, authorships, awards | free | `ROOT/data_raw/<run>/A_ticks/` | done |
| 02 | `01_corpus/02_dedupe_v4` | Deduplication (OpenAlex only) | free | `dedupe/` | done |
| 02b | `01_corpus/02b_document_types` | Document types, two levels | LLM | `doc_types/` | done |
| 02c | `01_corpus/02c_abstract_enrichment` | Missing abstracts from every free database | free | `abstracts/` | done |
| 03 | `01_corpus/03_screen_llm_v2` | LLM screening (`gtra-screen-v1`, two models) | LLM | `screening/` | done |
| 03b | `01_corpus/03b_rescreen_uncertain` | Second pass on uncertain records | LLM | `screening/` | done |
| 03c | `01_corpus/03c_rescreen_new_abstracts` | Re-screen records that gained an abstract | LLM | `screening/works_screened_final.parquet` | done |
| 04 | `01_corpus/04_record_kind_recall_audit` | Record kinds + recall audit | LLM | `screening/` | done |
| 05 | `01_corpus/05_validation_screening` | Screening validation (598 records, weighted metrics) | free | `screening/gtra_v1_validation_*` | done |
| 06 | `01_corpus/06_entities_pilot` | Entity extraction pilot (abstracts) | LLM | `entities_pilot/` | done |
| 07 | `01_corpus/07_entities_full` | Entities on all included papers (abstracts) | LLM | `entities_full/` | done |
| 08 | `05_fulltext/08_fulltext_harvest` | Full-text harvest (open copies) | free | `ROOT/fulltext_store/` | done |
| 09 | `05_fulltext/09_fulltext_coverage` | Coverage, reasons missing, list to fetch by hand | free | `ROOT/fulltext_store/` | done |
| 10 | `05_fulltext/10_fulltext_sections` | Split full texts into sections | free | `ROOT/fulltext_store/parsed/` | done |
| 11 | `01_corpus/11_fulltext_extraction_pilot` | What full text adds to abstracts (200 papers) | LLM | `entities_pilot/fulltext_pilot/` | done; **check sheets** |
| 12 | `01_corpus/12_fulltext_facts_pilot` | Facts: prevalence, sampling, lab location, control, environment, risk factors (+ rules: genes, permits, data links) | LLM | `entities_pilot/fulltext_facts/` | **rerun** (facts v8) |
| 13 | `01_corpus/13_fulltext_full_run` | Full-text extraction, all papers (6 prompts); start with `LIMIT = 1000` | LLM (~15M input tokens per 1,000) | `fulltext_full/` | **not started** |
| 14 | `01_corpus/14_occurrence_pilot` | Occurrence records (species x place x date x stage) | LLM | `entities_pilot/occurrence_pilot/` | done (pilot); **check sheet** |
| 15 | `01_corpus/15_host_tick_pathogen_network` | Host-tick-pathogen network with evidence | LLM | `fulltext_full/network/` | after 13 |
| 16 | `01_corpus/16_claims_pilot` | "First report" claims + citation check | LLM | `entities_pilot/claims_pilot/` | **rerun** (citation check); **check sheet** |
| 17 | `01_corpus/17_funding_equity` | Funding, funder types, local leadership, "parachute" science, grants and timing | free (LLM optional) | `funding_equity/` | **rerun** cells 8f, 9; **check sheet** |
| 18 | `01_corpus/18_sequences_resistance` | GenBank accessions (own / cited), acaricide resistance map | free (NCBI key) | `sequences_resistance/` | done; **check sheet** |
| 19 | `01_corpus/19_gaps_quality_pilot` | Research gaps + reporting checklist (pilot) | LLM | `entities_pilot/gaps_quality_pilot/` | done; **check sheet** |
| 20 | `01_corpus/20_clinical_pilot` | Clinical cases + co-infections (pilot) | LLM | `entities_pilot/clinical_pilot/` | done; **check sheet** |
| 21 | `01_corpus/21_publication_profile` | Open access and fees, journals, language, citations, identification keys | free | `publication_profile/` | **to run** |
| 22 | `01_corpus/22_authorship_private` | Author contributions; women first / last authors (PRIVATE) | free | `authorship_private/` | **to run** |
| 23 | `01_corpus/23_policy_citations` | Papers cited in policy documents (OpenAlex proxy; Overton with key) | free / key | `policy_citations/` | **to run** |
| 24 | `01_corpus/24_clinical_trials` | ClinicalTrials.gov trials, registry numbers in papers, links | free | `clinical_trials/` | **to run** |
| 25 | `01_corpus/25_patents` | Patents (Lens.org and / or Google Patents BigQuery) | key | `patents/` | **needs** `LENS_TOKEN` or `GCP_PROJECT` |
| 26 | `01_corpus/26_validation` | Precision of every extractor from the check sheets | free | `validation/` | after sheets |
| 27 | `05_fulltext/27_fulltext_representativeness` | Full-text subset vs corpus; correction weights | free | `fulltext_representativeness/` | **to run** (after 17, 18) |
| 28 | `01_corpus/28_data_release` | Assemble the release: linked tables, data dictionary, datapackage, DuckDB, zip | free | `ROOT/release/gtra_<version>/` | **to run** (preview now; v1.0 after 13) |
| 29 | `01_corpus/29_drive_inventory` | Every file on the Drive: notebook, kind, purpose, size, rows; check-sheet progress | free | `inventory/` | **to run** |
| 30 | `01_corpus/30_tick_names_world_list` | Tick names and ranges against the world list of hard ticks (Guglielmone et al. 2023, GBIF CC0); out-of-range records to review | free | `fulltext_full/world_list/` | **to run** (after 13) |
| 31 | `01_corpus/31_language_recall_probe` | Word "tick" in 24 more languages: records with no Block A term and not harvested, screened with the corpus prompt (recall gap per language) | LLM (small) | `language_probe/` | **to run** |
| 32 | `01_corpus/32_review_sheets` | Blind second-coder screening sheet (150 of the 598) + kappa; fresh random sample of 100 full-run papers (not pilot) with one tab per extractor and a coordinates tab | free | `screening/`, `fulltext_full/fresh_check/` | **to run** |

## Suggested order from here

1. Free, now: **17** (cells 8f, 9) → **27** → **21**, **22**, **23**, **24**.
2. **12** (facts v8 regression + rerun on the 200 pilot papers) → **16** (citation check).
3. **13** with `LIMIT = 1000` → audit → full run → **15** → rerun **27** (weights for the full run).
4. Fill the check sheets (notebooks 11, 12, 14, 16, 17, 18, 19, 20, 25) → **26** after each one.
5. **25** once a Lens token or a Google Cloud project is set.

## Inputs from the first build

Notebook 22 reads the gender cache made by the first build's `05_gender_enrichment` notebook (on the Drive; the
notebook itself is on the branch `archive/first-build`). Notebooks 03 and 04 compare with `data/gold/gold_included_ids.parquet`.

`13_fulltext_full_run` also writes `name_variants_to_review.xlsx`: curated names that look like
spellings of one organism (plural, case, ae/oe, a one-letter typo, an older name), each cluster marked `surface`
(mergeable), `numbered` (the paper's own label -- never merged) or `mixed` (the model reads the papers and proposes).
Nothing from it is applied to the lexicon without a curator's answer.
