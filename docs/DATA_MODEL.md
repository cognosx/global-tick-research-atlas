# GTRA data model

The atlas is released as linked tables organised by **what one row is**, not by the notebook that made them.
Notebook 28 (`src/gtra/release.py`) builds the release from the outputs of notebooks 01–27.

## Principles

1. **One row = one thing**: a paper, an author in a paper, a funder of a paper, a tick record, a country-year.
2. **Shared keys**: `oa_id` (OpenAlex work ID) for papers, `iso3` for countries, `taxid` (NCBI taxonomy) for
   organisms, `funder_key` for funders, `nct_id` for trials, `family` for patent families.
3. **Long format** for everything a paper reports (one row per item), so tables can be filtered and summed.
4. **Provenance everywhere**: each content table keeps where an item came from (abstract / full text / rule / LLM,
   prompt version, section) and the `manifest.csv` names the source file of every table.
5. **Two formats**: Parquet for analysts, CSV for everyone; plus one DuckDB file with every table.
6. **Quality travels with the data**: precision per extractor, full-text coverage and weights are tables of their own.
7. **Versioned releases** on Zenodo (v1.0, v1.1, …) with a DOI and a changelog; a *preview* may include pilot tables
   (marked `stage = pilot`).

## Layers

| Folder | Table | One row is | Key | From notebook |
| --- | --- | --- | --- | --- |
| `1_core` | `papers` | paper | `oa_id` | 01–27 (merged, module columns prefixed) |
| | `authorships` | paper x author (name, ORCID, institutions, affiliation as printed) | `oa_id`, `author_order` | 01, 17 |
| | `cited_works` | paper x cited work (reference list) | `oa_id`, `cited_oa_id` | 01 |
| | `authorship_roles` | paper x author x role (CRediT) | `oa_id` | 22 |
| | `funding` | paper x funder | `oa_id`, funder | 17 |
| | `grants` | paper x grant | `oa_id`, `award_id` | 17 |
| | `paper_roles` | paper | `oa_id` | 22 |
| `2_content` | `abstracts_open` | paper under CC BY / CC0 / public domain | `oa_id` | 01 |
| | `facts_*` (sampling, prevalence, infestation, lab_work, strains, control, coinfections, risk_factors, environment) | item reported | `oa_id` + item | 12, 13 |
| | `tick_records` | occurrence (Darwin Core) | `occurrenceID` | 13, 14 |
| | `organism_roles`, `network_links` | paper x organism / link | `oa_id` | 13, 15 |
| | `sequences`, `resistance` | accession / result | `oa_id` | 18 |
| | `clinical_cases`, `research_gaps`, `first_report_claims` | case / gap / claim | `oa_id` | 13, 16, 19, 20 |
| | `reporting_quality`, `statements`, `rules_per_paper` | paper | `oa_id` | 12, 13, 17, 19 |
| | `identification_keys`, `tested_absent`, `keywords` | item | `oa_id` | 07, 21 |
| | `abstract_organisms`, `abstract_places`, `abstract_periods`, `abstract_drivers`, `abstract_control`, `abstract_relations` | item named in title / abstract (all 33,259 papers) | `oa_id` | 07 |
| `3_links` | `clinical_trials`, `trial_paper_links`, `trial_ids_in_papers` | trial / link | `nct_id`, `oa_id` | 24 |
| | `patent_families`, `patent_paper_links` | family / link | `family`, `oa_id` | 25 |
| | `policy_citations` | document x paper | `oa_id` | 23 |
| `4_reference` | `countries` | country | `iso3` | built |
| | `tick_taxa` | tick name | `taxid`, `name` | lexicon (06) |
| | `funders`, `journals` | funder / journal | `funder_key` / `journal` | 17, 21 |
| | `taxa_in_corpus`, `vocabulary`, `curated_names` | organism / term / name decision | `taxid` | 07 |
| `5_indicators` | `country_year` | study country x year | `iso3`, `year` | built |
| | `country_profiles`, `species_profiles` | country / species | `iso3` / `species` | built |
| | `women_authors` | group | `by`, `group` | 22 (aggregates) |
| `6_quality` | `screening_accuracy`, `extraction_accuracy`, `fulltext_coverage`, `fulltext_balance` | metric | — | 05, 26, 27 |

## Who starts where

| Who | Entry point |
| --- | --- |
| Researchers | `gtra_<version>.duckdb`, or `papers` + one content table |
| Funders, ministries | `country_profiles`, `country_year` |
| Grant writers (gaps) | `research_gaps` filtered by country, tick, pathogen |
| Biodiversity databases | `tick_records` (Darwin Core, ready for GBIF) |
| Everyone | `README.md` and `data_dictionary.xlsx` |

## What is shared from open sources

Everything OpenAlex publishes openly (CC0): titles, DOIs, journals, authors with names, ORCID iDs and affiliations
as printed in the paper (e-mail addresses masked), institutions, countries, keywords, MeSH, topics, concepts, SDGs,
funders and awards, reference lists, citations by year. Abstracts only of papers published under CC BY, CC0 or
public domain (licence given per row; compatible with the CC BY 4.0 release). Trials (ClinicalTrials.gov, public
domain), GenBank accessions and NCBI taxonomy are public.

## What is never released

- Abstracts of other papers, full texts, quotes and evidence sentences (copyright): items are located by section.
- Inferred gender per person: only aggregates with at least 10 papers per cell.
- Raw exports of licensed databases, and data whose licence forbids redistribution (e.g. Overton policy records).

`release.scrub` removes such columns and any other text column longer than 400 characters; `release.privacy_check`
must return nothing before a release is written. `OPEN_DATA = False` in notebook 28 gives a stricter release
(IDs only, no names, no abstracts).
