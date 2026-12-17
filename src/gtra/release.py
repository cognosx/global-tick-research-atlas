"""
GTRA data release: one folder of linked tables, organised by what one row is (see docs/DATA_MODEL.md). No LLM, no API.

    SPECS                 every table of the release: layer, what one row is, key, where it comes from (first file
                          found under PRE), notebook, stage (full / pilot / context), description
    build(pre, harv, auth, screen_final, include_pilot)
                          -> dict name -> DataFrame (core tables are assembled; others are read, cleaned, kept)
    scrub(df)             removes columns that must not be shared (quotes, evidence, abstracts, texts, names of people,
                          ORCID, gender, e-mails, raw affiliations) and text columns longer than MAX_TEXT; lists -> "a|b"
    privacy_check(tables) every problem left (forbidden column, long text, e-mail, ORCID pattern): must be empty to release
    dictionary(tables)    one row per table and one row per column (type, filled share, example, description, source)
    write(tables, out, version)
                          parquet + csv per table, data_dictionary.xlsx, datapackage.json, README.md, manifest.csv,
                          gtra_<version>.duckdb (if duckdb is installed)

Layers: 1_core, 2_content, 3_links, 4_reference, 5_indicators, 6_quality. Every table joins on `oa_id` (papers),
`iso3` (countries), `taxid` (NCBI taxonomy) or `funder_id`.
"""
from __future__ import annotations

import glob
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import screen_llm as G

MAX_TEXT = 400              # characters: longer text columns are dropped (titles stay well under)
MIN_CELL = 10               # aggregate cells built from private data are blanked below this number of papers

_PRIVATE_COL = re.compile(
    r"evidence|quote|snippet|sentence|abstract|full_?text|^text$|_text$|^text_|context|passage|excerpt|"
    r"gender|orcid|e_?mail|author_name|raw_author|first_name|surname|given_name|family_name|"
    r"raw_affiliation|affiliations_raw|^prob_|_private$|reviewer|^note$|^notes$|^fix$|^correct$", re.I)
_SAFE_COL = re.compile(r"^(has_|n_|share_|is_)|_(kind|type|level|class|status|n|count|source|section|year|known|flag)$", re.I)
_ALLOW_LONG = {"title", "conditions", "interventions", "applicants", "funders", "institution_names", "collaborators",
               "patent_title", "trial_title", "paper_title", "cpc", "pub_keys", "jurisdictions", "keywords", "mesh",
               "topics_all", "study_designs", "sdgs", "concepts", "nct_ids", "how", "secondary_ids", "ref_pmids",
               "mesh_major", "funders_openalex", "funder_ids_openalex", "award_ids_openalex", "indexed_in",
               "citations_by_year", "institution_rors", "corresponding_author_ids", "issn", "author_countries_iso2",
               "award_title", "oa_url", "doi", "earlier_papers", "earlier_mentions", "accessions", "deposited", "ranges",
               "coordinates", "altitude", "primers"}
_NO_ORCID_CHECK = re.compile(r"doi|url|issn|isbn|accession", re.I)   # ORCID-shaped digits occur in DOIs and URLs


def _allowed_long(c: str) -> bool:
    """Long text allowed: open metadata and lists of short items; module prefixes in papers (funding_funders) count."""
    return c in _ALLOW_LONG or (c.split("_", 1)[-1] in _ALLOW_LONG and "_" in c)


def _private_name(c: str, s: pd.Series | None = None) -> bool:
    if s is not None and (pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s)):
        return False                                   # a flag or a count is never a quote
    return bool(_PRIVATE_COL.search(str(c))) and not _SAFE_COL.search(str(c))

# Published openly by OpenAlex (CC0) or under an open licence: kept although they look personal or long.
OPEN_ALLOW = {"authorships": {"author_name", "raw_author_name", "orcid", "raw_affiliations", "institution_names"},
              "abstracts_open": {"abstract", "license"}}
OPEN_LICENCES = {"cc-by", "cc0", "public-domain", "pd"}     # abstracts shared only for these (compatible with CC BY 4.0)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_ORCID = re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b")


@dataclass
class Spec:
    name: str
    layer: str
    row: str                      # what one row is
    key: list
    sources: list = field(default_factory=list)     # paths under PRE (glob allowed); first found is used
    notebook: str = ""
    stage: str = "full"           # full / pilot / context
    description: str = ""
    builder: str = ""             # name of a builder function instead of a file
    pilot_folder_is_full: bool = False   # file kept in entities_pilot/ but covering every full text


SPECS = [
    # ---------------------------------------------------------------- 1 core
    Spec("papers", "1_core", "paper", ["oa_id"], [], "01-27", "full",
         "Every included tick paper: bibliographic data, open access, study countries and income group, local "
         "leadership, funding origin, and per-paper flags from every module (prefixed by module).", "papers"),
    Spec("authorships", "1_core", "paper x author (byline order)", ["oa_id", "author_order"], [], "01, 17", "full",
         "Authors of every paper with OpenAlex author ID, position, institutions (ID, ROR, type, country) and "
         "whether they are based in a study country. No names, ORCID or inferred gender.", "authorships"),
    Spec("funding", "1_core", "paper x funder", ["oa_id", "funder_key"],
         ["funding_equity/funding_rows.parquet"], "17", "full",
         "Funders of each paper (OpenAlex and acknowledgements), funder type and country, strict-view flags."),
    Spec("grants", "1_core", "paper x grant", ["oa_id", "award_id"], ["funding_equity/grants_public.parquet"], "17",
         "full", "Grants linked to papers (OpenAlex awards): funder, years, amount, timing relative to publication."),
    Spec("cited_works", "1_core", "paper x cited work", ["oa_id", "cited_oa_id"], [], "01", "full",
         "Reference lists (OpenAlex, CC0): every work a corpus paper cites, and whether it is in the corpus.",
         "cited_works"),
    Spec("authorship_roles", "1_core", "paper x author x role", ["oa_id"],
         ["authorship_private/contributions_private.parquet"], "22", "full",
         "Contribution roles (CRediT) of each author, parsed from the papers' author contribution statements."),
    Spec("paper_roles", "1_core", "paper", ["oa_id"], ["authorship_private/hands_and_minds.parquet"], "22", "full",
         "Who did what (CRediT statements): local or foreign authors per role group (field / lab / resources vs "
         "design / analysis / writing)."),
    # ---------------------------------------------------------------- 2 content (full run first, then pilot)
    *[Spec(f"facts_{k}", "2_content", r, ["oa_id"],
           [f"fulltext_full/facts_{k}_public.parquet", f"entities_pilot/fulltext_facts/facts_{k}.parquet"], "12, 13",
           "full", d, builder="facts_environment" if k == "environment" else "") for k, r, d in [
        ("sampling", "paper", "How ticks were sampled: hosts, methods, places, dates, specimens, lab countries."),
        ("prevalence", "paper x tick x pathogen x test", "Pathogen prevalence in ticks: tested, positive, method."),
        ("infestation", "paper x host x tick", "Tick infestation of hosts: hosts examined, infested, burden."),
        ("lab_work", "paper x step", "Laboratory steps and the country where each was done."),
        ("strains", "paper x strain", "Pathogen strains, genotypes and lineages reported."),
        ("control", "paper x item", "Control studies: acaricide bioassays, resistance genotyping, vaccines, field "
                                    "interventions, biocontrol."),
        ("coinfections", "paper x pathogen combination", "Co-infections in ticks (counts of positive ticks)."),
        ("risk_factors", "paper x factor", "Risk factors with odds or risk ratios and intervals."),
        ("environment", "paper", "Habitats, land use, climate and season of sampling.")]],
    Spec("abstracts_open", "2_content", "paper", ["oa_id"], [], "01", "full",
         "Abstracts of papers published under CC BY, CC0 or public domain only (licence given per row).",
         "abstracts_open"),
    Spec("tick_records", "2_content", "occurrence record (Darwin Core)", ["occurrenceID"],
         ["fulltext_full/world_list/occurrence_dwc_world_list_public.csv", "fulltext_full/occurrence_dwc_*_public.csv",
          "entities_pilot/occurrence_pilot/occurrence_dwc_public.csv"],
         "13, 14", "full", "Tick occurrence records (species, place, date, life stage) in Darwin Core, ready for GBIF."),
    Spec("organism_roles", "2_content", "paper x organism", ["oa_id", "organism"],
         ["fulltext_full/organism_roles_public.parquet"], "13", "full",
         "Every organism named in a paper and its role (studied tick, host, pathogen, symbiont, mentioned)."),
    Spec("network_links", "2_content", "paper x host-tick-pathogen link", ["oa_id"],
         ["fulltext_full/network/network_links_public.csv", "fulltext_full/network_links_public.csv"], "15", "full",
         "Host-tick-pathogen associations with the kind of evidence (detected, tested negative, experimental)."),
    Spec("sequences", "2_content", "paper x accession", ["oa_id", "accession"],
         ["sequences_resistance/accession_rows.parquet"], "18", "full",
         "GenBank / ENA / DDBJ accessions written in papers: deposited by the authors or cited, organism, country."),
    Spec("resistance", "2_content", "result", ["oa_id"], ["sequences_resistance/resistance_results.parquet"], "18",
         "full", "Acaricide resistance results: tick, acaricide class, test, resistance ratio or efficacy, status."),
    Spec("clinical_cases", "2_content", "case or case series", ["oa_id"],
         ["fulltext_full/clinical_*_public.csv", "entities_pilot/clinical_pilot/clinical_public.csv"], "13, 20", "full",
         "Human clinical cases (age band, condition, tick, pathogen, outcome); no identifying details."),
    Spec("research_gaps", "2_content", "gap stated by authors", ["oa_id"],
         ["fulltext_full/gaps_*_public.csv", "entities_pilot/gaps_quality_pilot/gaps_public.csv"], "13, 19", "full",
         "Research gaps the authors state (topic, tick, pathogen, country, open or addressed)."),
    Spec("first_report_claims", "2_content", "claim", ["oa_id"],
         ["fulltext_full/claims_*_public.csv", "entities_pilot/claims_pilot/claims_public.csv"], "13, 16", "full",
         "'First report' and 'new species' claims and whether earlier reports were cited."),
    Spec("reporting_quality", "2_content", "paper", ["oa_id"],
         ["fulltext_full/reporting_checklist.parquet", "entities_pilot/gaps_quality_pilot/reporting_checklist.parquet"],
         "13, 19", "full", "Reporting checklist: location, dates, specimens, sequences shared, ethics, permits."),
    Spec("statements", "2_content", "paper", ["oa_id"], ["funding_equity/statement_flags.parquet"], "17", "full",
         "Ethics, permits, data availability and conflict-of-interest statements found in full texts."),
    Spec("rules_per_paper", "2_content", "paper", ["oa_id"],
         ["fulltext_full/facts_rules.parquet", "entities_pilot/fulltext_facts/facts_rules.parquet"], "12", "full",
         "Rule-based items from full texts (every parsed full text): genes, primers, coordinates, permits, data links, "
         "figure kinds.", pilot_folder_is_full=True),
    Spec("identification_keys", "2_content", "paper x key", ["oa_id"],
         ["publication_profile/identification_keys.parquet"], "21", "full",
         "Identification keys used to identify ticks (standardised name, year)."),
    Spec("tested_absent", "2_content", "paper x tick x pathogen tested negative", ["oa_id"],
         ["publication_profile/tested_absent_public.csv"], "21", "full", "Pathogens tested for and not found."),
    Spec("keywords", "2_content", "paper x keyword", ["oa_id"], ["entities_full/keywords.parquet"], "07", "full",
         "Author keywords (PubMed / Europe PMC)."),
    # entities from titles + abstracts of every included paper (notebook 07, public layer: no text from the papers)
    *[Spec(f"abstract_{k}", "2_content", r, ["oa_id"],
           [f"entities_full/release_*/public/paper_{k}_full_*.parquet", f"entities_full/release_*/public/paper_{k}*.parquet"],
           "07", "full", d) for k, r, d in [
        ("organisms", "paper x organism", "Ticks, hosts, pathogens and other organisms named in title / abstract, "
                                          "resolved to NCBI taxonomy, with their role."),
        ("places", "paper x place", "Countries and places of the study named in title / abstract."),
        ("periods", "paper x period", "Study years and seasons named in title / abstract."),
        ("drivers", "paper x driver", "Drivers discussed (climate, land use, hosts, trade...)."),
        ("control", "paper x control tool", "Control tools and outcomes named in title / abstract."),
        ("relations", "paper x relation", "Relations stated in title / abstract (pathogen in tick, tick on host...).")]],
    # ---------------------------------------------------------------- 3 links
    Spec("clinical_trials", "3_links", "trial", ["nct_id"], ["clinical_trials/trials_all.parquet",
                                                             "clinical_trials/trials.parquet"], "24", "context",
         "ClinicalTrials.gov trials on tick-borne diseases and tick bites, and trials cited by number in papers."),
    Spec("trial_paper_links", "3_links", "trial x paper", ["nct_id", "oa_id"], ["clinical_trials/trial_paper_links.parquet"],
         "24", "context", "Links between trials and corpus papers (number written in the paper, or PMID in the record)."),
    Spec("trial_ids_in_papers", "3_links", "paper x registry number", ["oa_id", "trial_id"],
         ["clinical_trials/trial_ids_in_papers.parquet"], "24", "context", "Trial registry numbers written in papers."),
    Spec("patent_families", "3_links", "patent family", ["family"], ["patents/patent_families.parquet"], "25", "context",
         "Patent families on ticks and tick-borne diseases (Lens.org / Google Patents)."),
    Spec("patent_paper_links", "3_links", "patent family x paper", ["family", "oa_id"],
         ["patents/patent_paper_links.parquet"], "25", "context", "Patents citing corpus papers."),
    Spec("policy_citations", "3_links", "policy document x paper", ["oa_id"], ["policy_citations/policy_citations.parquet"],
         "23", "context", "Policy and guideline documents citing corpus papers."),
    # ---------------------------------------------------------------- 4 reference
    Spec("countries", "4_reference", "country", ["iso3"], [], "17", "full",
         "Countries: ISO3, name, continent, UN region, World Bank income group.", "countries"),
    Spec("world_list_hard_ticks", "4_reference", "hard-tick species", ["name"],
         ["fulltext_full/world_list/world_list_hard_ticks.parquet"], "30", "full",
         "World list of hard ticks with their countries (Guglielmone, Nava & Robbins 2023, Zootaxa 5251; GBIF "
         "checklist doi:10.15468/2b9vbx, CC0)."),
    Spec("tick_name_check", "6_quality", "tick name", ["name"], ["fulltext_full/world_list/tick_names_world_list.csv"],
         "30", "full", "Every tick name of the atlas against the world list: valid / synonym / genus / soft tick / "
         "not listed, with the valid name."),
    Spec("tick_taxa", "4_reference", "tick name", ["taxid", "name"], ["lexicon/taxa_lexicon.parquet"], "06", "full",
         "Tick names (accepted and synonyms) with NCBI taxonomy IDs.", "tick_taxa"),
    Spec("funders", "4_reference", "funder", ["funder_key"], [], "17", "full",
         "Funders found in the corpus: name, ID, country, type, papers.", "funders"),
    Spec("taxa_in_corpus", "4_reference", "organism", ["taxid"], ["entities_full/release_*/public/ref_taxa_*.csv"], "07",
         "full", "Every organism found in the corpus with its NCBI taxonomy (rank, lineage, kind)."),
    Spec("vocabulary", "4_reference", "term", [], ["entities_full/release_*/public/ref_vocabulary_*.csv"], "07", "full",
         "Controlled vocabulary of the abstract dataset (study designs, drivers, control tools, habitats...)."),
    Spec("curated_names", "4_reference", "name decision", [], ["entities_full/release_*/public/ref_curated_names_*.csv"],
         "07", "full", "Names decided by hand (abbreviations, misspellings, vernacular names) and their resolution: "
         "`name` as the literature writes it, `accepted_name` as NCBI / GBIF / ICTV writes it today when it differs."),
    Spec("journals", "4_reference", "journal", ["journal"], ["publication_profile/journals.csv"], "21", "full",
         "Journals of the corpus: papers, open access, DOAJ, APC, regional journal."),
    # ---------------------------------------------------------------- 5 indicators
    Spec("country_year", "5_indicators", "study country x year", ["iso3", "year"], [], "17, 21, 22, 27", "full",
         "Ready-made indicators per study country and year (output, leadership, funding, open access, women "
         "authors as aggregates, full-text coverage).", "country_year"),
    Spec("country_profiles", "5_indicators", "study country", ["iso3"], [], "all", "full",
         "One row per study country: totals over all years and the main tick species.", "country_profiles"),
    Spec("species_profiles", "5_indicators", "tick species", ["species"], [], "13, 14", "full",
         "One row per tick species: papers, records, countries, years.", "species_profiles"),
    Spec("women_authors", "5_indicators", "group (income / continent / decade)", ["by", "group"],
         ["authorship_private/women_first_last_by_*_AGGREGATE.csv"], "22", "full",
         "Women as first and last authors (inferred gender, aggregates only; read with the coverage columns).",
         "women_authors"),
    # ---------------------------------------------------------------- 6 quality
    Spec("screening_accuracy", "6_quality", "metric", [], ["screening/gtra_v1_validation_metrics_final.csv",
                                                          "screening/gtra_v1_validation_metrics.csv"], "05", "full",
         "Screening validation (598 records, weighted to the corpus)."),
    Spec("extraction_accuracy", "6_quality", "extractor x stratum", [], [], "26", "full",
         "Precision of each extractor from hand checks (paper-level bootstrap intervals).", "extraction_accuracy"),
    Spec("fulltext_coverage", "6_quality", "covariate x level", [], ["fulltext_representativeness/coverage_by_level.csv"],
         "27", "full", "Share of papers with a full text by decade, open access, language, region..."),
    Spec("fulltext_balance", "6_quality", "covariate x level", [], ["fulltext_representativeness/balance_oa.csv",
                                                                   "fulltext_representativeness/balance.csv"], "27",
         "full", "Full-text subset vs corpus before / after weighting (standardised differences)."),
]
SPEC = {s.name: s for s in SPECS}

# columns of the core tables explained once (others: "from <file>, notebook <n>")
COLUMN_DOCS = {
    "oa_id": "OpenAlex work ID (W...), the key of every paper table", "doi": "DOI", "pmid": "PubMed ID",
    "title": "Title (OpenAlex, CC0)", "year": "Publication year", "type": "OpenAlex work type",
    "language": "Language of the paper", "journal": "Journal or source", "publisher": "Publisher",
    "cited_by": "Citations in OpenAlex at harvest", "fwci": "Field-weighted citation impact",
    "oa_status": "OpenAlex open-access status", "retracted": "Retracted (OpenAlex)",
    "subfield": "OpenAlex subfield", "field": "OpenAlex field",
    "study_countries": "Countries where the study was done (ISO3, | separated)",
    "study_income": "World Bank income group of the study country (blank if several or unknown)",
    "study_continent": "Continent of the study country", "local_first": "First author based in a study country",
    "local_last": "Last author based in a study country", "local_any": "At least one author based in a study country",
    "no_author_in_study_country": "No author based in a study country (among papers whose authors all have a known "
    "country)", "local_in_field_lab_roles": "A local author did fieldwork, lab work or provided resources",
    "local_in_design_analysis_roles": "A local author did conception, analysis, writing, supervision or funding",
    "foreign_in_design_analysis_roles": "A foreign author did conception, analysis, writing, supervision or funding",
    "local_only_in_field_lab_roles": "Local authors only in field / lab / resources roles; design, analysis and "
    "writing all by foreign authors", "funding_origin": "domestic / foreign_only / "
    "foreign_and_international / international_only (funders vs study country)",
    "has_fulltext": "A full text was parsed", "ft_weight": "Weight that makes full-text papers stand for the corpus",
    "iso3": "ISO 3166 alpha-3 country code", "taxid": "NCBI taxonomy ID", "author_id": "OpenAlex author ID (A...)",
    "author_order": "Position in the byline (1 = first)", "is_local": "Author based in a study country of the paper",
}

# Per-paper equity columns get plain factual names in the release: labels such as "parachute" are kept for aggregate
# tables (country, income group, decade), never next to named authors.
NEUTRAL = {"parachute": "no_author_in_study_country", "local_hands": "local_in_field_lab_roles",
           "local_minds": "local_in_design_analysis_roles", "foreign_minds": "foreign_in_design_analysis_roles",
           "local_hands_foreign_minds": "local_only_in_field_lab_roles"}


def neutral_names(d: pd.DataFrame) -> pd.DataFrame:
    """Renames per-paper equity flags (also with a module prefix such as roles_) to factual names."""
    ren = {}
    for c in d.columns:
        for old, new in NEUTRAL.items():
            if c == old or (c.endswith("_" + old) and c[: -len(old) - 1] in {"roles", "equity", "funding"}):
                ren[c] = c[: -len(old)] + new if c != old else new
    return d.rename(columns=ren)


_BASE = {"oa_id": "oa_id", "oa_doi": "doi", "oa_pmid": "pmid", "oa_title": "title", "oa_year": "year",
         "oa_type": "type", "oa_language": "language", "oa_journal": "journal", "oa_issn_l": "issn_l",
         "oa_publisher": "publisher", "oa_source_type": "source_type", "oa_cited_by_count": "cited_by",
         "oa_fwci": "fwci", "oa_citation_pct": "citation_percentile", "oa_oa_status": "oa_status",
         "oa_license": "license", "oa_apc_list_usd": "apc_list_usd", "oa_is_retracted": "retracted",
         "oa_field": "field", "oa_subfield": "subfield", "oa_topic": "topic", "oa_authors_count": "n_authors_all",
         "oa_countries": "author_countries_iso2",
         # all other CC0 OpenAlex metadata
         "oa_issn": "issn", "oa_volume": "volume", "oa_issue": "issue", "oa_first_page": "first_page",
         "oa_last_page": "last_page", "oa_source_id": "source_id", "oa_source_in_doaj": "in_doaj",
         "oa_apc_paid_usd": "apc_paid_usd", "oa_is_oa": "is_oa", "oa_oa_url": "oa_url", "oa_status": "pub_status",
         "oa_has_pdf": "has_pdf_openalex", "oa_any_repository_has_fulltext": "repository_has_fulltext",
         "oa_top1pct": "top1pct", "oa_top10pct": "top10pct", "oa_referenced_works_count": "n_references",
         "oa_counts_by_year": "citations_by_year", "oa_domain": "domain", "oa_topic_id": "topic_id",
         "oa_topics_all": "topics_all", "oa_keywords": "keywords", "oa_mesh": "mesh", "oa_mesh_major": "mesh_major",
         "oa_concepts": "concepts", "oa_sdgs": "sdgs", "oa_study_designs": "study_designs",
         "oa_funders": "funders_openalex", "oa_funder_ids": "funder_ids_openalex", "oa_award_ids": "award_ids_openalex",
         "oa_n_awards": "n_awards_openalex", "oa_indexed_in": "indexed_in", "oa_locations_count": "n_locations",
         "oa_corresponding_author_ids": "corresponding_author_ids", "oa_institution_rors": "institution_rors",
         "oa_created_date": "openalex_created", "oa_updated_date": "openalex_updated", "oa_is_xpac": "is_xpac"}

# per-paper module tables merged into `papers`: (path under PRE, prefix, notebook)
PAPER_MODULES = [
    ("doc_types/doc_types.parquet", "doctype_", "02b"),
    ("entities_full/release_v11/public/papers_full_v11.parquet", "abs_", "07"),
    ("funding_equity/equity_per_paper.parquet", "", "17"),
    ("publication_profile/profile_per_paper.parquet", "", "21"),
    ("funding_equity/funding_per_paper_strict.parquet", "funding_", "17"),
    ("funding_equity/equity_funding_per_paper_strict.parquet", "", "17"),
    ("funding_equity/equity_funding_per_paper.parquet", "", "17"),
    ("funding_equity/grants_per_paper.parquet", "grants_", "17"),
    ("sequences_resistance/sequences_per_paper.parquet", "seq_", "18"),
    ("publication_profile/identification_keys_per_paper.parquet", "idkey_", "21"),
    ("authorship_private/hands_and_minds.parquet", "roles_", "22"),
    ("policy_citations/policy_per_paper.parquet", "policy_", "23"),
    ("clinical_trials/trials_per_paper.parquet", "trial_", "24"),
    ("patents/patents_per_paper_details.parquet", "patent_", "25"),
    ("fulltext_representativeness/fulltext_weights_oa.parquet", "", "27"),
    ("fulltext_representativeness/fulltext_weights.parquet", "", "27"),
]


# ---------------------------------------------------------------------------------------------------- helpers
def _find(pre: Path, patterns) -> Path | None:
    for pat in patterns:
        hits = sorted(glob.glob(str(pre / pat)))
        if hits:
            return Path(hits[-1])
    return None


def _read(p: Path) -> pd.DataFrame:
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    if p.suffix == ".csv":
        return pd.read_csv(p, low_memory=False)
    if p.suffix in (".xlsx", ".xls"):
        return pd.read_excel(p)
    raise ValueError(p)


def _is_text(x: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(x) or pd.api.types.is_string_dtype(x)


def _flat(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return "|".join("" if x is None else str(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False, default=str)
    return v


def scrub(df: pd.DataFrame, allow=()) -> tuple[pd.DataFrame, list[str]]:
    """Drops private / long-text columns; flattens lists. Returns (table, dropped columns)."""
    d = df.copy()
    drop = [c for c in d.columns if _private_name(c, d[c]) and c not in allow]
    d = d.drop(columns=drop)
    for c in d.columns:
        if _is_text(d[c]):
            if d[c].map(lambda v: isinstance(v, (list, tuple, np.ndarray, dict))).any():
                d[c] = d[c].map(_flat)
            s = d[c].dropna().astype(str)
            if not _allowed_long(c) and c not in allow and len(s) and s.str.len().quantile(0.95) > MAX_TEXT:
                drop.append(c)
    d = d.drop(columns=[c for c in drop if c in d.columns])
    if "oa_id" in d:
        d["oa_id"] = d.oa_id.map(G.short_id)
    return d, drop


def _merge_module(papers: pd.DataFrame, df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if "oa_id" not in df:
        return papers
    d, _ = scrub(df)
    d = d.drop_duplicates("oa_id")
    d = d.rename(columns={c: (prefix + c if prefix and not c.startswith(prefix) else c) for c in d.columns if c != "oa_id"})
    d = d[["oa_id"] + [c for c in d.columns if c != "oa_id" and c not in papers.columns]]
    return papers.merge(d, on="oa_id", how="left") if d.shape[1] > 1 else papers


# ---------------------------------------------------------------------------------------------------- builders
def build_papers(pre: Path, harv: Path, include_ids: set, log: dict) -> pd.DataFrame:
    import pyarrow.parquet as pq
    have = set(pq.read_schema(harv).names)
    W = pd.read_parquet(harv, columns=[c for c in _BASE if c in have])
    W["oa_id"] = W.oa_id.map(G.short_id)
    W = W[W.oa_id.isin(include_ids)].drop_duplicates("oa_id").rename(columns=_BASE)
    for c in ("doi", "pmid"):
        if c in W:
            W[c] = W[c].astype(str).str.replace(r"^https?://(dx\.)?doi\.org/", "", regex=True).str.replace(
                r"^https?://pubmed\.ncbi\.nlm\.nih\.gov/", "", regex=True).replace({"None": "", "nan": ""})
    used = []
    for rel, prefix, nb in PAPER_MODULES:
        p = pre / rel
        if p.exists():
            before = W.shape[1]
            W = _merge_module(W, _read(p), prefix)
            used.append(f"{rel} (+{W.shape[1] - before} columns)")
    if "weight" in W and "ft_weight" not in W:
        W = W.rename(columns={"weight": "ft_weight"})
    W = W.drop(columns=[c for c in ("cell", "cell_level", "oa_year") if c in W])
    log["papers"] = used
    return W.reset_index(drop=True)


def build_authorships(auth: Path, papers: pd.DataFrame) -> pd.DataFrame:
    from . import equity as Q
    keep = ["oa_id", "author_order", "author_position", "author_id", "author_name", "raw_author_name", "orcid",
            "is_corresponding", "countries", "institution_ids", "institution_names", "institution_rors",
            "institution_types", "institution_countries", "raw_affiliations"]
    import pyarrow.parquet as pq
    A = pd.read_parquet(auth, columns=[c for c in keep if c in set(pq.read_schema(auth).names)])
    A["oa_id"] = A.oa_id.map(G.short_id)
    A = A[A.oa_id.isin(set(papers.oa_id))].copy()
    A["countries_iso3"] = A.countries.fillna("").map(lambda s: "|".join(sorted({Q.to_iso3(c) for c in s.split("|") if c} - {""})))
    A = A.drop(columns=["countries"])
    if "raw_affiliations" in A:                       # as printed in the paper (OpenAlex, CC0); e-mails masked
        A["raw_affiliations"] = A.raw_affiliations.fillna("").astype(str).str.replace(_EMAIL, "[e-mail]", regex=True)
    for c in ("author_name", "raw_author_name"):
        if c in A:
            A[c] = A[c].fillna("").astype(str).str.replace(_EMAIL, "[e-mail]", regex=True)
    if "orcid" in A:
        A["orcid"] = A.orcid.fillna("").astype(str).str.replace(r"^https?://orcid\.org/", "", regex=True)
    if "study_countries" in papers:
        sc = dict(zip(papers.oa_id, papers.study_countries.fillna("").astype(str)))
        A["is_local"] = [bool(set(a.split("|")) & set(sc.get(w, "").split("|")) - {""}) if sc.get(w) else None
                         for w, a in zip(A.oa_id, A.countries_iso3)]
    return A.reset_index(drop=True)


def build_references(harv: Path, ids: set) -> pd.DataFrame:
    R = pd.read_parquet(harv, columns=["oa_id", "oa_referenced_works"])
    R["oa_id"] = R.oa_id.map(G.short_id)
    R = R[R.oa_id.isin(ids)].drop_duplicates("oa_id")
    R["cited_oa_id"] = R.oa_referenced_works.fillna("").astype(str).str.split("|")
    R = R.explode("cited_oa_id")
    R = R[R.cited_oa_id.ne("")][["oa_id", "cited_oa_id"]].drop_duplicates()
    R["cited_in_corpus"] = R.cited_oa_id.isin(ids)
    return R.reset_index(drop=True)


def build_abstracts_open(harv: Path, ids: set) -> pd.DataFrame:
    A = pd.read_parquet(harv, columns=["oa_id", "oa_abstract", "oa_license"])
    A["oa_id"] = A.oa_id.map(G.short_id)
    A = A[A.oa_id.isin(ids)].drop_duplicates("oa_id")
    lic = A.oa_license.fillna("").astype(str).str.lower().str.strip()
    A = A[lic.isin(OPEN_LICENCES) & A.oa_abstract.fillna("").astype(str).str.len().gt(50)]
    A["oa_abstract"] = A.oa_abstract.astype(str).str.replace(_EMAIL, "[e-mail]", regex=True)   # masked (allowed by CC BY)
    return A.rename(columns={"oa_abstract": "abstract", "oa_license": "license"}).reset_index(drop=True)


def build_countries(income: dict) -> pd.DataFrame:
    import pycountry
    try:
        import country_converter as coco
        cc = coco.CountryConverter()
    except Exception:
        cc = None
    rows = []
    for c in pycountry.countries:
        r = {"iso3": c.alpha_3, "iso2": c.alpha_2, "name": c.name, "income_group": income.get(c.alpha_3, "")}
        if cc is not None:
            r["continent"] = cc.convert(c.alpha_3, src="ISO3", to="continent", not_found="")
            r["un_region"] = cc.convert(c.alpha_3, src="ISO3", to="UNregion", not_found="")
        rows.append(r)
    rows.append({"iso3": "XKX", "iso2": "XK", "name": "Kosovo", "income_group": income.get("XKX", ""), "continent": "Europe",
                 "un_region": "Southern Europe"})
    return pd.DataFrame(rows)


def build_tick_taxa(lex: pd.DataFrame) -> pd.DataFrame:
    d = lex.copy()
    if "facet" in d:
        d = d[d.facet.astype(str).str.lower().isin({"tick", "tick_taxa", "ticks"})]
    keep = [c for c in ("taxid", "name", "name_class", "rank", "accepted", "level") if c in d]
    return d[keep].drop_duplicates().reset_index(drop=True)


def build_environment(tables: dict) -> pd.DataFrame | None:
    """facts_environment = the env_ columns of facts_sampling (one row per paper), moved out of facts_sampling."""
    sp = tables.get("facts_sampling")
    if sp is None or not len(sp):
        return None
    env = [c for c in sp.columns if c.startswith("env_")]
    if not env:
        return None
    d = sp[["oa_id"] + env].rename(columns={c: c[4:] for c in env})
    d = d[d.drop(columns="oa_id").replace("", pd.NA).notna().any(axis=1)]
    tables["facts_sampling"] = sp.drop(columns=env)
    return d.reset_index(drop=True)


def build_funders(funding: pd.DataFrame) -> pd.DataFrame:
    if funding is None or not len(funding):
        return pd.DataFrame(columns=["funder_key"])
    f = funding.copy()
    name = next((c for c in ("funder_name", "funder", "name") if c in f), None)
    fid = next((c for c in ("funder_id", "funder_ror", "funder_registry_id") if c in f), None)
    if name is None:
        return pd.DataFrame(columns=["funder_key"])
    f["funder_key"] = f[fid].fillna("").astype(str).where(f[fid].fillna("").astype(str).ne(""), f[name].astype(str)) \
        if fid else f[name].astype(str)
    agg = {"funder_name": (name, "first"), "papers": ("oa_id", "nunique")}
    for c in ("funder_country", "funder_iso3", "funder_type", "type"):
        if c in f:
            agg[c] = (c, lambda s: s.dropna().astype(str).mode().iloc[0] if s.notna().any() else "")
    return f.groupby("funder_key").agg(**agg).reset_index().sort_values("papers", ascending=False)


def _explode_countries(papers: pd.DataFrame) -> pd.DataFrame:
    p = papers[papers.get("study_countries", pd.Series("", index=papers.index)).fillna("").astype(str).ne("")].copy()
    p["iso3"] = p.study_countries.astype(str).str.split("|")
    p = p.explode("iso3")
    p["fraction"] = 1 / p.groupby("oa_id").iso3.transform("size")
    return p[p.iso3.ne("")]


def _share(s: pd.Series):
    s = pd.to_numeric(s.map(lambda x: 1.0 if x is True else 0.0 if x is False else x), errors="coerce")
    return s.mean() if s.notna().any() else np.nan


def build_country_year(papers: pd.DataFrame, gender: pd.DataFrame | None = None) -> pd.DataFrame:
    p = _explode_countries(papers)
    if not len(p):
        return pd.DataFrame(columns=["iso3", "year"])
    g = p.groupby(["iso3", "year"])
    out = pd.DataFrame({"papers": g.oa_id.nunique(), "papers_fractional": g.fraction.sum().round(2)})
    for col, name in (("local_first", "share_local_first"), ("local_last", "share_local_last"),
                      ("parachute", "share_parachute"), ("has_fulltext", "share_fulltext")):
        if col in p:
            out[name] = g[col].apply(_share).round(3)
    if "funding_origin" in p:
        fo = p[p.funding_origin.fillna("").ne("")]
        out["share_foreign_only_funding"] = fo.groupby(["iso3", "year"]).funding_origin.apply(lambda s: s.eq("foreign_only").mean()).round(3)
    if "oa_route" in p:
        out["share_diamond_oa"] = g.oa_route.apply(lambda s: s.eq("diamond").mean()).round(3)
        out["share_closed"] = g.oa_route.apply(lambda s: s.eq("closed").mean()).round(3)
    if "fwci" in p:
        out["mean_fwci"] = g.fwci.mean().round(3)
    if gender is not None and len(gender) and "first_gender" in gender:
        gg = p[["oa_id", "iso3", "year"]].merge(gender[["oa_id", "first_gender", "last_gender"]], on="oa_id")
        for pos in ("first", "last"):
            k = gg[gg[f"{pos}_gender"].isin(["F", "M"])]
            t = k.groupby(["iso3", "year"])[f"{pos}_gender"].agg(n="size", women=lambda s: s.eq("F").mean())
            t.loc[t.n < MIN_CELL, "women"] = np.nan                     # aggregate only, small cells blanked
            out[f"share_women_{pos}_author"] = t.women.round(3)
            out[f"n_known_{pos}_author"] = t.n.where(t.n >= MIN_CELL)
    return out.reset_index()


def build_country_profiles(papers: pd.DataFrame, countries: pd.DataFrame, records: pd.DataFrame | None) -> pd.DataFrame:
    p = _explode_countries(papers)
    if not len(p):
        return pd.DataFrame(columns=["iso3"])
    g = p.groupby("iso3")
    out = pd.DataFrame({"papers": g.oa_id.nunique(), "papers_fractional": g.fraction.sum().round(1),
                        "first_year": g.year.min(), "last_year": g.year.max()})
    for col in ("local_first", "local_last", "parachute", "has_fulltext"):
        if col in p:
            out[f"share_{col}"] = g[col].apply(_share).round(3)
    if "funding_origin" in p:
        out["share_foreign_only_funding"] = p[p.funding_origin.fillna("").ne("")].groupby("iso3").funding_origin.apply(
            lambda s: s.eq("foreign_only").mean()).round(3)
    if records is not None and len(records):
        sp = next((c for c in ("scientificName", "species", "tick_species") if c in records), None)
        cc = next((c for c in ("countryCode", "iso3", "country") if c in records), None)
        if sp and cc:
            r = records[[sp, cc]].dropna()
            r[cc] = r[cc].astype(str).map(lambda c: c if len(c) == 3 else _iso3(c))
            top = r.groupby(cc)[sp].agg(lambda s: "; ".join(s.value_counts().head(5).index))
            out["top_tick_species"] = top
    out = out.reset_index()
    return out.merge(countries[["iso3", "name", "continent", "income_group"]], on="iso3", how="left") if len(countries) else out


def _iso3(c):
    from . import equity as Q
    return Q.to_iso3(c) or c


def build_species_profiles(records: pd.DataFrame | None) -> pd.DataFrame:
    if records is None or not len(records):
        return pd.DataFrame(columns=["species"])
    sp = next((c for c in ("scientificName", "species", "tick_species") if c in records), None)
    if sp is None:
        return pd.DataFrame(columns=["species"])
    r = records.copy()
    pid = next((c for c in ("oa_id", "associatedReferences", "references", "work_id") if c in r), None)
    cc = next((c for c in ("countryCode", "iso3", "country") if c in r), None)
    yr = next((c for c in ("year", "eventYear") if c in r), None)
    if yr is None and "eventDate" in r:
        r["year"] = pd.to_numeric(r.eventDate.astype(str).str[:4], errors="coerce"); yr = "year"
    g = r.groupby(sp)
    out = pd.DataFrame({"records": g.size()})
    if pid:
        out["papers"] = g[pid].nunique()
    if cc:
        out["countries"] = g[cc].nunique()
        out["country_list"] = g[cc].agg(lambda s: "|".join(sorted(set(s.dropna().astype(str)))))
    if yr:
        out["first_year"], out["last_year"] = g[yr].min(), g[yr].max()
    return out.reset_index().rename(columns={sp: "species"}).sort_values("records", ascending=False)


def build_women_authors(pre: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(glob.glob(str(pre / "authorship_private/women_first_last_by_*_AGGREGATE.csv"))):
        by = re.search(r"by_(.+?)_AGGREGATE", p).group(1)
        d = pd.read_csv(p)
        d = d.rename(columns={d.columns[0]: "group"})
        d["group"] = d["group"].astype(str)
        d.insert(0, "by", by)
        if "papers" in d:
            d = d[d.papers >= MIN_CELL]
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["by", "group"])


def build_extraction_accuracy(pre: Path) -> pd.DataFrame:
    p = pre / "validation" / "accuracy.xlsx"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_excel(p, sheet_name="by_stratum")
    return d[d.get("checked", pd.Series(0, index=d.index)) > 0].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------- assemble
def build(pre, harv, auth, screen_final, include_pilot: bool = False, income: dict | None = None,
          only=None, open_data: bool = True) -> tuple[dict, pd.DataFrame]:
    """Returns (tables, manifest). Pilot files are used only with include_pilot=True (marked stage='pilot').
    open_data=True keeps what OpenAlex publishes openly (author names, ORCID, affiliations as printed, e-mails masked)
    and abstracts of CC BY / CC0 / public-domain papers; False gives the stricter release (IDs only, no abstracts)."""
    pre, harv, auth = Path(pre), Path(harv), Path(auth)
    scr = pd.read_parquet(screen_final, columns=["oa_id", "gtra_include"])
    ids = set(scr[scr.gtra_include.fillna(False).astype(bool)].oa_id.map(G.short_id))
    tables, man, log = {}, [], {}
    want = [s for s in SPECS if only is None or s.name in only]
    # files first (funding is needed by the funders builder)
    for s in want:
        if s.builder:
            continue
        srcs = s.sources if include_pilot or s.pilot_folder_is_full else [x for x in s.sources if "entities_pilot" not in x]
        p = _find(pre, srcs)
        if p is None:
            man.append({"table": s.name, "layer": s.layer, "rows": 0, "status": "missing", "source": "", "stage": s.stage})
            continue
        stage = "pilot" if "entities_pilot" in str(p) and not s.pilot_folder_is_full else s.stage
        d, dropped = scrub(_read(p), allow=OPEN_ALLOW.get(s.name, set()) if open_data else ())
        if "oa_id" in d:
            d = d[d.oa_id.isin(ids) | d.oa_id.isna()] if s.layer == "2_content" else d
        tables[s.name] = d
        man.append({"table": s.name, "layer": s.layer, "rows": len(d), "columns": d.shape[1], "status": "ok",
                    "source": str(p.relative_to(pre)), "stage": stage, "dropped_columns": "|".join(dropped)})
    # builders
    income = income or {}
    records = tables.get("tick_records")
    if any(s.name == "papers" for s in want) or only is None:
        tables["papers"] = build_papers(pre, harv, ids, log)
    papers = tables.get("papers")
    gender = None
    gp = pre / "authorship_private" / "gender_positions_private.parquet"
    if gp.exists():
        gender = pd.read_parquet(gp, columns=None)
        gender["oa_id"] = gender.oa_id.map(G.short_id)
    lexs = sorted((pre / "lexicon").glob("taxa_lexicon*.parquet"), key=lambda q: q.stat().st_mtime)
    lexp = lexs[-1] if lexs else pre / "lexicon" / "taxa_lexicon.parquet"
    builders = {
        "authorships": lambda: build_authorships(auth, papers) if auth.exists() and papers is not None else None,
        "countries": lambda: build_countries(income),
        "cited_works": lambda: build_references(harv, ids),
        "abstracts_open": lambda: build_abstracts_open(harv, ids) if open_data else None,
        "tick_taxa": lambda: build_tick_taxa(pd.read_parquet(lexp)) if lexp.exists() else None,
        "funders": lambda: build_funders(tables.get("funding")),
        "country_year": lambda: build_country_year(papers, gender) if papers is not None else None,
        "country_profiles": lambda: build_country_profiles(papers, tables.get("countries", pd.DataFrame()), records)
        if papers is not None else None,
        "species_profiles": lambda: build_species_profiles(records),
        "women_authors": lambda: build_women_authors(pre),
        "extraction_accuracy": lambda: build_extraction_accuracy(pre),
        "facts_environment": lambda: build_environment(tables),
    }
    order = ["facts_environment", "countries", "authorships", "cited_works", "abstracts_open", "tick_taxa", "funders", "country_year", "country_profiles", "species_profiles",
             "women_authors", "extraction_accuracy"]
    for name in order:
        s = SPEC[name]
        if only is not None and name not in only:
            continue
        d = builders[name]()
        if d is None or not len(d):
            man.append({"table": name, "layer": s.layer, "rows": 0, "status": "missing", "source": "built", "stage": s.stage})
            continue
        if s.layer != "5_indicators":
            d, dropped = scrub(d, allow=OPEN_ALLOW.get(name, set()) if open_data else ())
        else:
            dropped = []
        tables[name] = d
        man.append({"table": name, "layer": s.layer, "rows": len(d), "columns": d.shape[1], "status": "ok",
                    "source": "built", "stage": s.stage, "dropped_columns": "|".join(dropped)})
    if papers is not None:
        man.append({"table": "papers", "layer": "1_core", "rows": len(papers), "columns": papers.shape[1], "status": "ok",
                    "source": "built: harvest + " + "; ".join(log.get("papers", [])), "stage": "full", "dropped_columns": ""})
    for name in list(tables):
        if SPEC.get(name) is not None and SPEC[name].layer != "5_indicators":
            tables[name] = neutral_names(tables[name])
    M = pd.DataFrame(man)
    for i, r in M.iterrows():                         # a builder may have moved columns (facts_environment)
        if r.status == "ok" and r.table in tables:
            M.loc[i, ["rows", "columns"]] = [len(tables[r.table]), tables[r.table].shape[1]]
    M["order"] = M.table.map({s.name: i for i, s in enumerate(SPECS)})
    return tables, M.sort_values("order").drop(columns="order").reset_index(drop=True)


def privacy_check(tables: dict, open_data: bool = True) -> pd.DataFrame:
    probs = []
    for name, d in tables.items():
        ok = OPEN_ALLOW.get(name, set()) if open_data else set()
        for c in d.columns:
            if c in ok:
                if _is_text(d[c]) and d[c].dropna().astype(str).str.contains(_EMAIL).any():
                    probs.append({"table": name, "column": c, "problem": "e-mail address"})
                continue
            if _private_name(c, d[c]) and SPEC.get(name, Spec(name, "", "", [])).layer != "5_indicators":
                probs.append({"table": name, "column": c, "problem": "private column name"})
            if _is_text(d[c]):
                s = d[c].dropna().astype(str)
                if not len(s):
                    continue
                smp = s.sample(min(len(s), 5000), random_state=1)
                if not _allowed_long(c) and s.str.len().max() > 2 * MAX_TEXT:
                    probs.append({"table": name, "column": c, "problem": f"text up to {s.str.len().max()} characters"})
                if smp.str.contains(_EMAIL).any():
                    probs.append({"table": name, "column": c, "problem": "e-mail address"})
                if smp.str.contains(_ORCID).any() and not _NO_ORCID_CHECK.search(c):
                    probs.append({"table": name, "column": c, "problem": "ORCID-like identifier"})
    return pd.DataFrame(probs, columns=["table", "column", "problem"])


def _ftype(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_integer_dtype(s):
        return "integer"
    if pd.api.types.is_float_dtype(s):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "string"


def dictionary(tables: dict, manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    src = dict(zip(manifest.table, manifest.source))
    stage = dict(zip(manifest.table, manifest.stage))
    T, C = [], []
    for s in SPECS:
        if s.name not in tables:
            continue
        d = tables[s.name]
        T.append({"table": s.name, "layer": s.layer, "one_row_is": s.row, "key": ", ".join(s.key), "rows": len(d),
                  "columns": d.shape[1], "stage": stage.get(s.name, s.stage), "notebook": s.notebook,
                  "description": s.description, "source": src.get(s.name, "")})
        for c in d.columns:
            x = d[c]
            ex = x.dropna()
            C.append({"table": s.name, "column": c, "type": _ftype(x), "filled": round(x.notna().mean(), 3),
                      "example": str(ex.iloc[0])[:60] if len(ex) else "",
                      "description": COLUMN_DOCS.get(c, f"from {src.get(s.name, 'built')} (notebook {s.notebook})")})
    return pd.DataFrame(T), pd.DataFrame(C)


def _readme(version: str, TD: pd.DataFrame, date: str) -> str:
    lines = [f"# Global Tick Research Atlas (GTRA) — data release {version}", "", f"Built {date}. Licence: CC BY 4.0. "
             "Code: https://github.com/cognosx/global-tick-research-atlas", "",
             "Every table joins on `oa_id` (OpenAlex work ID) for papers, `iso3` for countries, `taxid` for NCBI "
             "taxonomy. Tables marked *pilot* come from a sample of papers, not the whole corpus.", "",
             "| Layer | Table | One row is | Rows | Stage |", "| --- | --- | --- | --- | --- |"]
    for r in TD.itertuples(index=False):
        lines.append(f"| {r.layer} | `{r.table}` | {r.one_row_is} | {r.rows:,} | {r.stage} |")
    lines += ["", "## Start here", "", "- `1_core/papers`: one row per paper with the flags of every module.",
              "- `5_indicators/country_profiles` and `country_year`: ready-made figures per country.",
              "- `6_quality/`: how far to trust each column.", "- `data_dictionary.xlsx`: every column explained.", "",
              "```python", "import duckdb", f"con = duckdb.connect('gtra_{version}.duckdb')",
              "con.sql('select study_income, avg(local_first::int) from papers group by 1')", "```", "",
              "## What is included from open sources", "", "All OpenAlex metadata (CC0): titles, authors with names, "
              "ORCID iDs and affiliations as printed (e-mail addresses masked), institutions, keywords, MeSH, topics, "
              "funders, reference lists, citations by year. Abstracts only of papers published under CC BY, CC0 or "
              "public domain (`2_content/abstracts_open`, licence per row).", "",
              "## Intended use", "", "Per-paper fields describe where authors were based and which roles they "
              "took (`no_author_in_study_country`, `local_only_in_field_lab_roles`). They are facts about papers, not "
              "judgements about people. Please use them for aggregate analyses (countries, income groups, periods, "
              "topics) and do not rank or single out named researchers or institutions.", "",
              "## Not included", "", "Abstracts of other papers, full texts, and quotes or evidence sentences from papers "
              "(copyright); inferred gender per person (privacy: aggregates only, at least "
              f"{MIN_CELL} papers per cell); raw exports of licensed databases.", ""]
    return "\n".join(lines)


def write(tables: dict, manifest: pd.DataFrame, out, version: str, date: str, duck: bool = True) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    TD, CD = dictionary(tables, manifest)
    res = []
    for s in SPECS:
        if s.name not in tables:
            continue
        d = tables[s.name].copy()
        for c in d.columns:                            # mixed types (e.g. 2010 and "high") -> text, else Arrow refuses
            if d[c].dtype == object and d[c].dropna().map(type).nunique() > 1:
                d[c] = d[c].map(lambda v: v if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
        folder = out / s.layer
        folder.mkdir(exist_ok=True)
        d.to_parquet(folder / f"{s.name}.parquet", index=False)
        d.to_csv(folder / f"{s.name}.csv", index=False)
        res.append({"name": s.name, "path": f"{s.layer}/{s.name}.csv", "format": "csv", "mediatype": "text/csv",
                    "description": s.description, "schema": {
                        "fields": [{"name": c, "type": _ftype(d[c])} for c in d.columns],
                        **({"primaryKey": s.key} if s.key and all(k in d for k in s.key)
                           and d.drop_duplicates(s.key).shape[0] == len(d) else {})}})
    with pd.ExcelWriter(out / "data_dictionary.xlsx") as xw:
        TD.to_excel(xw, sheet_name="tables", index=False)
        CD.to_excel(xw, sheet_name="columns", index=False)
    manifest.to_csv(out / "manifest.csv", index=False)
    (out / "datapackage.json").write_text(json.dumps({
        "name": f"gtra-{version.lower().replace('.', '-')}", "title": "Global Tick Research Atlas", "version": version,
        "created": date, "licenses": [{"name": "CC-BY-4.0", "path": "https://creativecommons.org/licenses/by/4.0/"}],
        "homepage": "https://github.com/cognosx/global-tick-research-atlas", "resources": res}, indent=1))
    (out / "README.md").write_text(_readme(version, TD, date))
    if duck:
        try:
            import duckdb
            dbp = out / f"gtra_{version}.duckdb"
            if dbp.exists():
                dbp.unlink()
            con = duckdb.connect(str(dbp))
            for s in SPECS:
                if s.name in tables:
                    con.execute(f'create table "{s.name}" as select * from read_parquet(?)',
                                [str(out / s.layer / f"{s.name}.parquet")])
            con.close()
        except ImportError:
            pass
    return out
