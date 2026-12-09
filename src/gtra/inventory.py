"""
Inventory of every file the pipeline left on the Drive: what it is, which notebook made it, what kind of file it is.
No LLM, no API.

    scan(root, big_dir=500)   walks ROOT (data_raw, preprocessing_data, fulltext_store, release): one row per file
                              (folders with more than `big_dir` files, e.g. downloaded PDFs, become one summary row);
                              size, date, rows / columns of parquet files (from their metadata, no full read)
    describe(df)              adds notebook, kind and purpose from CATALOG (first matching pattern), and flags:
                              older_version (same file, older prompt version), duplicate_name, unknown
    summaries(df)             by folder, by notebook, by kind

Kinds: raw (harvest / downloads: never shared as is), result (a table to analyse), result_private (contains quotes,
names or inferred gender: stays private), public (made to be shared), review_sheet (for you to fill), cache (LLM / API
answers: keep, they make reruns free), test (regression checks), report, reference, release, log.
"""
from __future__ import annotations

import fnmatch
import os
import re
import time
from pathlib import Path

import pandas as pd

# (pattern on the path relative to ROOT, notebook, kind, purpose). First match wins: specific patterns first.
CATALOG = [
    # ------------------------------------------------------------------ generic kinds (by name)
    ("*/regression_*", "", "test", "Regression check results of a prompt version (all cases must pass)"),
    ("*llm_cache*", "", "cache", "Saved LLM answers: keep, they make reruns free"),
    ("*/seg_*.jsonl", "03", "cache", "Screening answers saved in segments (LLM cache)"),
    ("*screen_cache*", "03", "cache", "Screening answers (LLM cache)"),
    ("*/lookups/*", "", "cache", "Saved API answers (PubTator, PubMed / Europe PMC terms, NCBI names, Crossref...)"),
    # ------------------------------------------------------------------ 01 harvest
    ("data_raw/*/A_ticks/works.parquet", "01", "raw", "OpenAlex harvest: one row per work, every field (incl. abstracts)"),
    ("data_raw/*/A_ticks/authorships.parquet", "01", "raw", "OpenAlex harvest: one row per work x author (names, ORCID, institutions)"),
    ("data_raw/*/A_ticks/awards.parquet", "01", "raw", "OpenAlex harvest: one row per work x award"),
    ("data_raw/*/A_ticks/*", "01", "raw", "OpenAlex harvest: parts / pages / log"),
    ("data_raw/*/B_*", "01", "raw", "Recall probe: pathogen / disease records without tick words (sample)"),
    ("data_raw/*", "01", "raw", "OpenAlex harvest: counts, manifest, probe"),
    # ------------------------------------------------------------------ 02 dedupe, types, abstracts
    ("*/dedupe/works_canonical.parquet", "02", "result", "Deduplicated works (one row per unique work)"),
    ("*/dedupe/dedupe_map.parquet", "02", "result", "Duplicate -> kept record map"),
    ("*/dedupe/*", "02", "report", "Deduplication outputs"),
    ("*/doc_types/*validation*.xlsx", "02b", "review_sheet", "Document types: check sheet"),
    ("*/doc_types/doc_types.parquet", "02b", "result", "Document type of every work (rules + LLM, two levels)"),
    ("*/doc_types/*", "02b", "result", "Document types: rules / LLM parts, raw OpenAlex fields"),
    ("*/abstracts/abstracts_enriched.parquet", "02c", "result", "Abstracts found for records without one (10 sources)"),
    ("*/abstracts/*report*", "02c", "report", "Abstract coverage by source"),
    ("*/abstracts/*", "02c", "cache", "Abstract enrichment: per-source answers"),
    # ------------------------------------------------------------------ 03-05 screening
    ("*/screening/works_screened_final.parquet", "03c/03b", "result", "FINAL screening decisions (the corpus: gtra_include)"),
    ("*/screening/works_screened.parquet", "03", "result", "Screening pass 1 decisions (superseded by the final file)"),
    ("*/screening/codes_*.parquet", "03b/03c", "result", "Screening codes of a pass (pass 1 / pass 2 / with abstract)"),
    ("*/screening/rescreen_new_abstracts.parquet", "03c", "result", "Records re-screened after gaining an abstract"),
    ("*/screening/pubmed_abstracts.parquet", "03", "cache", "Abstracts fetched from PubMed for screening"),
    ("*/screening/*validation_labels*", "05", "result", "Your validation labels (598 records)"),
    ("*/screening/*validation_metrics*", "05", "report", "Screening accuracy (sensitivity, specificity...)"),
    ("*/screening/*coding*.xlsx", "03/05", "review_sheet", "Screening validation: your coding sheet"),
    ("*/screening/*adjudication*.xlsx", "05", "review_sheet", "Screening validation: adjudication sheet"),
    ("*/screening/*recheck*.xlsx", "05", "review_sheet", "Screening validation: re-check of records that gained an abstract"),
    ("*/screening/*human*.xlsx", "03b", "review_sheet", "Records left for your decision"),
    ("*/screening/*pilot*", "03", "result", "Screening pilot (prompt tuning)"),
    ("*/screening/*key*.csv", "03", "result", "Hidden key of a blind coding sheet"),
    ("*/screening/*", "03-05", "result", "Screening working file"),
    ("*/recall_audit/*", "04", "report", "Recall audit and record kinds"),
    # ------------------------------------------------------------------ reference
    ("*/lexicon/taxa_lexicon.parquet", "06", "reference", "Taxon name list from NCBI Taxonomy (476,855 names)"),
    ("*/lexicon/curated_additions*", "06/07/13", "reference", "YOUR name decisions (abbreviations, misspellings): keep"),
    ("*/lexicon/*", "06", "reference", "Name list working file"),
    ("*/reference/*", "", "reference", "Reference tables (World Bank income groups, countries...)"),
    # ------------------------------------------------------------------ 06-07 entities from abstracts
    ("*/entities_full/release_*/public/*", "07", "public", "Abstract dataset, public layer (no text from papers)"),
    ("*/entities_full/release_*/private/*", "07", "result_private", "Abstract dataset with evidence quotes (private)"),
    ("*/entities_full/*_private.jsonl", "07", "result_private", "Abstract entity records with evidence (private)"),
    ("*/entities_full/keywords.parquet", "07", "result", "Author keywords of every paper"),
    ("*/entities_full/*review*.xlsx", "07", "review_sheet", "Names to decide (abstract dataset)"),
    ("*/entities_full/*", "07", "result", "Abstract dataset working file"),
    ("*/entities_pilot/fulltext_pilot/*review*.xlsx", "11", "review_sheet", "Full-text pilot: items to check"),
    ("*/entities_pilot/fulltext_pilot/*", "11", "result", "Full-text pilot (200 papers): what full text adds"),
    ("*/entities_pilot/fulltext_facts/*review*.xlsx", "12", "review_sheet", "Facts pilot: check sheet"),
    ("*/entities_pilot/fulltext_facts/facts_rules.parquet", "12", "result", "Rule-based items of every full text (genes, primers, coordinates, permits, data links)"),
    ("*/entities_pilot/fulltext_facts/rules_*", "12", "result", "Rule-based items: one table per item kind"),
    ("*/entities_pilot/fulltext_facts/facts_*", "12", "result", "Facts pilot (200 papers): one table per fact kind"),
    ("*/entities_pilot/fulltext_facts/*", "12", "result", "Facts pilot working file / checks"),
    ("*/entities_pilot/occurrence_pilot/*review*.xlsx", "14", "review_sheet", "Occurrence pilot: check sheet"),
    ("*/entities_pilot/occurrence_pilot/*private*", "14", "result_private", "Occurrence records with evidence (private)"),
    ("*/entities_pilot/occurrence_pilot/*public*", "14", "public", "Occurrence records, Darwin Core (public)"),
    ("*/entities_pilot/occurrence_pilot/*", "14", "result", "Occurrence pilot (200 papers)"),
    ("*/entities_pilot/claims_pilot/*review*.xlsx", "16", "review_sheet", "Claims pilot: check sheet"),
    ("*/entities_pilot/claims_pilot/*private*", "16", "result_private", "First-report claims with sentences (private)"),
    ("*/entities_pilot/claims_pilot/*", "16", "result", "First-report claims pilot"),
    ("*/entities_pilot/gaps_quality_pilot/*review*.xlsx", "19", "review_sheet", "Gaps pilot: check sheet"),
    ("*/entities_pilot/gaps_quality_pilot/*private*", "19", "result_private", "Research gaps with sentences (private)"),
    ("*/entities_pilot/gaps_quality_pilot/*", "19", "result", "Research gaps + reporting checklist pilot"),
    ("*/entities_pilot/clinical_pilot/*review*.xlsx", "20", "review_sheet", "Clinical pilot: check sheet"),
    ("*/entities_pilot/clinical_pilot/*private*", "20", "result_private", "Clinical cases with details (private)"),
    ("*/entities_pilot/clinical_pilot/*", "20", "result", "Clinical cases pilot"),
    ("*/entities_pilot/dataset_pilot_*/*", "06", "result", "Abstract dataset of the 300-paper pilot"),
    ("*/entities_pilot/*sheet*.xlsx", "06", "review_sheet", "Entity pilot: coding sheet"),
    ("*/entities_pilot/*review*.xlsx", "06/07", "review_sheet", "Names to decide"),
    ("*/entities_pilot/*private*", "06", "result_private", "Entity pilot with evidence (private)"),
    ("*/entities_pilot/*", "06", "result", "Entity pilot (300 papers) working file"),
    # ------------------------------------------------------------------ 13-15 full run
    ("*/fulltext_full/network/*", "15", "result", "Host-tick-pathogen network: links, nodes, edges, gaps"),
    ("*/fulltext_full/*private*", "13", "result_private", "Full-run table with evidence (private)"),
    ("*/fulltext_full/*public*", "13", "public", "Full-run table without text from papers (public)"),
    ("*/fulltext_full/*review*.xlsx", "13", "review_sheet", "Full run: names to decide"),
    ("*/fulltext_full/*", "13", "result", "Full-run table (so far: the 200 pilot papers)"),
    # ------------------------------------------------------------------ 17-27
    ("*/funding_equity/*review*.xlsx", "17", "review_sheet", "Funding / equity check sheet (40 papers)"),
    ("*/funding_equity/grants_private*", "17", "result_private", "Grants with PI details (private)"),
    ("*/funding_equity/equity_per_paper.parquet", "17", "result", "Per paper: study countries, income, local first / last author, parachute"),
    ("*/funding_equity/funding_rows.parquet", "17", "result", "One row per paper x funder (OpenAlex + acknowledgements)"),
    ("*/funding_equity/funding_per_paper*", "17", "result", "Per paper: funded, funder countries, strict view"),
    ("*/funding_equity/*", "17", "result", "Funding and equity table / summary"),
    ("*/sequences_resistance/*review*.xlsx", "18", "review_sheet", "Sequences check sheet (30 papers)"),
    ("*/sequences_resistance/accession_rows*", "18", "result", "One row per accession in a paper (own / cited, NCBI data)"),
    ("*/sequences_resistance/*", "18", "result", "Sequences per paper / resistance map"),
    ("*/publication_profile/*private*", "21", "result_private", "Tested-absent records with evidence (private)"),
    ("*/publication_profile/*", "21", "result", "Publication profile: open access, journals, citations, keys"),
    ("*/authorship_private/*AGGREGATE*", "22", "public", "Women authors / roles: aggregates only (shareable)"),
    ("*/authorship_private/*", "22", "result_private", "Contributions and inferred gender per person (private)"),
    ("*/policy_citations/*", "23", "result", "Policy documents citing corpus papers"),
    ("*/clinical_trials/ctgov_*", "24", "cache", "ClinicalTrials.gov answers (raw JSON)"),
    ("*/clinical_trials/*", "24", "result", "Clinical trials and their links to papers"),
    ("*/patents/*review*.xlsx", "25", "review_sheet", "Patents relevance check sheet"),
    ("*/patents/*raw*", "25", "cache", "Patent records as received (Lens / BigQuery)"),
    ("*/patents/*", "25", "result", "Patent families and their links to papers"),
    ("*/validation/*errors*", "26", "result_private", "Errors you found (with your notes)"),
    ("*/validation/*", "26", "report", "Extractor accuracy from your check sheets"),
    ("*/fulltext_representativeness/*", "27", "result", "Full-text coverage, balance and weights"),
    # ------------------------------------------------------------------ full texts and release
    ("fulltext_store/parsed/sections.parquet", "10", "result_private", "Full texts split into sections (text: never shared)"),
    ("fulltext_store/parsed/text_blocks.parquet", "10", "result_private", "Full-text blocks (text: never shared)"),
    ("fulltext_store/parsed/objects.parquet", "10", "result_private", "Tables and figure captions of full texts (never shared)"),
    ("fulltext_store/parsed/documents.parquet", "10", "result", "One row per parsed full text: parser, sections found, quality"),
    ("fulltext_store/parsed/*", "10", "result_private", "Parsed full texts"),
    ("fulltext_store/*manifest*", "08", "log", "Full-text harvest log: which source answered for each paper"),
    ("fulltext_store/*", "08", "raw", "Downloaded full texts (PDF / XML / HTML): never shared"),
    ("release/*", "28", "release", "Data release folder / zip"),
    ("*/inventory/*", "29", "report", "Drive inventory"),
]
KIND_NOTE = {"raw": "keep; never share as is", "result": "analysis table", "result_private": "keep private",
             "public": "shareable", "review_sheet": "for you to fill", "cache": "keep (free reruns)",
             "test": "prompt checks", "report": "summary", "reference": "keep", "release": "to publish", "log": "keep"}


def scan(root, big_dir: int = 500, read_shape: bool = True, progress: bool = True) -> pd.DataFrame:
    root = Path(root)
    rows, t0, n = [], time.time(), 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        rel_dir = os.path.relpath(dirpath, root)
        if len(filenames) > big_dir:                      # e.g. thousands of PDFs: one summary row
            size = 0
            for f in filenames:
                try:
                    size += os.path.getsize(os.path.join(dirpath, f))
                except OSError:
                    pass
            exts = pd.Series([Path(f).suffix.lower() for f in filenames]).value_counts().head(3).to_dict()
            rows.append({"path": f"{rel_dir}/*", "folder": rel_dir, "name": f"[{len(filenames):,} files: {exts}]",
                         "ext": "many", "size_mb": round(size / 1e6, 1), "modified": None, "rows": len(filenames),
                         "columns": None, "n_files": len(filenames)})
            continue
        for f in filenames:
            p = Path(dirpath) / f
            try:
                st = p.stat()
            except OSError:
                continue
            r = {"path": str(p.relative_to(root)), "folder": rel_dir, "name": f, "ext": p.suffix.lower(),
                 "size_mb": round(st.st_size / 1e6, 3), "modified": pd.Timestamp(st.st_mtime, unit="s").floor("min"),
                 "rows": None, "columns": None, "n_files": 1}
            if read_shape and r["ext"] == ".parquet":
                try:
                    import pyarrow.parquet as pq
                    md = pq.ParquetFile(p).metadata
                    r["rows"], r["columns"] = md.num_rows, md.num_columns
                except Exception:
                    pass
            rows.append(r)
            n += 1
            if progress and n % 500 == 0:
                print(f"  {n:,} files | {time.time() - t0:.0f} s")
    return pd.DataFrame(rows)


def _match(path: str):
    p = path.replace("\\", "/")
    for pat, nb, kind, purpose in CATALOG:
        if fnmatch.fnmatch(p, pat) or fnmatch.fnmatch("x/" + p, pat):
            return nb, kind, purpose
    return "", "unknown", "Not in the catalogue: check (old run, manual file, or a new output)"


def describe(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    m = d.path.map(_match)
    d["notebook"], d["kind"], d["purpose"] = [x[0] for x in m], [x[1] for x in m], [x[2] for x in m]
    d["what_to_do"] = d.kind.map(KIND_NOTE).fillna("check")
    # same file under another prompt / version name in the same folder: only the newest is current
    d["stem"] = d.name.str.replace(r"(?i)[-_]?v\d+[a-z]?(?=[._-]|$)", "_v#", regex=True)
    newest = d.dropna(subset=["modified"]).sort_values("modified").groupby(["folder", "stem"]).path.last()
    d["older_version"] = [bool(pd.notna(mo) and (f, s) in newest.index and newest[(f, s)] != p
                               and s != n) for f, s, p, mo, n in zip(d.folder, d.stem, d.path, d.modified, d.name)]
    d["duplicate_name"] = d.duplicated("name", keep=False) & d.ext.ne("many")
    return d.drop(columns="stem")


def summaries(d: pd.DataFrame) -> dict:
    top = d.folder.str.split("/").str[:3].str.join("/")
    by_folder = d.assign(top=top).groupby("top").agg(files=("n_files", "sum"), size_mb=("size_mb", "sum"),
                                                     kinds=("kind", lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items())),
                                                     last_change=("modified", "max")).round(1).reset_index()
    by_nb = d.groupby("notebook").agg(files=("n_files", "sum"), size_mb=("size_mb", "sum")).round(1).reset_index()
    by_kind = d.groupby("kind").agg(files=("n_files", "sum"), size_mb=("size_mb", "sum")).round(1).reset_index()
    return {"by_folder": by_folder, "by_notebook": by_nb, "by_kind": by_kind}
