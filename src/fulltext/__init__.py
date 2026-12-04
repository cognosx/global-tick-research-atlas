"""
fulltext — a reusable full-text toolkit for science-of-science projects.

Nothing here knows about ticks: give it any table of works (an id column plus DOI / PMID / PMCID /
title / year when you have them) and a folder, and it will

    harvest   find open full texts (JATS XML, PDF, HTML) and store the raw files once, with a manifest
    legacy    import files you already downloaded in older runs (any folder of <id>.<ext> files)
    coverage  tell you what you got, what is missing, and whether the missing part is biased
    parse     split every document into canonical sections (methods, results, funding, ...),
              references, tables and figure captions, with several parsers (JATS, GROBID, PyMuPDF, HTML)

Modules
    util      identifiers, file keys, text helpers, title matching
    net       HTTP client: thread-safe, per-host rate limits, retries, size caps, content sniffing
    store     the on-disk store: files/<format>/<shard>/<key>.<ext>, manifest.parquet, logs, inbox
    resolve   batched identifier + open-access lookups (OpenAlex, NCBI ID converter, Unpaywall,
              Semantic Scholar, Crossref, Europe PMC, CORE) -> ranked download candidates
    sources   fetchers (PMC batch efetch, Europe PMC, bioRxiv, PDFs, landing pages)
    validate  is this really the full text of this paper? (identity check, paywall, scanned PDF)
    harvest   the orchestrator (modes fast / balanced / max, resume, time budget, host blocking)
    legacy    import of old harvests
    coverage  coverage and bias tables
    parse     section splitting (see fulltext.parse)
"""
__version__ = "1.0.0"
