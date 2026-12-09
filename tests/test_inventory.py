import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import inventory as IV


def test_scan_describe(tmp_path):
    r = tmp_path
    files = ["data_raw/openalex_2026-11-26/A_ticks/works.parquet",
             "preprocessing_data/openalex_2026-11-26/screening/works_screened_final.parquet",
             "preprocessing_data/openalex_2026-11-26/screening/full/seg_20261127_000000000001.jsonl",
             "preprocessing_data/openalex_2026-11-26/entities_pilot/fulltext_facts/regression_gtra-facts-ft-pilot-v7.csv",
             "preprocessing_data/openalex_2026-11-26/entities_pilot/fulltext_facts/regression_gtra-facts-ft-pilot-v8.csv",
             "preprocessing_data/openalex_2026-11-26/funding_equity/equity_funding_review.xlsx",
             "preprocessing_data/openalex_2026-11-26/authorship_private/gender_positions_private.parquet",
             "preprocessing_data/openalex_2026-11-26/authorship_private/women_first_last_by_decade_AGGREGATE.csv",
             "preprocessing_data/openalex_2026-11-26/mystery.txt"]
    for i, f in enumerate(files):
        p = r / f
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".parquet":
            pd.DataFrame({"a": range(5), "b": 1}).to_parquet(p)
        else:
            p.write_text("x")
        os.utime(p, (time.time() + i * 60, time.time() + i * 60))
    pdfs = r / "fulltext_store" / "pdf"
    pdfs.mkdir(parents=True)
    for i in range(12):
        (pdfs / f"W{i}.pdf").write_text("x")
    D = IV.describe(IV.scan(r, big_dir=10, progress=False)).set_index("name")
    assert D.loc["works.parquet", "kind"] == "raw" and D.loc["works.parquet", "rows"] == 5
    assert D.loc["works_screened_final.parquet", "notebook"] == "03c/03b"
    assert D.loc["seg_20261127_000000000001.jsonl", "kind"] == "cache"
    assert D.loc["equity_funding_review.xlsx", "kind"] == "review_sheet"
    assert D.loc["gender_positions_private.parquet", "kind"] == "result_private"
    assert D.loc["women_first_last_by_decade_AGGREGATE.csv", "kind"] == "public"
    assert D.loc["mystery.txt", "kind"] == "unknown"
    assert D.loc["regression_gtra-facts-ft-pilot-v7.csv", "older_version"] and not D.loc["regression_gtra-facts-ft-pilot-v8.csv", "older_version"]
    big = D[D.ext.eq("many")]
    assert len(big) == 1 and big.n_files.iloc[0] == 12 and big.kind.iloc[0] == "raw"
    S = IV.summaries(D.reset_index())
    assert S["by_kind"].files.sum() == len(files) + 12
