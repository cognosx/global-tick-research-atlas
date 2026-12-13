import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import release as RL


def _pre(tmp):
    pre = tmp / "pre"
    for d in ("screening", "funding_equity", "publication_profile", "fulltext_full", "authorship_private",
              "entities_pilot/claims_pilot", "lexicon", "fulltext_representativeness", "validation"):
        (pre / d).mkdir(parents=True, exist_ok=True)
    ids = [f"W{i}" for i in range(30)]
    pd.DataFrame({"oa_id": ["https://openalex.org/" + i for i in ids] + ["W999"], "gtra_include": [True] * 30 + [False]}
                 ).to_parquet(pre / "screening" / "works_screened_final.parquet")
    harv = tmp / "works.parquet"
    pd.DataFrame({"oa_id": ids + ["W999"], "oa_doi": "https://doi.org/10.1/x", "oa_title": "Ticks", "oa_year": 2010,
                  "oa_abstract": ["An open abstract about Ixodes ricinus ticks collected in Kenya forests."] * 31,
                  "oa_license": ["cc-by"] * 10 + ["cc-by-nc"] * 10 + [None] * 11,
                  "oa_referenced_works": ["W1|W2|W5000"] * 31, "oa_keywords": "ticks|Kenya", "oa_fwci": 1.0}).to_parquet(harv)
    auth = tmp / "authorships.parquet"
    pd.DataFrame({"oa_id": ids * 2, "author_order": [1] * 30 + [2] * 30, "author_id": "A1", "author_name": "Jane Doe",
                  "orcid": "0000-0002-1825-0097", "countries": ["KE"] * 30 + ["US"] * 30, "raw_affiliations": "x@y.org"}
                 ).to_parquet(auth)
    pd.DataFrame({"oa_id": ids, "study_countries": ["KEN"] * 20 + ["KEN|TZA"] * 10, "study_income": "lower_middle",
                  "local_first": [True] * 15 + [False] * 15, "parachute": False, "oa_year": 2010}
                 ).to_parquet(pre / "funding_equity" / "equity_per_paper.parquet")
    pd.DataFrame({"oa_id": ids, "funding_origin": ["foreign_only"] * 10 + ["domestic"] * 20}
                 ).to_parquet(pre / "funding_equity" / "equity_funding_per_paper.parquet")
    pd.DataFrame({"oa_id": ids[:5], "funder_name": "NIH", "funder_id": "F1", "funder_type": "government",
                  "sentence": "We thank NIH for its long support of this project and many other things"}
                 ).to_parquet(pre / "funding_equity" / "funding_rows.parquet")
    pd.DataFrame({"oa_id": ids[:3], "claim": "first record", "evidence": "x" * 500}).to_csv(
        pre / "entities_pilot/claims_pilot/claims_public.csv", index=False)
    pd.DataFrame({"oa_id": ids[:4], "first_gender": ["F", "M", "F", "unknown"], "last_gender": "M"}).to_parquet(
        pre / "authorship_private" / "gender_positions_private.parquet")
    pd.DataFrame({"taxid": [34613, 34613], "name": ["Ixodes ricinus", "I. ricinus"], "facet": "tick", "accepted": [True, False]}
                 ).to_parquet(pre / "lexicon" / "taxa_lexicon.parquet")
    pd.DataFrame({"oa_id": ids, "has_fulltext": [True] * 12 + [False] * 18, "weight": 1.0, "cell": "x"}
                 ).to_parquet(pre / "fulltext_representativeness" / "fulltext_weights.parquet")
    return pre, harv, auth


def test_build_scrub_write(tmp_path):
    pre, harv, auth = _pre(tmp_path)
    T, M = RL.build(pre, harv, auth, pre / "screening" / "works_screened_final.parquet", include_pilot=False,
                    income={"KEN": "lower_middle", "TZA": "low"})
    P = T["papers"]
    assert len(P) == 30 and {"doi", "title", "study_countries", "local_first", "funding_origin", "has_fulltext", "ft_weight"} <= set(P)
    assert "oa_abstract" not in P and "abstract" not in P and P.doi.iloc[0] == "10.1/x" and P.keywords.iloc[0] == "ticks|Kenya"
    A = T["authorships"]                                           # open data: names and ORCID kept, e-mails masked
    assert {"author_name", "orcid", "raw_affiliations"} <= set(A) and A.is_local.sum() == 30
    assert A.raw_affiliations.iloc[0] == "[e-mail]" and A.orcid.iloc[0] == "0000-0002-1825-0097"
    assert len(T["abstracts_open"]) == 10 and set(T["abstracts_open"].license) == {"cc-by"}
    Rf = T["cited_works"]
    assert len(Rf) == 90 and Rf.cited_in_corpus.sum() == 60
    assert "sentence" not in T["funding"] and T["funders"].papers.iloc[0] == 5
    assert "first_report_claims" not in T                         # pilot left out by default
    cy = T["country_year"]
    assert set(cy.iso3) == {"KEN", "TZA"} and cy.set_index("iso3").loc["KEN", "papers"] == 30
    assert cy.share_women_first_author.isna().all()                # < MIN_CELL known: blanked
    assert len(T["tick_taxa"]) == 2 and T["countries"].set_index("iso3").loc["TZA", "income_group"] == "low"
    assert RL.privacy_check(T).empty
    out = RL.write(T, M, tmp_path / "rel", "v0.9", "2026-12-09")
    dp = json.loads((out / "datapackage.json").read_text())
    assert any(r["name"] == "papers" for r in dp["resources"]) and (out / "1_core" / "papers.csv").exists()
    assert (out / "data_dictionary.xlsx").exists() and "papers" in (out / "README.md").read_text()
    import duckdb
    con = duckdb.connect(str(out / "gtra_v0.9.duckdb"))
    assert con.execute("select count(*) from papers").fetchone()[0] == 30


def test_strict_mode(tmp_path):
    pre, harv, auth = _pre(tmp_path)
    T, M = RL.build(pre, harv, auth, pre / "screening" / "works_screened_final.parquet", open_data=False)
    assert {"author_name", "orcid", "raw_affiliations"}.isdisjoint(T["authorships"]) and "abstracts_open" not in T
    assert RL.privacy_check(T, open_data=False).empty


def test_pilot_and_privacy_check(tmp_path):
    pre, harv, auth = _pre(tmp_path)
    T, M = RL.build(pre, harv, auth, pre / "screening" / "works_screened_final.parquet", include_pilot=True)
    assert "evidence" not in T["first_report_claims"] and M.set_index("table").loc["first_report_claims", "stage"] == "pilot"
    bad = {"x": pd.DataFrame({"oa_id": ["W1"], "author_orcid": ["0000-0002-1825-0097"], "note2": ["write to a@b.org"]})}
    pr = RL.privacy_check(bad)
    assert {"private column name", "e-mail address"} <= set(pr.problem)


def test_release_fixes_nb28():
    import pandas as pd
    from gtra import release as RL
    t = {"papers": pd.DataFrame({"oa_id": ["W1"], "doi": ["10.1/abcd-1234-5678-9012-345X"], "oa_url": ["http://x/" + "a" * 900],
                                 "repository_has_fulltext": [True], "funding_funders": ["F" * 900]}),
         "authorships": pd.DataFrame({"oa_id": ["W1"], "author_name": ["A. B [e-mail]"]}),
         "grants": pd.DataFrame({"oa_id": ["W1"], "award_title": ["t" * 900]})}
    assert RL.privacy_check(t).empty
    bad = {"facts_prevalence": pd.DataFrame({"oa_id": ["W1"], "comment": ["x" * 900], "evidence": ["quote"]})}
    assert set(RL.privacy_check(bad).column) == {"comment", "evidence"}
    sp = pd.DataFrame({"oa_id": ["W1", "W2"], "host": ["cattle", "dog"], "env_habitats": ["forest", ""], "env_land_use": ["", ""]})
    tabs = {"facts_sampling": sp}
    env = RL.build_environment(tabs)
    assert list(env.oa_id) == ["W1"] and "env_habitats" not in tabs["facts_sampling"]
    assert list(RL.build_tick_taxa(pd.DataFrame({"taxid": [1, 2], "name": ["Ixodes", "Homo"],
                                                 "facet": ["tick_taxa", "hosts"]})).name) == ["Ixodes"]


def test_write_mixed_types(tmp_path):
    import pandas as pd
    from gtra import release as RL
    T = {"women_authors": pd.DataFrame({"by": ["decade", "income"], "group": [2010, "high"], "papers": [20, 30]})}
    M = pd.DataFrame([{"table": "women_authors", "layer": "5_indicators", "rows": 2, "columns": 3, "status": "ok",
                       "source": "built", "stage": "full", "dropped_columns": ""}])
    RL.write(T, M, tmp_path / "rel", "v0", "2026-12-12")
    assert pd.read_parquet(tmp_path / "rel" / "5_indicators" / "women_authors.parquet").group.tolist() == ["2010", "high"]


def test_neutral_equity_names():
    import pandas as pd
    from gtra import release as RL
    d = pd.DataFrame({"oa_id": ["W1"], "parachute": [True], "roles_local_hands": [True], "roles_foreign_minds": [True],
                      "roles_local_hands_foreign_minds": [True], "share_parachute": [0.2]})
    out = RL.neutral_names(d)
    assert list(out.columns) == ["oa_id", "no_author_in_study_country", "roles_local_in_field_lab_roles",
                                 "roles_foreign_in_design_analysis_roles", "roles_local_only_in_field_lab_roles",
                                 "share_parachute"]
