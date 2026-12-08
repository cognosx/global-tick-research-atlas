import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import patents as P


def test_relevance():
    assert P.relevance("Isoxazoline for control of fleas and ticks on dogs") == "core"
    assert P.relevance("Vaccine against Rhipicephalus microplus") == "core"
    assert P.relevance("Detection of Borrelia burgdorferi in blood") == "pathogen"
    assert P.relevance("Topical composition against ticks on cattle") == "ticks_context"
    assert P.relevance("Acaricidal pyrazole for spider mites on citrus") == "acaricide_only"
    assert P.relevance("Clock mechanism with a tick sound; tick data for trading") == "none"


def test_pub_key_and_re2():
    assert P.pub_key("US", "20050123456", "A1") == P.pub_key("US", "2005123456", "A1") == "US-2005123456-A1"
    assert P.pub_key("EP", "0123456", "B1") == "EP-123456-B1"
    rx = re.compile(P._re2())
    assert rx.search("a tick-borne virus") and rx.search("rhipicephalus microplus") and not rx.search("clockwork")
    assert "REGEXP_CONTAINS" in P.bigquery_sql() and "npl_text" not in P.bigquery_sql(with_npl=False)


def test_applicant_type_topics():
    assert P.applicant_type("UNIV SAO PAULO") == "university"
    assert P.applicant_type("MERIAL LTD") == "company" and P.applicant_type("Intervet International B.V.") == "company"
    assert P.applicant_type("EMBRAPA") == "public_research"
    assert P.applicant_type("SMITH JOHN", "SMITH JOHN") == "individual"
    assert P.topics("A61K39/002 A61P33/14", "")[:2] == ["vaccine", "ectoparasiticide"]
    assert P.topics("", "a device for tick removal") == ["device"]


def _lens(lid, num, fam, doi="10.1000/abc"):
    return {"lens_id": lid, "jurisdiction": "US", "doc_number": num, "kind": "A1", "date_published": "2010-05-01",
            "families": {"simple_family": {"family_id": fam}},
            "biblio": {"invention_title": [{"text": "Tick vaccine against Ixodes ricinus", "lang": "en"}],
                       "parties": {"applicants": [{"residence": "DE", "extracted_name": {"value": "BAYER AG"}}],
                                   "inventors": [{"residence": "FR", "extracted_name": {"value": "DUPONT JEAN"}}]},
                       "classifications_cpc": {"classifications": [{"symbol": "A61K39/0003"}]},
                       "priority_claims": {"earliest_claim": {"date": "2008-03-01"}},
                       "references_cited": {"citations": [{"nplcit": {"text": f"Smith et al. doi:{doi}", "external_ids": ["12345678"]}}]}},
            "abstract": [{"text": "A vaccine.", "lang": "en"}], "legal_status": {"granted": True, "patent_status": "ACTIVE"}}


def test_lens_client_merge_links(tmp_path):
    pages = iter([(200, {"data": [_lens("L1", "20100123456", 7)], "scroll_id": "s1"}, {}),
                  (429, {}, {"x-rate-limit-retry-after-seconds": "0"}),
                  (200, {"data": [], "scroll_id": "s2"}, {})])
    C = P.LensClient("tok", lambda u, j, h: next(pages), tmp_path / "lens.jsonl", pause=0)
    assert C.search(P.lens_query()) == 1 and len(C.records()) == 1
    g = {"publication_number": "US-2010123456-A1", "family_id": "99", "country_code": "US", "publication_date": 20100501,
         "priority_date": 20080301, "title": "Tick vaccine", "abstract": "Ixodes", "assignees": [{"name": "BAYER AG", "country_code": "DE"}],
         "inventors": [], "cpc": ["A61K39/0003"], "grant_date": 0, "npl": []}
    g2 = dict(g, publication_number="EP-555-A1", country_code="EP")
    rows = pd.DataFrame([P.from_lens(r) for r in C.records()] + [P.from_bigquery(g), P.from_bigquery(g2)])
    r, F = P.families(rows)
    assert len(F) == 1 and F.iloc[0].sources == "google+lens" and F.iloc[0].jurisdictions == "EP|US"
    assert F.iloc[0].applicant_type == "company" and F.iloc[0].applicant_country == "DEU" and F.iloc[0].priority_year == 2008
    L = P.npl_links(r, {"10.1000/abc": "W1"}, {"12345678": "W2"})
    assert set(L.oa_id) == {"W1", "W2"}


def test_paper_details():
    rows = pd.DataFrame([P.from_lens(_lens("L1", "20100123456", 7, doi="10.1000/abc"))])
    r, F = P.families(rows)
    L = P.npl_links(r, {"10.1000/abc": "W1"}, {})
    D = P.paper_details(L, F, pd.DataFrame({"oa_id": ["W1"], "oa_year": [2001]}), r)
    assert D.iloc[0].lens_id == "L1" and D.iloc[0].first_applicant == "BAYER AG" and D.iloc[0].patent_minus_paper_years == 7
    S = P.per_paper_summary(D)
    assert S.iloc[0].n_tick_patent_families == 1
