import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gtra import policy as PO


def fake_oa(url, params):
    f = params["filter"]
    res = []
    if "publisher_lineage" in f:
        res = [{"id": "https://openalex.org/W900", "display_name": "WHO guideline on CCHF", "publication_year": 2021,
                "type": "report", "referenced_works": ["https://openalex.org/W1", "https://openalex.org/W7"],
                "authorships": [], "primary_location": {"source": {"host_organization_lineage": ["https://openalex.org/P4310319663"]}}}]
    return {"results": res, "meta": {"next_cursor": None}}


def fake_ov(url, params):
    if params["plain_dois_cited"] == "10.1/a":
        return {"results": [{"policy_document_id": "OV1", "title": "National tick guideline", "published_on": "2019-05-01",
                             "document_type": "guideline", "source": {"title": "Ministry of Health", "country": "Kenya"}}]}
    return {"results": []}


def test_openalex_and_overton(tmp_path):
    d = PO.openalex_policy_citers(["W1", "W2"], fake_oa)
    assert list(d.oa_id) == ["W1"] and d.organisations[0] == "WHO"
    c = PO.OvertonCache(tmp_path / "o.json", fake_ov, "k", pause=0)
    c.cited_by(["https://doi.org/10.1/A", "10.1/b"])
    r = c.rows({"10.1/a": "W1", "10.1/b": "W2"})
    assert len(r) == 1 and r.citing_year[0] == 2019
    pp = PO.per_paper(r, {"W1": 2015})
    assert pp.lag_years[0] == 4
