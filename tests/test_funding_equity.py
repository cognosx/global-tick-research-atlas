import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json

import pandas as pd

from gtra import equity as Q
from gtra import funding as FU

META = {"F1": {"name": "National Institute of Allergy and Infectious Diseases", "country": "US", "alt": ["NIAID"],
               "crossref": "100000060"},
        "F2": {"name": "Conselho Nacional de Desenvolvimento Científico e Tecnológico", "country": "BR",
               "alt": ["CNPq"], "crossref": "501100003593"},
        "F3": {"name": "Hungarian Academy of Sciences", "country": "HU", "alt": ["MTA"], "crossref": ""}}


def _meta(tmp_path, fetch=None):
    p = tmp_path / "f.json"
    p.write_text(json.dumps(META))
    return FU.FunderMeta(p, fetch)


def test_openalex_and_documents():
    works = pd.DataFrame({"oa_id": ["https://openalex.org/W1", "W2"], "oa_funder_ids": ["F1 | F2", ""],
                          "oa_funders": ["NIAID | CNPq", ""]})
    awards = pd.DataFrame({"oa_id": ["W1"], "funder_id": ["F1"], "funder_name": ["NIAID"], "funder_award_id": ["R01AI1"]})
    t = FU.from_openalex(works, awards)
    assert sorted(zip(t.funder_id, t.award)) == [("F1", "R01AI1"), ("F2", "")]      # F1 without award dropped
    docs = pd.DataFrame({"work_id": ["W3"], "funders": [json.dumps([{"name": "CNPq 10.13039/501100003593",
                                                                      "funder_id": "", "award": "123/2019-1"}])]})
    d = FU.from_documents(docs)
    assert d.funder_id.tolist() == ["crossref:501100003593"] and d.funder_name.tolist() == ["CNPq"]


def test_text_rules_and_combine(tmp_path):
    meta = _meta(tmp_path)
    D = FU.Dictionary(meta.data)
    assert "MTA" not in D.acronyms                     # ambiguous acronym never used
    texts = {"W1": "This work was supported by NIAID grants R01AI062735 and R21AI111175, and by CNPq (308154/2017-3). "
                   "We thank the farmers.",
             "W2": "Funding Not applicable.",
             "W3": "The study was funded by the Academy of Research and Higher Education (ARES).",
             "W4": "We thank J. Smith for help in 2019."}
    st = FU.status(texts)
    assert st == {"W1": "funded", "W2": "declared_unfunded", "W3": "funded", "W4": "not_stated"}
    t = FU.from_text(texts, D)
    w1 = t[t.oa_id.eq("W1")]
    assert sorted(zip(w1.funder_id, w1.award)) == [("F1", "R01AI062735"), ("F1", "R21AI111175"), ("F2", "308154/2017-3")]
    w3 = t[t.oa_id.eq("W3")]
    assert w3.funder_id.tolist() == [""] and w3.funder_name.str.startswith("Academy of Research").all()
    docs = FU.from_documents(pd.DataFrame({"work_id": ["W1"], "funders": [json.dumps(
        [{"name": "NIAID", "funder_id": "10.13039/100000060", "award": "R01 AI062735"}])]}))
    c = FU.combine(docs, t, meta=meta)
    r = c[(c.oa_id == "W1") & c.award.str.contains("062735")]
    assert len(r) == 1 and r.sources.iloc[0] == "jats; text" and r.funder_country.iloc[0] == "US"
    pp = FU.per_paper(c, st, ["W1", "W2", "W3", "W4", "W5"]).set_index("oa_id")
    assert pp.loc["W1", "n_funders"] == 2 and pp.loc["W1", "funder_countries"] == "BR; US"
    assert pp.loc["W2", "statement"] == "declared_unfunded" and not pp.loc["W2", "funded"]
    assert pp.loc["W5", "statement"] == "no_text"


def test_funder_search(tmp_path):
    calls = []

    def fetch(url):
        calls.append(url)
        return {"results": [{"id": "https://openalex.org/F9", "display_name": "Académie de Recherche et d'Enseignement "
                             "Supérieur", "alternate_titles": ["ARES", "Academy of Research and Higher Education"],
                             "country_code": "BE", "ids": {}}]}
    meta = _meta(tmp_path, fetch)
    m = meta.search(["Academy of Research and Higher Education (ARES)"])
    assert m == {"Academy of Research and Higher Education (ARES)": "F9"}
    meta.search(["Academy of Research and Higher Education (ARES)"])
    assert len(calls) == 1                                                  # cached


def test_equity_per_paper():
    auth = pd.DataFrame({"oa_id": ["W1"] * 3 + ["W2"] * 2, "author_order": [1, 2, 3, 1, 2],
                         "author_position": ["first", "middle", "last", "first", "last"],
                         "is_corresponding": [False, False, True, True, False],
                         "countries": ["US", "", "US", "KE", "US"], "institution_countries": ["", "", "", "", ""],
                         "raw_affiliations": ["", "Institute of Primate Research, Nairobi, Kenya", "", "", ""]})
    a = Q.authors(auth)
    assert a.iso3.tolist() == ["USA", "KEN", "USA", "KEN", "USA"]
    assert a.country_source.tolist()[1] == "affiliation_text"
    pa = Q.paper_authors(a)
    sc = Q.study_countries(pd.DataFrame({"rec_oa_id": ["W1", "W2"], "geo_iso3": ["UGA", "KEN"]}),
                           pd.DataFrame({"oa_id": ["W1"], "field_countries": ["UGA"]}))
    pp = Q.per_paper(pa, sc, income={"UGA": "low", "KEN": "lower_middle", "USA": "high"}).set_index("oa_id")
    assert pp.loc["W1", "parachute"] and pp.loc["W1", "hic_lead_lmic"] and pp.loc["W1", "study_source"] == "fulltext"
    assert pp.loc["W2", "local_first"] and not pp.loc["W2", "local_last"] and not pp.loc["W2", "parachute"]
    pc = Q.per_country(pa, sc)
    assert pc.local_any.tolist() == [False, True]


def test_statement_flags():
    f = Q.statement_flags({
        "W1": "Ticks were collected under permit no. 2019/45. Samples were then shipped on dry ice to Germany. "
              "We thank the local veterinarians and farmers. Access and benefit-sharing was respected (Nagoya).",
        "W2": "Ethics approval and consent to participate: Not applicable. A material transfer agreement was signed.",
        "W3": "The animal ethics committee approved all procedures (IACUC 123)."}).set_index("oa_id")
    assert f.loc["W1", ["collection_permit", "samples_sent", "local_thanked", "nagoya_abs"]].all()
    assert not f.loc["W2", "ethics_approval"] and f.loc["W2", "mta"]
    assert f.loc["W3", "ethics_approval"] and not f.loc["W3", "collection_permit"]


def test_statement_negations():
    f = Q.statement_flags({"W1": "## Ethical approval Not applicable. ## Data",
                           "W2": "The sampling of ectoparasites does not require formal ethical approval.",
                           "W3": "No collection permits were required for this study."}).set_index("oa_id")
    assert not f.ethics_approval.any() and not f.collection_permit.any()
