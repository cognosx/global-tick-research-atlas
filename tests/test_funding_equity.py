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


def test_shared_names_follow_author_countries(tmp_path):
    meta = {"FPK": {"name": "Higher Education Commission, Pakistan", "country": "PK", "alt": ["HEC"], "crossref": ""},
            "FMU": {"name": "Higher Education Commission Mauritius", "country": "MU",
                    "alt": ["Higher Education Commission", "HEC"], "crossref": ""},
            "FZA": {"name": "National Research Foundation", "country": "ZA", "alt": ["NRF"], "crossref": ""},
            "FKR": {"name": "National Research Foundation of Korea", "country": "KR", "alt": ["NRF"], "crossref": ""}}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(meta))
    M = FU.FunderMeta(p)
    D = FU.Dictionary(M.data)
    texts = {"W1": "This work was supported by the HEC under grant 20-1234.", "W2": "Funded by the NRF (grant 98765).",
             "W3": "Funded by the NRF (grant 98765)."}
    t = FU.from_text(texts, D, {"W1": {"PK"}, "W2": {"ZA"}, "W3": {"KR", "ZA"}})
    got = dict(zip(t.oa_id, t.funder_id))
    assert got == {"W1": "FPK", "W2": "FZA", "W3": ""}               # W3: both countries -> left ambiguous
    oa = pd.DataFrame({"oa_id": ["W1"], "funder_id": ["FMU"], "funder_name": ["Higher Education Commission Mauritius"],
                       "award": [""], "source": ["openalex"]})
    r = FU.recheck_openalex(oa, M, {"W1": {"PK"}})
    assert r.funder_id.tolist() == ["FPK"] and r.reassigned.tolist() == ["FMU"]


def test_search_uses_countries(tmp_path):
    def fetch(url):
        return {"results": [{"id": "FKR", "display_name": "National Research Foundation of Korea", "country_code": "KR",
                             "alternate_titles": ["National Research Foundation", "NRF"], "ids": {}},
                            {"id": "FZA", "display_name": "National Research Foundation", "country_code": "ZA",
                             "alternate_titles": ["NRF"], "ids": {}}]}
    p = tmp_path / "m.json"
    M = FU.FunderMeta(p, fetch)
    assert M.search(["National Research Foundation"], {"KR"}) == {"National Research Foundation": "FKR"}
    assert M.search(["National Research Foundation"], set()) == {"National Research Foundation": ""}


def test_recheck_ignores_shared_acronyms(tmp_path):
    meta = {"FUS": {"name": "Agricultural Research Service", "country": "US", "alt": ["ARS"], "crossref": ""},
            "FFR": {"name": "Agence Régionale de Santé Île-de-France", "country": "FR", "alt": ["ARS"], "crossref": ""},
            "FJL": {"name": "Japan Society for the Promotion of Science London", "country": "GB", "alt": [], "crossref": ""},
            "FJP": {"name": "Japan Society for the Promotion of Science", "country": "JP", "alt": ["JSPS"], "crossref": ""}}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(meta))
    M = FU.FunderMeta(p)
    oa = pd.DataFrame({"oa_id": ["W1", "W2"], "funder_id": ["FUS", "FJL"], "funder_name": ["ARS", "JSPS London"],
                       "award": ["", ""], "source": ["openalex"] * 2})
    r = FU.recheck_openalex(oa, M, {"W1": {"FR"}, "W2": {"JP"}})
    assert r.funder_id.tolist() == ["FUS", "FJP"]


def test_link_names_variants(tmp_path):
    M = _meta(tmp_path)
    D = FU.Dictionary(M.data)
    rows = pd.DataFrame({"oa_id": ["W1", "W2", "W3", "W4"], "funder_id": ["", "", "", ""],
                         "funder_name": ["National Institute of Allergy and Infectious Diseases Extramural Activities : NIAID",
                                         "Conselho Nacional de Desenvolvimento Científico e Tecnológico (CNPq)",
                                         "unknown", "Some Local Trust"],
                         "award": ["", "123", "", ""], "source": ["jats"] * 4})
    t = FU.link_names(rows, D, M, {"W1": {"BR"}, "W2": {"BR"}}, search=False)
    assert t.funder_id.tolist() == ["F1", "F2", ""]          # CNPq / NIAID from abroad are fine; 'unknown' without award dropped
    assert t.funder_name.tolist()[-1] == "Some Local Trust"


def test_failed_search_not_cached(tmp_path):
    M = FU.FunderMeta(tmp_path / "m.json", lambda url: None)
    assert M.candidates(["NSF"]) == {"NSF": []} and M.failed == 1
    assert "NSF" not in M.data["__candidates_v2__"]


def test_sentences_keep_numbers_and_initials():
    s = FU.sentences("Supported by NIH grant No. R01 AI123 to J. A. Smith et al. and the NSF. We thank Dr. B. Lee.")
    assert len(s) == 2 and "R01 AI123" in s[0] and "NSF" in s[0]


def test_thanked_not_paid():
    z = "We thank the McGill University and Génome Québec Innovation Centre for technical assistance."
    assert FU._thanked_not_paid(z, z.index("Centre") + 6)
    z = "We thank the Ouranos Consortium for funding this work."
    assert not FU._thanked_not_paid(z, z.index("Consortium") + 10)
    z = "This study was supported by the Wellcome Trust for the field work."
    assert not FU._thanked_not_paid(z, z.index("Trust") + 5)


def test_status_no_external_but_support():
    st = FU.status({"A": "Funding: This research received no external funding. The APC was funded by the University of X.",
                    "B": "Funding: This research received no specific external funding.",
                    "C": "No external funding. M.K. was supported by a PhD scholarship from the University of Y."})
    assert st["A"] == "no_external_but_support" and st["B"] == "declared_unfunded"
    assert st["C"] == "no_external_but_support"
