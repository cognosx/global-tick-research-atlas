import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import funding_llm as FL
from gtra import regression as RG


def test_rule_types():
    assert FL.rule_type("Zoetis") == "industry" and FL.rule_type("Merial S.A.S.") == "industry"
    assert FL.rule_type("University of Pretoria") == "university_institute"
    assert FL.rule_type("Ministério da Educação") == "ministry_government"
    assert FL.rule_type("Naval Medical Research Command") == "military_defence"
    assert FL.rule_type("European Regional Development Fund") == "international_multilateral"
    assert FL.rule_type("National Research Foundation") == ""
    s = FL.settle_type({"name": "University of Pretoria", "alt": []}, {"type": "research_council", "confidence": "high"})
    assert s["type"] == "university_institute" and s["type_basis"] == "llm_vs_rule"
    assert FL.settle_type({"name": "NRF", "alt": []}, {"type": "research_council"})["type_basis"] == "llm"


def test_pick_checks():
    rec = {"name": "Higher Education Commission", "countries": ["PK"],
           "candidates": [{"n": 1, "id": "FMU", "name": "HEC Mauritius", "country": "MU", "alt": []},
                          {"n": 2, "id": "FPK", "name": "HEC Pakistan", "country": "PK", "alt": []}]}
    assert FL.settle_pick(rec, {"choice": 2})["funder_id"] == "FPK"
    s = FL.settle_pick(rec, {"choice": 1})
    assert s["funder_id"] == "" and s["status"] == "suggested" and s["suggested"] == "FMU"
    assert FL.settle_pick(rec, {"choice": 9, "name": ""})["status"] == "not_a_funder"
    u = FL.settle_pick(rec, {"choice": 0, "name": "Programa X", "country": "CL", "type": "research_council"})
    assert u["status"] == "llm_unlinked" and u["funder_id"].startswith("L")


def test_sentence_rows_checks():
    recs = pd.DataFrame([{"oa_id": "W1", "countries": ["BR"],
                          "sentences": ["Supported by FAPESP (grant 2018/02521-1)."]}])
    ans = {"W1": FL.validate_sent({"funders": [{"name": "FAPESP", "normalised": "São Paulo Research Foundation",
                                                "country": "BR", "type": "research_council",
                                                "awards": ["2018/02521-1", "9999"], "evidence": "Supported by FAPESP"}]})}
    r = FL.sentence_rows(ans, recs)
    assert r.award.tolist() == ["2018/02521-1"] and r.evidence_ok.all() and r.written.tolist() == ["FAPESP"]


def test_registry_keeps_reviews(tmp_path):
    rows = pd.DataFrame({"oa_id": ["W1", "W2", "W2"], "funder_id": ["F1", "F1", ""],
                         "funder_name": ["NIAID", "NIAID", "Programa Nacional"], "award": ["R01", "", ""],
                         "source": ["openalex"] * 3, "sources": ["openalex", "openalex; text", "text"]})
    meta = {"F1": {"name": "National Institute of Allergy and Infectious Diseases", "country": "US",
                   "alt": ["NIAID", "Instituto Nacional de Alergias"], "crossref": "100000060", "ror": "043z4tv69"}}
    typed = {"F1": {"type": "research_council", "type_basis": "llm", "public_private": "public", "sector": "health"}}
    reg = FL.build_registry(rows, meta, typed, {"W1": 2010, "W2": 2020})
    r1 = reg.set_index("funder_key").loc["F1"]
    assert r1.n_papers == 2 and r1.acronyms == "NIAID" and r1.first_year == 2010 and r1.sources == "openalex; text"
    reg.loc[reg.funder_key.ne("F1"), "review_type"] = "research_council"
    FL.save_registry(reg, tmp_path)
    again = FL.build_registry(rows, meta, typed, {"W1": 2010, "W2": 2020}, FL.registry_reviews(tmp_path))
    n = again.set_index("funder_key").loc[FL.key("Programa Nacional")]
    assert n.type == "research_council" and n.type_basis == "reviewed"


def test_funder_regression_cases():
    for k in ("funder_type", "funder_pick", "funding_sentences"):
        cs = RG.load_cases(k)
        assert cs and RG.records(cs).oa_id.is_unique
    c = RG.load_cases("funder_pick")[0]
    s = RG.score_facts([c], {RG._oa_id(c): {"choice": 2}})
    assert s.passed.all()


def test_rule_order_and_exceptions():
    assert FL.rule_type("Ministerio de Ciencia, Innovación y Universidades") == "ministry_government"
    for n in ["University Grants Commission", "Multidisciplinary University Research Initiative",
              "Fundamental Research Funds for the Central Universities", "Changjiang Scholars Program",
              "Texas Animal Health Commission", "Nature Foundation SA", "Syngenta Foundation for Sustainable Agriculture"]:
        assert FL.rule_type(n) == "", n


def test_confident_llm_wins_unless_strong_rule():
    s = FL.settle_type({"name": "Secretaría de Ciencia, Humanidades, Tecnología e Innovación"},
                       {"type": "research_council", "confidence": "high"})
    assert s["type"] == "research_council" and s["type_basis"] == "llm_vs_rule"
    s = FL.settle_type({"name": "Centers for Disease Control and Prevention Foundation"},
                       {"type": "foundation_charity", "confidence": "low"})
    assert s["type"] == "ministry_government"


def test_generic_names_inside_longer_names():
    import gtra.funding as FU
    D = FU.Dictionary({"F1": {"name": "Research and Development"}, "F2": {"name": "The Research Council"},
                       "F3": {"name": "National Science Foundation"}})
    assert D.find("Supported by the Japan Agency for Medical Research and Development (AMED).") == []
    assert D.find("Funded by the Research Council of Lithuania.") == []
    assert len(D.find("Funded by the National Science Foundation (DEB-1).")) == 1
