import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import fulltext_clinical as CL
from gtra import fulltext_facts as X
from gtra import regression as RG


def test_selection():
    assert CL.is_case_report("African tick-bite fever in a traveller: a case report")
    assert CL.is_case_report("Fever after a safari", "A 54-year-old woman presented with fever.")
    assert CL.is_case_report("Anything", "", ["methods", "case_report"])
    assert not CL.is_case_report("Ticks on cattle in Kenya", "312 ticks were collected.")


def test_validate_and_public():
    o = CL.validate_clinical({"cases": [{"patient": "human", "n_patients": 1, "age_years": 54, "sex": "Female",
                                          "country": "South Africa", "home_country": "DEU", "tick_bite": "reported",
                                          "pathogen": "Rickettsia africae", "diagnosis": ["PCR", "eschar"],
                                          "treatment": ["doxycycline"], "outcome": "recovered", "year": "2019",
                                          "evidence": "Rickettsia africae DNA was detected", "place": "Kruger"}]})
    c = o["cases"][0]
    assert c["sex"] == "female" and c["diagnosis"] == ["other", "pcr"] and c["year"] == 2019
    t = CL.checks(CL.table({"W1": o}), {"W1": "rickettsia africae dna was detected in a swab"})
    assert t.evidence_in_text[0] and t.pathogen_in_text[0]
    p = CL.public(t)
    assert "evidence" not in p and "place" not in p and p.age_band[0] == "50s"


def test_coinfections():
    o = X.validate_facts({"coinfections": [{"pathogens": ["Borrelia burgdorferi", "Anaplasma phagocytophilum"],
                                            "organism": "I. ricinus", "n_coinfected": 7, "n_tested": 412},
                                           {"pathogens": ["Borrelia"], "n_coinfected": 3},
                                           {"pathogens": ["A", "B"], "n_coinfected": 50, "n_tested": 10}]})
    assert len(o["coinfections"]) == 2 and o["coinfections"][0]["n_coinfected"] == 7
    assert o["coinfections"][1]["n_coinfected"] is None
    assert len(X.tables({"W1": o})["coinfections"]) == 2


def test_cases_load():
    assert len(RG.load_cases("clinical")) >= 3


def test_coinfections_validate_twice():
    o = X.validate_facts({"coinfections": [{"pathogens": ["Borrelia burgdorferi s.l.", "Anaplasma phagocytophilum"],
                                            "n_coinfected": 7, "n_tested": 412}]})
    again = X.validate_facts(o)
    assert again["coinfections"][0]["n_coinfected"] == 7 and again["coinfections"][0]["n_pathogens"] == 2


def test_condition_and_coinf_of_positive():
    o = CL.validate_clinical({"cases": [{"condition": "alpha_gal_allergy", "design": "single_case", "patient": "human"}]})
    assert o["cases"][0]["condition"] == "alpha_gal_allergy"
    c = X.validate_facts({"coinfections": [{"pathogens": ["B. afzelii", "B. valaisiana"], "n_coinfected": 3,
                                            "n_tested": 1294, "evidence": "concurrently infected (3 of 34)"}]})
    assert c["coinfections"][0]["of_positive"] == 34


def test_died_le_patients():
    import pandas as pd
    from gtra import fulltext_clinical as CL
    t = pd.DataFrame({"oa_id": ["W1", "W2", "W3"], "evidence": "", "pathogen": "", "condition": "infection",
                      "n_patients": [3, 1, 2], "n_died": [1, 5, None]})
    k = CL.checks(t, {"W1": "", "W2": "", "W3": ""})
    assert k.died_le_patients.tolist() == [True, False, None]
