import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gtra import fulltext_gaps as GP
from gtra import regression as RG


def test_cues_and_noise():
    s = GP.snippets("T", "", "## Discussion\nTicks were collected in May. Further studies are needed to assess the "
                    "vector competence of H. lusitanicum. The detection limit was 10 copies.\n## Conclusion\nWe "
                    "recommend acaricide rotation. A limitation of this study is the small sample.")
    assert "Further studies" in s and "We recommend" in s and "limitation of this study" in s
    assert "collected in May" not in s and "detection limit" not in s
    assert s.splitlines()[0].startswith("- [CONCLUSION]")


def test_validate_and_public():
    o = GP.validate_gaps({"items": [{"kind": "gap", "topic": "vector_competence_transmission", "audience": "x",
                                     "organism": "H. lusitanicum", "country": "Spain", "summary": "vector competence of "
                                     "H. lusitanicum for CCHFV", "section": "[DISCUSSION]", "evidence": "remains unknown"},
                                    {"kind": "gap", "summary": ""}]})
    assert len(o["items"]) == 1 and o["items"][0]["country"] in ("ESP", "") and o["items"][0]["audience"] == "not_stated"
    t = GP.checks(GP.table({"W1": o}), {"W1": "the vector competence remains unknown"})
    assert t.evidence_in_text[0] and "evidence" not in GP.public(t)


def test_regression_cases_load():
    assert len(RG.load_cases("gaps")) >= 4 and len(RG.records(RG.load_cases("gaps"))) >= 4
    assert {c["id"] for c in RG.load_cases("facts")} >= {"F13", "F14"}


def test_should_sentences():
    s = GP.snippets("T", "", "## Conclusion\nFarmers should be trained on correct acaricide dilution. "
                    "It should be noted that only adults were sampled.")
    assert "Farmers should be trained" in s and "should be noted" not in s
