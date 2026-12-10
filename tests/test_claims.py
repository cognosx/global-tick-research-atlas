import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import fulltext_claims as C
from gtra import regression as RG


def test_snippets_keep_claims_drop_noise():
    t = ("## methods\n## 2.1 Study area\nThe first author collected ticks on the first day. Plasmid was introduced into a "
         "pGEM vector.\n\n## discussion\nTo our knowledge, this is the first record of Hyalomma marginatum in Germany. "
         "H. longicornis was introduced into the United States.")
    s = C.snippets("Ticks in Germany", "", t)
    assert "[DISCUSSION] To our knowledge, this is the first record" in s
    assert "introduced into the United States" in s
    assert "first author" not in s and "pGEM" not in s
    assert C.snippets("x", "", "## results\nNothing new here.") == ""


def test_validate_and_checks():
    o = C.validate_claims({"claims": [
        {"type": "first_record", "organism": "Hyalomma marginatum", "organism_kind": "tick", "place": "Germany",
         "country": "Germany", "scope": "country", "own": "true", "section": "[DISCUSSION]",
         "evidence": "To our knowledge, this is the first record of Hyalomma marginatum in Germany."},
        {"type": "nonsense", "organism": "Rickettsia raoultii", "own": True, "country": "ESP",
         "evidence": "Rickettsia raoultii was first reported in Spain in 2008 [12]."},
        {"type": "first_record", "organism": ""}]})
    c = o["claims"]
    assert len(c) == 2 and c[0]["country"] == "DEU" and c[0]["own"] is True and c[0]["hedged"] is True
    assert c[0]["section"] == "discussion" and c[1]["type"] == "other_first"
    t = C.checks(C.table({"W1": o}), {"W1": "To our knowledge, this is the first record of Hyalomma marginatum in "
                                            "Germany. Rickettsia raoultii was first reported in Spain in 2008 [12]."})
    assert t.evidence_in_text.all() and t.organism_in_evidence.all()
    assert t.own_suspect.tolist() == [False, True]


def test_earlier_in_corpus():
    t = C.table({"W2": {"claims": [{"type": "first_record", "organism": "H. marginatum", "organism_kind": "tick",
                                    "with": "", "place": "", "country": "DEU", "scope": "country", "own": True,
                                    "hedged": False, "section": "results", "evidence": ""}]}})
    occ = pd.DataFrame({"oa_id": ["W1", "W3"], "scientificName": ["Hyalomma marginatum"] * 2,
                        "country": ["DEU", "DEU"], "status": ["present", "present"]})
    men = pd.DataFrame({"oa_id": ["W0"], "name": ["Hyalomma marginatum"], "country": ["DEU"]})
    e = C.earlier_in_corpus(t, occ, None, {"W0": 2001, "W1": 2015, "W2": 2019, "W3": 2021}, men)
    assert e.earlier_papers.tolist() == ["W1"] and e.earlier_mentions.tolist() == ["W0"]


def test_regression_cases_score():
    cases = RG.load_cases("claims")
    assert len(cases) >= 12
    c1 = next(c for c in cases if c["id"] == "C01")
    ans = {RG._oa_id(c1): {"claims": [{"type": "first_record", "organism": "Hyalomma marginatum", "country": "DEU",
                                       "own": True}]}}
    s = RG.score_facts([c1], ans)
    assert s.passed.all()


def test_claim_limited_to_a_tick_and_scope():
    base = {"organism_kind": "pathogen", "qualifier": "", "place": "", "hedged": False, "section": "discussion", "evidence": ""}
    t = C.table({"W2": {"claims": [
        dict(base, type="first_record", organism="R. africae", with_="", country="UGA", scope="country", own=True),
        dict(base, type="first_record", organism="R. africae", country="UGA", scope="country", own=True,
             **{"with": "Rh. appendiculatus"}),
        dict(base, type="first_record", organism="R. africae", country="UGA", scope="region", own=True),
        dict(base, type="first_record", organism="it", country="UGA", scope="country", own=True)]}})
    t["with"] = t["with"].fillna("")
    prev = pd.DataFrame({"oa_id": ["W1"], "pathogen": ["Rickettsia africae"], "tested_organism": ["Amblyomma variegatum"],
                         "country": ["UGA"], "setting": ["field"], "n_positive": [3]})
    e = C.earlier_in_corpus(C.checks(t, {"W2": ""}), None, prev, {"W1": 2013, "W2": 2023})
    assert e.earlier_papers.tolist() == ["W1", "", "", ""]
    assert e.earlier_checked.tolist() == [True, True, False, False]
    assert e.organism_unresolved.tolist() == [False, False, False, True]


def test_citation_check():
    import pandas as pd
    from gtra import fulltext_claims as CC
    t = pd.DataFrame({"oa_id": ["W5", "W6", "W7", "W8", "W9"],
                      "earlier_papers": ["W1 W2", "W1", "", "W3", ""], "earlier_mentions": ["", "", "", "", "W4"],
                      "earlier_checked": [True, True, True, True, True]})
    refs = CC.references_from_works(pd.DataFrame({"oa_id": ["W5", "W6", "W7", "W8", "W9"],
                                                  "oa_referenced_works": [["https://openalex.org/W2"], ["W9"], [], None, '["W0"]']}))
    c = CC.citation_check(t, refs)
    assert list(c.citation_status) == ["earlier_cited", "earlier_not_cited", "no_earlier", "refs_unknown",
                                       "only_mentions_not_cited"]
    assert c.earlier_cited_records[0] == "W2"


def test_qualifier_info():
    from gtra import fulltext_claims as C
    assert C.qualifier_info("методом ПЦР") == ("molecular_detection", "cyrillic")
    assert C.qualifier_info("в Ставропольском крае") == ("geographic_scope", "cyrillic")
    assert C.qualifier_info("questing") == ("questing", "latin") and C.qualifier_info("") == ("", "")


def test_qualifier_categories_order():
    from gtra import fulltext_claims as C
    assert C.qualifier_info("seropositive")[0] == "serology"
    assert C.qualifier_info("established populations")[0] == "established_population"
    assert C.qualifier_info("complete mitochondrial genome")[0] == "genome_sequence"
    assert C.qualifier_info("acaricide resistance")[0] == "acaricide_control"
    assert C.qualifier_info("in ticks associated with horses")[0] == "on_host"
