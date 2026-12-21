"""Abbreviations defined in the papers themselves (rules only, no network)."""
import pandas as pd

from gtra import abbreviations as A

T1 = ("We detected Awat tick nairovirus (ATNV) in pooled ticks. ATNV was sequenced with a standard protocol. "
      "The polymerase chain reaction (PCR) was run twice, and the 95 % confidence interval (CI) is given.")
T2 = "BLTV1 (Bole tick virus 1) and Bole tick virus 2 (BLTV2) were both present."
T3 = "Borrelia burgdorferi was found in 12 ticks; B. burgdorferi was also detected in two hosts. Borrelia afzelii too."
T4 = "Here we use Nairobi sheep disease virus, hereafter NSDV, from archived samples."


def test_expand_patterns():
    assert A.expand("ATNV", T1)[:2] == ("Awat tick nairovirus", "paren_after")
    assert A.expand("BLTV1", T2)[:2] == ("Bole tick virus 1", "paren_before")
    assert A.expand("BLTV2", T2)[0] == "Bole tick virus 2"
    assert A.expand("NSDV", T4)[:2] == ("Nairobi sheep disease virus", "hereafter")
    # never an acronym that is not an organism, and no definition -> nothing
    assert A.expand("PCR", T1)[0] == "" and A.expand("CI", T1)[0] == "" and A.expand("ZZZV", T1)[0] == ""


def test_initialism():
    name, how, ev = A.initialisms("B. burgdorferi", T3)
    assert name == "Borrelia burgdorferi" and "genus found" in how and ev
    assert A.initialisms("ATNV", T3)[0] == "" and A.initialisms("X. unknownus", "no genus here")[0] == ""


def test_expansions_and_lexicon():
    q = pd.DataFrame({"facet": ["pathogens", "pathogens", "pathogens"], "found_as": ["ATNV", "B. burgdorferi", "QQQ"],
                      "cleaned": ["ATNV", "B. burgdorferi", "QQQ"], "decision": ["", "", ""],
                      "papers": ["W1", "W3", "W1 W3"]})
    out = A.expansions(q, {"W1": T1, "W3": T3})
    assert out.suggested_name.tolist() == ["Awat tick nairovirus", "Borrelia burgdorferi", ""]
    assert out.source.tolist()[:2] == ["paper_definition", "paper_definition"]
    assert out.suggested_level.tolist()[:2] == ["species", "species"]
    dec = out.assign(decision=["accept", "edit", ""], edit_name=["", "Borrelia burgdorferi", ""])
    lex = A.lexicon(dec)
    assert set(lex.term) == {"ATNV", "B. burgdorferi"}
    q2 = pd.DataFrame({"facet": ["pathogens"], "found_as": ["ATNV"], "cleaned": ["ATNV"], "decision": [""]})
    assert A.apply_lexicon(q2, lex).suggested_name.iloc[0] == "Awat tick nairovirus"


def test_add_papers():
    lay = pd.DataFrame({"record_no": [1, 2], "oa_id": ["W1", "W2"], "facet": ["pathogens", "pathogens"],
                        "layer": "llm", "items": [["ATNV"], ["ATNV", "X"]]})
    q = pd.DataFrame({"facet": ["pathogens"], "found_as": ["ATNV"]})
    assert A.add_papers(q, lay).papers.iloc[0] == "W1 W2"


def test_scope_codes():
    lay = pd.DataFrame({"record_no": [1, 2, 3], "oa_id": ["W1", "W2", "W3"], "facet": ["pathogens"] * 3,
                        "layer": "llm", "items": [["ATNV"], ["AT"], ["AT"]]})
    add = pd.DataFrame([{"term": "ATNV", "facet": "pathogens", "name": "Rickettsia", "papers": ""},
                        {"term": "AT", "facet": "pathogens", "name": "Amblyomma testudinarium", "papers": ""},
                        {"term": "Hyalomma marginatum", "facet": "tick_taxa", "name": "Hyalomma marginatum", "papers": ""}])
    out, review = A.scope_codes(add, lay, max_papers=1)
    assert out.papers.tolist() == ["W1", "", ""]              # a code in 1 paper scoped; AT in 2 papers -> review; a real name untouched
    assert review.term.tolist() == ["AT"] and review.papers_found.iloc[0] == 2
