import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json

import pandas as pd

from gtra import authorship as A

AUTH = ["Maxime Descartes Mbogning Fonkou", "Jean-Pierre Kamga", "Aisha Bello", "John Smith"]


def test_initials():
    v = A.initials_variants("Maxime Descartes Mbogning Fonkou")
    assert {"MDMF", "MF"} <= v
    assert "JPK" in A.initials_variants("Jean-Pierre Kamga")


def test_credit_and_sentences():
    d = A.parse_contributions("Conceptualization: M.D.M.F., J.S.; Investigation: A.B., J.-P.K.; "
                              "Writing – original draft: J.S.; Writing – review & editing: all authors.", AUTH)
    got = set(zip(d.author_order, d.role))
    assert (1, "conceptualization") in got and (4, "writing_original") in got and (3, "lab_work") in got
    assert {(i, "writing_review") for i in (1, 2, 3, 4)} <= got
    d = A.parse_contributions("AB and JPK collected the ticks. JS analysed the data and wrote the manuscript.", AUTH)
    got = set(zip(d.author_order, d.role))
    assert {(3, "fieldwork_sampling"), (2, "fieldwork_sampling"), (4, "formal_analysis"), (4, "writing_original")} <= got
    assert not any(r == "writing_original" and o != 4 for o, r in got)


def test_hands_and_minds_and_gender(tmp_path):
    c = pd.DataFrame({"oa_id": ["W1"] * 3, "author_order": [3, 4, 4],
                      "role": ["fieldwork_sampling", "formal_analysis", "writing_original"], "matched_by": "initials"})
    au = pd.DataFrame({"oa_id": ["W1"] * 4, "author_order": [1, 2, 3, 4], "iso3": ["CMR", "CMR", "NGA", "USA"]})
    h = A.hands_and_minds(A.roles_per_paper(c, au, {"W1": "NGA"}))
    assert bool(h.local_hands_foreign_minds[0])
    p = tmp_path / "g.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in [
        {"key": "Aisha Bello||NG", "gender": "female", "prob": 0.97},
        {"key": "John Smith||US", "gender": "male", "prob": 0.99},
        {"key": "Jean-Pierre Kamga||CM", "gender": "male", "prob": 0.5}]))
    cache = A.load_gender(p)
    a = pd.DataFrame({"oa_id": ["W1"] * 3, "author_order": [1, 2, 3], "author_name": ["Aisha Bello", "Jean-Pierre Kamga", "John Smith"],
                      "countries": ["NG", "CM", "GB"]})
    g = A.gender_positions(a, cache).iloc[0]
    assert g.first_gender == "F" and g.last_gender == "M" and g.n_known == 2


def test_load_gender_missing_path():
    from gtra import authorship as A
    assert A.load_gender("") == {} and A.load_gender(".") == {} and A.load_gender("/no/such/file.jsonl") == {}
