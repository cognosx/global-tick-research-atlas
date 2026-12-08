import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import awards as AW

REC = {"id": "https://openalex.org/G1", "display_name": "Ticks in Kenya", "funder_award_id": "R01AI1",
       "funder": {"id": "https://openalex.org/F9", "display_name": "NIH"}, "amount": 100000, "currency": "USD",
       "start_year": 2015, "end_year": 2019, "lead_investigator": {"given_name": "A", "family_name": "B",
       "institutions": [{"country_code": "US"}]}}


def fake(url, params):
    f = params["filter"]
    if f.startswith("id:"):
        return {"results": [REC] if "G1" in f else []}
    return {"results": [REC] if "R01AI1" in f else []}


def test_cache_table_timing(tmp_path):
    c = AW.AwardCache(tmp_path / "a.json", fake)
    c.by_ids(["G1", "G2"])
    assert c.data["ids"]["G2"] == {} and c.data["ids"]["G1"]["pi_country"] == "USA"
    c.by_funder_award([("F9", "Grant No. R01 AI1")])
    assert c.data["pairs"]["F9|R01 AI1"] == "G1"
    pa = pd.DataFrame({"oa_id": ["W1", "W2", "W3", "W4"], "award_id": ["G1"] * 4})
    t = AW.table(pa, c, {"W1": 2014, "W2": 2017, "W3": 2021, "W4": 2025})
    assert list(t.timing) == ["before_start", "during", "after_end_0_2y", "after_end_3y_plus"]
    assert "pi_family" not in AW.public(t)
    pp = AW.per_paper(t)
    assert pp.amount_by_currency[0] == "USD 100,000"
