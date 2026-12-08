import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import id_keys as K


def test_parse():
    k = K.parse("Aragão & Fonseca (1961) and Battesti et al. (2006)")
    assert [x["year"] for x in k] == [1961, 2006] and k[1]["key"].startswith("Barros-Battesti")
    assert K.parse("Walker et al.")[0]["year"] == 2003
    assert K.parse("Roberts, 1970; Barker and Walker, 2014")[1]["key_region"] == "Oceania"
    assert K.parse("standard taxonomic keys")[0]["kind"] == "unnamed"
    assert K.parse("Estrada-Pena et al. (2004)")[0]["kind"] == "regional_key"


def test_per_paper_and_region():
    s = pd.DataFrame({"oa_id": ["W1", "W2", "W3"],
                      "identification_key": ["Hoogstraal 1956", "Walker et al. 2003; Apanaskevich & Horak 2005", "Estrada-Peña et al. 2004"]})
    t = K.table(s, {"W1": 2020, "W2": 2021, "W3": 2019}, {"W1": "Asia", "W2": "Africa", "W3": "Asia"})
    pp = K.per_paper(t).set_index("oa_id")
    assert pp.loc["W1", "newest_key_age"] == 64 and not pp.loc["W1", "own_region_key"]
    assert pp.loc["W2", "newest_key_year"] == 2005 and pp.loc["W2", "own_region_key"]
    r = K.by_region(pp.reset_index())
    assert set(r.index) == {"Asia", "Africa"}
