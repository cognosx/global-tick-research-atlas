import json
import pandas as pd
from gtra import entities as E


def test_dict_extract_and_abbreviations():
    t = "Borrelia afzelii in Ixodes ricinus from rodents in Sweden"
    a = "I. ricinus nymphs on dogs. B. garinii detected. Cattle treated with amitraz. Lyme borreliosis; CCHFV."
    d = E.dict_extract(t, a)
    assert "Ixodes ricinus" in d["tick_taxa"]
    assert {"Borrelia afzelii", "Borrelia garinii", "Crimean-Congo hemorrhagic fever virus"} <= set(d["pathogens"])
    assert {"rodents", "dogs", "cattle"} <= set(d["hosts"])
    assert d["study_countries"] == ["SWE"] and d["control_tools"] == ["amidine"]
    assert "Lyme borreliosis" in d["diseases"]


def test_llm_validate_filters_lists():
    o = E.llm_validate({"tick_taxa": "Ixodes ricinus", "hosts": ["Cattle", "aliens"], "methods": ["serology", "x"],
                        "study_countries": ["ken", "Kenya"], "control_tools": ["pyrethroid"],
                        "relations": [{"tick": "Ixodes ricinus", "pathogen": "Borrelia", "extra": 1}]})
    assert o["tick_taxa"] == ["Ixodes ricinus"] and o["hosts"] == ["cattle"] and o["methods"] == ["serology"]
    assert o["study_countries"] == ["KEN"] and o["relations"][0]["host"] == ""


def test_pubtator_facets():
    ann = json.dumps([{"type": "Species", "text": "Ixodes scapularis"}, {"type": "Species", "text": "Borrelia burgdorferi"},
                      {"type": "Disease", "text": "Lyme disease"}, {"type": "Chemical", "text": "permethrin"}])
    f = E.pubtator_facets(ann)
    assert f["tick_taxa"] == ["Ixodes scapularis"] and f["pathogens"] == ["Borrelia burgdorferi"]
    assert f["diseases"] == ["Lyme borreliosis"] and f["control_tools"] == ["pyrethroid"]


def test_pilot_sheet_roundtrip(tmp_path):
    n = 40
    scr = pd.DataFrame({"oa_id": [f"W{i}" for i in range(n)], "count_as_study": True,
                        "gtra_class": ["a", "b"] * (n // 2), "oa_title": ["Ixodes ricinus in cattle in Kenya"] * n,
                        "abstract": ["Rhipicephalus microplus resistance to amitraz " * 5 if i % 3 else "" for i in range(n)]})
    s = E.draw_pilot(scr, n=12)
    assert len(s) == 12 and s["_weight"].gt(0).all()
    llm = {r: {"tick_taxa": ["Ixodes ricinus"], "hosts": ["cattle"], "methods": ["field_collection"]} for r in s["oa_id"]}
    layers, _ = E.run_layers(s, llm)
    p = tmp_path / "sheet.xlsx"
    E.write_pilot_sheet(s, layers, p)
    res = E.score_pilot(p, layers)
    row = res[(res.facet == "tick_taxa") & (res.layer == "llm")].iloc[0]
    assert row.precision == 1.0


def test_normalization_v2():
    assert E.norm_item("tick_taxa", "Rhipicephalus (Boophilus) microplus (7-day-old unfed larvae)") == "Rhipicephalus microplus"
    assert E.norm_item("tick_taxa", "Boophilus microplus") == "Rhipicephalus microplus"
    assert E.norm_item("tick_taxa", "Rhipicephalus sanguineus lato sensu") == "Rhipicephalus sanguineus"
    assert E.norm_item("tick_taxa", "Hyalomma marginatum marginatum") == "Hyalomma marginatum"
    assert E.norm_item("pathogens", "Candidatus rickettsia mendelii") == "Candidatus Rickettsia mendelii"
    assert E.norm_item("diseases", "Lyme disease") == "lyme borreliosis"
    assert E.tidy("tick_taxa", ["Ixodes", "Ixodes ricinus"]) == ["Ixodes ricinus"]
    assert E.expand_abbrev(["R. microplus"], ["Rhipicephalus"]) == ["Rhipicephalus microplus"]
    d = E.dict_extract("Ticks on Jersey cows in New Jersey", "New Zealand white rabbits were used.")
    assert d["study_countries"] == []
