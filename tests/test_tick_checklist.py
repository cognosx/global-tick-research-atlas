"""World list of hard ticks: country parsing, name status, range and complex flags (no network)."""
import pandas as pd

from gtra import tick_checklist as TC

DIST = ("Afrotropical: 1) Angola, 2) Ivory Coast, 3) Mali (south), 4) S ã o Tomé and Príncipe; Australasian: 1) East Timor; "
        "Oriental: 1) China (south), 2) Japan (the Ryukyu Islands); remote islands: 1) Pacific Ocean Islands (central) "
        "in Samoa and Tonga (Hoogstraal et al. 1968 b, Li et al. 2022).")


def _wl():
    return pd.DataFrame([
        {"name": "Rhipicephalus microplus", "genus": "Rhipicephalus", "backbone_key": "100", "countries_iso3": "BRA|IND|ZAF"},
        {"name": "Hyalomma rufipes", "genus": "Hyalomma", "backbone_key": "200", "countries_iso3": "ZAF|EGY"},
        {"name": "Ixodes ricinus", "genus": "Ixodes", "backbone_key": "300", "countries_iso3": "FRA|DEU|ESP"},
        {"name": "Amblyomma cajennense", "genus": "Amblyomma", "backbone_key": "400", "countries_iso3": "BRA|PER"}])


def test_parse_distribution():
    p = TC.parse_distribution(DIST)
    assert {"AGO", "CIV", "MLI", "STP", "TLS", "CHN", "JPN", "WSM", "TON"} <= set(p["iso3"])
    assert p["regions"][:3] == ["Afrotropical", "Australasian", "Oriental"]


def test_check_names():
    gb = pd.DataFrame([{"query": "Boophilus annulatus x", "gbif_key": "100", "gbif_name": "Rhipicephalus microplus"},
                       {"query": "Ixodes ricinus-like", "gbif_key": "999", "gbif_name": "Ixodes ricinus"}])
    n = TC.check_names(["Rhipicephalus (Boophilus) microplus", "Boophilus microplus", "Hyalomma marginatum rufipes",
                        "Ornithodoros moubata", "Ixodes", "Ixodes sp.", "Ixodes ricinus s.l.", "Foo bar",
                        "Boophilus annulatus x", "Ixodes ricinus-like"], _wl(), gb).set_index("name")
    assert n.loc["Rhipicephalus (Boophilus) microplus", "wl_status"] == "valid"
    assert n.loc["Boophilus microplus", ["wl_status", "wl_name"]].tolist() == ["synonym", "Rhipicephalus microplus"]
    assert n.loc["Hyalomma marginatum rufipes", "wl_name"] == "Hyalomma rufipes"
    assert n.loc["Ornithodoros moubata", "wl_status"] == "soft_tick"
    assert n.loc["Ixodes", "wl_status"] == "genus" and n.loc["Ixodes sp.", "wl_status"] == "genus"
    assert n.loc["Ixodes ricinus s.l.", "wl_status"] == "valid" and n.loc["Foo bar", "wl_status"] == "not_listed"
    assert n.loc["Boophilus annulatus x", "wl_via"] == "GBIF backbone key"
    assert n.loc["Ixodes ricinus-like", ["wl_status", "wl_name"]].tolist() == ["synonym", "Ixodes ricinus"]


def test_check_records():
    wl = _wl()
    dwc = pd.DataFrame({"scientificName": ["Rhipicephalus microplus", "Rhipicephalus microplus", "Amblyomma cajennense",
                                           "Hyalomma rufipes", "Ornithodoros moubata"],
                        "countryCode": ["BR", "AU", "BR", "ZA", "TZ"], "eventDate": ["2010", "2005", "2008", "", "2019"],
                        "references": ["W1", "W2", "W3", "W4", "W5"]})
    names = TC.check_names(dwc.scientificName, wl)
    d = TC.check_records(dwc, wl, names, year=pd.Series([2012, 2006, 2009, 2020, 2019]))
    # R. microplus in Australia = R. australis (group, not an error)
    assert d.in_known_range.tolist()[:4] == [True, None, True, True] and d.in_known_range.iloc[4] is None
    assert "R. australis" in d.taxon_complex.iloc[1] and "s.l." in d.taxon_complex.iloc[2] and d.taxon_complex.iloc[0] == ""
    s = TC.summary(d).set_index("what").records
    assert s["outside known range (to review)"] == 0 and s["kept at complex level (dated)"] == 2
    d2 = TC.check_records(dwc.assign(countryCode=["BR", "US", "BR", "ZA", "TZ"]), wl, names, year=pd.Series([2012, 2016, 2009, 2020, 2019]))
    assert TC.outside_range(d2).iloc[0].tolist() == ["Rhipicephalus microplus", "US", 1, 1]


def test_list_fixes_and_range_complexes():
    wl = pd.DataFrame([{"name": "Amblyoma tigrinum", "genus": "Amblyoma", "backbone_key": "", "countries_iso3": "ARG"},
                       {"name": "Rhipicephalus sanguineus", "genus": "Rhipicephalus", "backbone_key": "", "countries_iso3": "FRA|ESP"},
                       {"name": "Hyalomma scupense", "genus": "Hyalomma", "backbone_key": "", "countries_iso3": "RUS"}])
    n = TC.check_names(["Amblyomma tigrinum", "Hyalomma detritum", "Ixodes a and Ixodes b", "Rhipicephalus sanguineus"], wl).set_index("name")
    assert n.loc["Amblyomma tigrinum", "wl_status"] == "valid"
    assert n.loc["Hyalomma detritum", "wl_name"] == "Hyalomma scupense"
    assert n.loc["Ixodes a and Ixodes b", "wl_status"] == "not_species"
    dwc = pd.DataFrame({"scientificName": ["Rhipicephalus sanguineus", "Rhipicephalus sanguineus"], "countryCode": ["IR", "FR"],
                        "eventDate": ["2023", "2023"], "references": ["W1", "W2"]})
    d = TC.check_records(dwc, wl, TC.check_names(dwc.scientificName, wl))
    assert d.in_known_range.iloc[0] is None and "s.l." in d.taxon_complex.iloc[0] and d.in_known_range.iloc[1] == True
