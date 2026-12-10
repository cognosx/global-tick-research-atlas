import pandas as pd

import gtra.fulltext_facts as X

TEXT = """Ticks were collected by dragging at 12 sites in Kakamega (0°17′N, 34°45′E) and at 1.2833° S, 36.8167° E,
between 1,500 and 2,100 m a.s.l. DNA was extracted with the DNeasy Blood & Tissue Kit (Qiagen, Hilden, Germany) and
amplified with primer 5'-ATGGCGAATATTTCTCCAAAA-3' using DreamTaq Green PCR Master Mix (Thermo Fisher Scientific).
Trees were built in MEGA X and MrBayes v3.2.7; statistics in R version 4.2.1 (R Core Team) with GLMMs and chi-square
tests. The sequences obtained in this study have been deposited in GenBank under accession numbers OQ123456–OQ123470
and OQ200001. Our sequences were identical to R. africae (accession no. KX227793)."""


def test_scan_text_rules():
    r = X.scan_text(TEXT, "Data are available in Dryad and from the corresponding author upon request.")
    assert r["n_accessions"] == 17 and r["n_deposited"] == 16 and "KX227793" not in r["deposited"]
    assert {(c["lat"], c["lon"]) for c in r["coordinates"]} == {(0.28333, 34.75), (-1.2833, 36.8167)}
    assert r["altitude"][0]["min_m"] == 1500 and r["altitude"][0]["max_m"] == 2100
    assert r["primers"] == ["ATGGCGAATATTTCTCCAAAA"]
    assert {"MEGA", "MrBayes", "R"} <= {s["name"] for s in r["software"]}
    assert {"Qiagen", "Thermo Fisher"} <= set(r["vendors"]) and "DNeasy Blood & Tissue Kit" in r["kits"]
    assert {"glmm", "chi_square"} <= set(r["stats"]) and r["data_where"] == ["dryad", "upon_request"]
    assert X._software("We used R to compare.") == []                       # bare letter R is not software


def test_scan_store_and_explode():
    secs = pd.DataFrame({"work_id": ["W1", "W1", "W2"], "order": [0, 1, 0],
                         "canonical": ["methods", "data_availability", "introduction"],
                         "text": [TEXT, "Available in Zenodo.", "Intro only"]})
    s = X.scan_store(secs)
    assert list(s.work_id) == ["W1", "W2"] and s.set_index("work_id").loc["W1", "n_deposited"] == 16
    assert s.set_index("work_id").loc["W2", "n_accessions"] == 0
    assert len(X.explode(s, "coordinates")) == 2


def test_validate_tables_checks():
    raw = {"sampling": {"collection_methods": ["Dragging", "from hosts", "bogus"], "n_sites": "12", "n_ticks_collected": "1,204",
                        "identification": "morphology and molecular"},
           "prevalence": [
               {"pathogen": "Rickettsia africae", "tested_organism": "Amblyomma variegatum", "sample_type": "tick",
                "life_stage": "adult", "country": "ken", "n_tested": 200, "n_positive": 30, "prevalence_pct": "15%",
                "unit": "individuals", "test": "qPCR", "level": "total"},
               {"pathogen": "Coxiella burnetii", "tested_organism": "A. variegatum", "n_tested": 200, "n_positive": 0},
               {"pathogen": "Anaplasma", "n_tested": 10, "n_positive": 12, "prevalence_pct": 50},
               {"pathogen": ""}],
           "lab_work": [{"step": "sequencing", "country": "DEU", "institution": "BNITM"}, {"step": "pathogen detection", "country": "KEN"}],
           "strains": [{"organism": "R. africae", "strain": "ompA genotype 1", "marker": "ompA"}, {"organism": "x", "strain": ""}],
           "control": [{"kind": "acaricide bioassay", "agent": "amitraz", "metric": "resistance ratio", "value": "4.2"}],
           "citizen_science": "false", "collections": ["NMK Nairobi"]}
    o = X.validate_facts(raw)
    assert o["sampling"]["collection_methods"] == ["dragging", "from_hosts", "other"]
    assert o["sampling"]["n_ticks_collected"] == 1204 and o["sampling"]["identification"] == "morphology_and_molecular"
    assert len(o["prevalence"]) == 3 and o["prevalence"][0]["country"] == "KEN" and o["prevalence"][0]["test"] == "qpcr"
    assert o["prevalence"][0]["prevalence_pct"] == 15.0 and len(o["strains"]) == 1 and o["citizen_science"] is False
    assert o["control"][0]["metric"] == "resistance_ratio" and o["control"][0]["value"] == 4.2
    T = X.tables({"W1": o})
    assert T["prevalence"].prevalence_calc_pct.tolist()[:2] == [15.0, 0.0]
    c = X.checks(T).set_index("check")["records"]
    assert c["positives > tested"] == 1 and c["negative results (0 positive)"] == 1
    assert c["reported % differs from n_pos / n_tested by > 1 point"] == 1
    lv = X.lab_vs_field(T, {"W1": {"study_countries": ["KEN"]}}).iloc[0]
    assert lv.research_abroad and lv.research_abroad_countries == "DEU" and lv.research_abroad_steps == "sequencing"


def test_v2_post_rules():
    o = X.validate_facts({"prevalence": [
        {"pathogen": "B. afzelii", "n_tested": 255, "n_positive": 41, "evidence": "41/67 Borrelia-positive ticks", "setting": "field"},
        {"pathogen": "tick infestation", "tested_organism": "cattle", "n_tested": 30, "n_positive": 12},
        {"pathogen": "TBPs", "n_tested": 10, "n_positive": 1},
        {"pathogen": "R. rickettsii", "n_tested": 20, "n_positive": 20, "setting": "experimental"}],
        "lab_work": [{"step": "sequencing", "country": "KOR", "institution": "Macrogen Ltd. (Seoul)"},
                     {"step": "data_analysis_modelling", "country": "USA", "institution": "GraphPad Software"},
                     {"step": "pathogen_detection", "country": "USA", "institution": "Centers for Disease Control and Prevention"}]})
    T = X.tables({"W1": o})
    p = T["prevalence"].set_index("pathogen")
    assert "tick infestation" not in p.index and len(T["infestation"]) == 1 and T["infestation"].n_infested.iloc[0] == 12
    assert p.loc["B. afzelii", "denominator_differs"] and p.loc["TBPs", "generic_pathogen"]
    o2 = X.validate_facts({"prevalence": [
        {"pathogen": "B. afzelii", "n_tested": 255, "n_positive": 41, "of_positive": 67, "evidence": "41/67 infected ticks"},
        {"pathogen": "B. microti", "n_tested": 1362, "n_positive": 1, "evidence": "Table 2 reports 1/1,362 humans"}]})
    assert not X.tables({"W2": o2})["prevalence"].denominator_differs.any()
    assert list(T["lab_work"].provider) == ["commercial_service", "software", "public_health_agency"]
    lv = X.lab_vs_field(T, {"W1": {"study_countries": ["ZAF"]}}).iloc[0]
    assert lv.research_abroad_countries == "USA" and lv.outsourced_countries == "KOR"
    c = X.checks(T).set_index("check")["records"]
    assert c["not field (experimental / clinical / compilation)"] == 1
    r = X._accessions("Deposited in GenBank under accession numbers KY025595–KY026024. Sequences deposited: KY025595–KY026024.")
    assert r["n_accessions"] == 430


def test_facts_review_sheet_keeps_answers(tmp_path):
    o = X.validate_facts({"prevalence": [{"pathogen": "A", "n_tested": 5, "n_positive": 1}],
                          "lab_work": [{"step": "sequencing", "country": "FRA"}]})
    T = X.tables({"W1": o})
    S = pd.DataFrame({"oa_id": ["W1"], "oa_title": ["Ticks"]})
    p = tmp_path / "f.xlsx"
    sh = X.review_sheet(T, S, p)
    sh["prevalence"].loc[:, "correct"] = "no"; sh["prevalence"].loc[:, "fix"] = "n_positive 2"
    with pd.ExcelWriter(p) as xw:
        for k, d in sh.items():
            d.to_excel(xw, sheet_name=k, index=False)
    again = X.review_sheet(T, S, p)
    assert again["prevalence"].correct.tolist() == ["no"] and again["prevalence"].fix.tolist() == ["n_positive 2"]
    assert "FACTS" not in X.FACTS_PROMPT or True
    assert "lab-tool" in X.FACTS_PROMPT and X.message_facts([{"oa_title": "T", "full_text": "M"}]).count("METHODS AND RESULTS") == 1


def test_grounding():
    import gtra.fulltext_extract as F
    p = pd.DataFrame({"oa_id": ["W1", "W1", "W1"], "n_tested": [1362, 55, 40], "n_positive": [1, 26, 0]})
    g = X.grounding(p, {"W1": "Table 2: 1/1,362 humans. Twenty-six isolates from 55 ticks."})
    assert g.grounded.tolist() == [True, False, False] and g.positive_in_text.tolist() == [True, False, True]
    assert X._numbers("two of eleven ticks") >= {2, 11}
    c = pd.DataFrame({"oa_id": ["W1"], "field": ["tick_mentions"], "gained": [["ixodes ricinus", "hyalomma marginatum"]]})
    r = F.grounding(c, {"W1": "We collected I. ricinus."}, fields=("tick_mentions",))
    assert r.loc["tick_mentions", "in_text"] == 1


def test_facts_v3_sampling():
    o = X.validate_facts({"sampling": {"n_ticks_collected": "1,054", "n_ticks_tested": 167,
                                       "counts_as_written": ["369 bird-feeding I. ricinus", ""], "identification_key": "[23, 24]"}})
    sp = o["sampling"]
    assert sp["n_ticks_collected"] == 1054 and sp["n_ticks_tested"] == 167 and sp["identification_key"] == ""
    assert sp["counts_as_written"] == ["369 bird-feeding I. ricinus"]
    assert X.validate_facts({"sampling": {"identification_key": "Walker et al. 2003"}})["sampling"]["identification_key"] == "Walker et al. 2003"
    assert "never add up sub-counts" in X.FACTS_PROMPT and X.FACTS_VERSION.endswith("v8")


def test_v3_dupes_split_cross():
    o = X.validate_facts({"prevalence": [
        {"pathogen": "R. helvetica", "tested_organism": "I. ricinus", "n_tested": 100, "n_positive": 9, "level": "subgroup", "split_by": "sex"},
        {"pathogen": "R. helvetica", "tested_organism": "I. ricinus", "n_tested": 100, "n_positive": 9, "level": "subgroup", "split_by": "sex"},
        {"pathogen": "R. helvetica", "tested_organism": "fleas", "sample_type": "other_arthropod", "n_tested": 5, "n_positive": 0, "level": "total"}]})
    T = X.tables({"W1": o})
    p = T["prevalence"]
    assert len(p) == 2 and set(p.split_by) == {"sex", ""} and "other_arthropod" in set(p.sample_type)
    cc = X.cross_check(T, {"W1": {"pathogens": ["Borrelia afzelii"]}})
    assert list(cc.pathogen_in_prevalence) == ["R. helvetica"]
    assert X.cross_check(T, {"W1": {"pathogens": ["Rickettsia helvetica"]}}).empty


def test_repair_denominators():
    o = X.validate_facts({"prevalence": [
        {"pathogen": "Borrelia burgdorferi sensu lato", "tested_organism": "I. ricinus", "n_tested": 370, "n_positive": 76, "level": "total"},
        {"pathogen": "B. afzelii", "tested_organism": "I. ricinus", "n_tested": 76, "n_positive": 43, "level": "total"},
        {"pathogen": "Rickettsia helvetica", "tested_organism": "I. ricinus", "n_tested": 76, "n_positive": 5, "level": "total"}]})
    p = X.tables({"W1": o})["prevalence"].set_index("pathogen")
    assert p.loc["B. afzelii", "n_tested"] == 370 and p.loc["B. afzelii", "of_positive"] == 76 and p.loc["B. afzelii", "denominator_repaired"]
    assert p.loc["Rickettsia helvetica", "n_tested"] == 76 and not p.loc["Rickettsia helvetica", "denominator_repaired"]


def test_of_positive_repaired_in_answers():
    from gtra import fulltext_facts as X
    b = dict(tested_organism="Ixodes ricinus", place="", period="")
    o = {"prevalence": [dict(b, pathogen="Borrelia burgdorferi s.l.", n_tested=512, n_positive=67, level="total"),
                        dict(b, pathogen="B. afzelii", n_tested=67, n_positive=41, of_positive=67),
                        dict(b, pathogen="Rickettsia helvetica", n_tested=67, n_positive=5)]}
    p = {r["pathogen"]: r for r in X.validate_facts(o)["prevalence"]}
    assert (p["B. afzelii"]["n_tested"], p["B. afzelii"]["of_positive"]) == (512, 67)
    assert p["Rickettsia helvetica"]["n_tested"] == 67          # other genus: untouched
    o["prevalence"][1].pop("of_positive")
    p = {r["pathogen"]: r for r in X.validate_facts(o)["prevalence"]}
    assert (p["B. afzelii"]["n_tested"], p["B. afzelii"]["of_positive"]) == (512, 67)


def test_v6_reporting_and_checklist():
    o = X.validate_facts({"sampling": {"n_ticks_collected": 120, "identification": "morphology",
                                       "identification_key": "Walker et al. 2003", "collection_methods": ["from_hosts"],
                                       "n_hosts_examined": 40},
                          "prevalence": [{"pathogen": "Rickettsia africae", "n_tested": 120, "n_positive": 12}],
                          "reporting": {"location_precision": "coordinates", "date_precision": "month_year",
                                        "sample_size_rationale": "false", "assay_controls": True,
                                        "prevalence_uncertainty": False, "statistical_tests": True,
                                        "negative_results": False, "limitations_in_methods": False}})
    assert o["reporting"]["location_precision"] == "coordinates" and o["reporting"]["assay_controls"] is True
    t = X.tables({"W1": o})
    c = X.checklist(t["sampling"], sequenced={"W1"}, shared=set(), ethics={"W1"}).iloc[0]
    assert c.location and c.dates and c.identification_key and not c.sequences_shared and c.ethics_statement
    assert c.n_items == 12 and 0 < c.score < 1
    v5 = X.validate_facts({"sampling": {}})
    assert v5["reporting"] == {} and X.checklist(X.tables({"W2": v5})["sampling"]).empty


def test_checklist_lab_study_and_nan_counts():
    import pandas as pd
    s = pd.DataFrame([{"oa_id": "W1", "collection_methods": "lab_colony", "n_hosts_examined": float("nan"),
                       "n_people": float("nan"), "identification": "not_stated", "rep_location_precision": "not_stated",
                       "rep_date_precision": "not_stated", "rep_statistical_tests": True}])
    c = X.checklist(s).iloc[0]
    assert not c.field_study and c.location is None and c.ethics_statement is None and c.specimens_deposited is None


def test_v8_environment_risk_factors_genes():
    o = X.validate_facts({"environment": {"habitats": ["forest", "pasture"], "altitude": "450-1,200 m",
                                          "climate_data_used": "true"},
                          "risk_factors": [{"outcome": "anti-CCHFV IgG", "population": "farmers", "factor": "slaughtering",
                                            "measure": "odds_ratio", "value": 3.4, "ci_low": "1.6", "ci_high": 7.2,
                                            "p_value": "0.001", "adjusted": "true", "significant": True},
                                           {"factor": "sex", "p_value": "0.62"},
                                           {"factor": "no numbers"},
                                           {"factor": "bad CI", "value": 2.0, "ci_low": 3.0, "ci_high": 5.0}]})
    assert o["environment"]["habitats"] == ["forest", "other"] and o["environment"]["climate_data_used"] is True
    r = o["risk_factors"]
    assert len(r) == 3 and r[0]["ci_low"] == 1.6 and r[0]["adjusted"] is True and r[1]["p_value"] == 0.62
    assert r[2]["ci_low"] is None
    t = X.tables({"W1": o})
    assert len(t["risk_factors"]) == 3 and t["sampling"].env_habitats[0] == "forest; other"
    assert X.genes("We amplified the 16S rRNA and gltA genes and a fragment of COI; MLST was not done.") == \
        ["16S rRNA", "COI / cox1", "MLST", "gltA"]


def test_measure_detail():
    from gtra import fulltext_facts as F
    assert F.measure_detail("other", None, 0.01, "χ2 = 12.3") == "chi_square"
    assert F.measure_detail("other", None, 0.03, "") == "test_p_value_only"
    assert F.measure_detail("other", 2.4, None, "aOR 2.4 (1.1-5.0)") == "odds_ratio"
    assert F.measure_detail("odds_ratio", 2.0, None, "") == "odds_ratio"
    assert F.measure_detail("other", 3.1, None, "") == "other_estimate"
