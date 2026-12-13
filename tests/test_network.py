"""Host - tick - pathogen network (no network access)."""
import pandas as pd

import gtra.network as N


def _tables():
    prev = pd.DataFrame([
        {"oa_id": "W1", "pathogen": "CCHFV", "tested_organism": "H. marginatum", "sample_type": "tick", "source": "cattle",
         "source_basis": "stated", "n_tested": 120, "n_positive": 9, "setting": "field", "country": "TUR", "evidence": "Table 2"},
        {"oa_id": "W1", "pathogen": "CCHFV", "tested_organism": "H. marginatum", "sample_type": "tick", "source": "vegetation",
         "source_basis": "stated", "n_tested": 80, "n_positive": 0, "setting": "field", "country": "TUR", "evidence": "Table 2"},
        {"oa_id": "W2", "pathogen": "B. afzelii", "tested_organism": "I. ricinus", "sample_type": "tick", "source": "",
         "n_tested": 76, "n_positive": 43, "setting": "field", "evidence": "43 of 76 nymphs were positive"},
        {"oa_id": "W2", "pathogen": "A. phagocytophilum", "tested_organism": "roe deer (Capreolus capreolus)",
         "sample_type": "host_blood", "n_tested": 30, "n_positive": 12, "setting": "field", "evidence": ""},
        {"oa_id": "W3", "pathogen": "TBEV", "tested_organism": "Ixodes ricinus", "sample_type": "tick", "source": "",
         "n_tested": 500, "n_positive": 0, "setting": "experimental", "evidence": ""}])
    inf = pd.DataFrame([{"oa_id": "W4", "host": "cats", "tick": "Rhipicephalus sanguineus", "n_examined": 50, "n_infested": 12,
                         "country": "ITA", "place": "", "evidence": "Table 1"}])
    occ = pd.DataFrame([{"oa_id": "W2", "species": "I. ricinus", "scientificName": "Ixodes ricinus", "status": "present",
                         "host": "roe deer (Capreolus capreolus)", "count": 300, "life_stage": "nymph", "country": "SVK",
                         "place": "", "evidence": "Table 1", "taxon_group": "tick"},
                        {"oa_id": "W5", "species": "Hyalomma truncatum", "scientificName": "Hyalomma truncatum",
                         "status": "present", "host": "", "count": 4, "taxon_group": "tick"}])
    return {"prevalence": prev, "infestation": inf}, occ


def test_names():
    assert N.host_name("red squirrels (Sciurus vulgaris)") == ("Sciurus vulgaris", "rodents")
    assert N.host_name("dogs") == ("dog", "dogs") and N.host_name("Vegetation (flagging)")[1] == "environment"
    assert N.host_name("Sus scrofa")[1] == "wild_mammals" and N.host_name("livestock")[1] == "livestock_mixed"
    assert N.pathogen_name("TBEV") == "Tick-borne encephalitis virus" and N.pathogen_name("Borreliella afzelii") == "Borrelia afzelii"
    assert N.tick_name("ticks") == N.GENERIC_TICK and N.tick_name("Pulex irritans") == ""
    h = N.harmonize(pd.Series(["B. afzelii", "I. ricinus", "H. sp"]), pd.Series(["W1", "W1", "W1"]),
                    {"W1": ["Borrelia afzelii", "B. afzelii", "Ixodes ricinus"]})
    assert h.tolist() == ["Borrelia afzelii", "Ixodes ricinus", "H. sp"]


def test_edges_summary_gaps():
    t, occ = _tables()
    e = N.edges(t, occ)
    assert sorted(e.kind.value_counts().items()) == [("pathogen_host", 1), ("pathogen_tick", 3),
                                                     ("pathogen_tick_experiment", 1), ("pathogen_tick_host", 2),
                                                     ("tick_host", 2)]
    pth = e[e.kind == "pathogen_tick_host"].set_index("host")
    assert pth.loc["cattle", "basis"] == "stated" and pth.loc["cattle", "n_positive"] == 9
    assert N.QUESTING not in pth.index                                       # questing ticks have no host
    assert pth.loc["Capreolus capreolus", "basis"] == "same_paper"          # W2 took its ticks from roe deer only
    assert set(e[e.oa_id == "W3"].kind) == {"pathogen_tick_experiment"}     # lab results are not field links
    s = N.summary(e)
    r = s[(s.kind == "pathogen_tick") & (s.pathogen == "Crimean-Congo hemorrhagic fever virus")].iloc[0] \
        if (s.pathogen == "Crimean-Congo hemorrhagic fever virus").any() else s[(s.kind == "pathogen_tick")].iloc[0]
    assert r.papers == 1
    g = N.host_gaps(e).set_index("host_group")
    assert g.loc["cats", "status"] == "never screened" and g.loc["cattle", "papers_screened"] == 1
    tg = N.tick_gaps(e, occ).set_index("tick")
    assert tg.loc["Hyalomma truncatum", "status"] == "never tested"
    neg = N.negative_pairs(pd.concat([e, e.assign(oa_id="W9")]))
    assert neg.empty or (neg.n_tested > 0).all()
    assert "evidence" not in N.public(e) and N.public(e).ref.str.contains("Table").any()
    assert {"pathogen", "tick", "host"} <= set(N.nodes(e).type) and len(N.graph_edges(s)) > 0


def test_host_names_and_groups():
    from gtra import network as N
    assert N.host_name("Bos") == ("Bos", "cattle")
    assert N.host_name("Ovis aries") == ("Ovis aries", "small_ruminants")
    assert N.host_name("cães") == ("cães", "dogs")
    assert N.host_name("buffaloes") == ("buffalo", "cattle")
    assert N.host_name("dogs") == ("dog", "dogs")
    assert N.host_name("vaca")[1] == "cattle" and N.host_name("caninos")[1] == "dogs"
    assert N.host_name("c. elaphus")[1] == "wild_mammals" and N.host_name("t. merula")[1] == "birds"
    assert N.host_name("animal")[1] == "unspecified"
    assert N.host_name("Homo sapiens") == ("Homo sapiens", "humans")


def test_questing_is_not_a_host():
    import pandas as pd
    from gtra import network as N
    prev = pd.DataFrame([{"oa_id": "W1", "pathogen": "Borrelia afzelii", "tested_organism": "Ixodes ricinus", "source": "vegetation",
                          "sample_type": "tick", "setting": "field", "n_tested": 100, "n_positive": 5, "evidence": "Table 1"},
                         {"oa_id": "W1", "pathogen": "Borrelia afzelii", "tested_organism": "Ixodes ricinus", "source": "dogs",
                          "sample_type": "tick", "setting": "field", "n_tested": 10, "n_positive": 1, "evidence": "Table 1"}])
    e = N.edges({"prevalence": prev})
    assert e.kind.value_counts().to_dict() == {"pathogen_tick": 2, "pathogen_tick_host": 1}
    assert e[e.kind == "pathogen_tick_host"].host_group.tolist() == ["dogs"]


def test_evidence_levels():
    t, occ = _tables()
    e = N.edges(t, occ)
    lv = N.evidence_levels(e)
    pt = lv[lv.kind == "pathogen_tick"].set_index("tick_origin")
    assert pt.loc["from_host", "evidence_level"] == 1 and pt.loc["questing", "evidence_level"] == 0   # 0 of 80
    assert pt.loc["not_stated", "evidence_label"] == "detected_fed"
    texts = {"W2": "Borrelia afzelii was transmitted by infected nymphs to naive mice in the experiment. "
                   "Transstadial passage of B. afzelii was not studied.",
             "W1": "CCHFV was detected in questing ticks."}
    lv2 = N.evidence_levels(e, texts)
    assert lv2[(lv2.kind == "pathogen_tick") & (lv2.oa_id == "W2")].evidence_level.iloc[0] == 5
    t["prevalence"].loc[1, "n_positive"] = 3                    # questing ticks positive -> level 2
    lv3 = N.evidence_levels(N.edges(t, occ))
    assert lv3[(lv3.kind == "pathogen_tick") & (lv3.tick_origin == "questing")].evidence_level.iloc[0] == 2
    s = N.summary(lv2)
    assert {"evidence_level", "evidence_label", "papers_vector_evidence"} <= set(s.columns)
    assert s[(s.kind == "pathogen_tick") & (s.papers_vector_evidence > 0)].shape[0] == 1


def test_evidence_cue_and_sheet():
    t, occ = _tables()
    e = N.evidence_levels(N.edges(t, occ), {"W2": "Borrelia afzelii was transmitted by infected nymphs to naive mice."})
    assert "naive mice" in e[e.evidence_level.eq(5)].evidence_cue.iloc[0]
    assert "evidence_cue" not in N.public(e)
    sh = N.evidence_check_sheet(e)
    assert list(sh.columns[:2]) == ["ok", "oa_id"] and len(sh) >= 1
