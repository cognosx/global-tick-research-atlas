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
    res = E.score_pilot(p, layers, only_edited=False)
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


def test_v3_validate_json_and_checked_scoring(tmp_path):
    raw = {"tick_mentions": [{"as_written": "carrapato-do-boi", "en": "cattle tick", "level": "species"}],
           "tick_stage": ["eggs", "bogus"], "tick_material": [{"category": "eggs", "as_written": "ovos", "en": "eggs"}],
           "pathogens": [{"as_written": "Babesia bovis", "en": "Babesia bovis"}],
           "other_organisms": [{"as_written": "Metarhizium anisopliae", "en": "Metarhizium anisopliae", "kind": "biocontrol_fungus"}],
           "study_period": {"start": "2018", "end": None, "as_written": "em 2018"}, "habitat": ["farm livestock premises"],
           "control_outcome": [{"outcome": "efficacy_reported", "tool_or_active": "M. anisopliae", "value_as_written": "80%"}],
           "molecular_targets": ["16S", "cox1"], "lab_techniques": ["qPCR"], "one_health": ["animal"],
           "study_countries": ["BRA"], "evidence": "ovos", "relations": [{"tick": "R. microplus", "evidence": "x"}]}
    o = E.llm_validate_v3(raw)
    assert o["tick_stage"] == ["eggs"] and o["tick_material"] == ["eggs"] and o["study_period"] == ["2018"]
    assert o["habitat"] == ["farm_livestock_premises"] and o["molecular_targets"] == ["16S rRNA", "COI"]
    assert o["lab_techniques"] == ["qpcr"] and o["pathogens"] == ["Babesia bovis"]
    row = pd.Series({"oa_id": "W1", "oa_title": "Fungos e ovos", "abstract": "", "oa_year": 2019, "oa_language": "pt"})
    row = next(pd.DataFrame([row]).itertuples())
    j = E.record_json(row, o, [], [], {"tick_stage": [], "habitat": []}, "test")
    assert j["ticks"]["material"][0]["as_written"] == "ovos" and j["study_period"]["start"] == 2018
    pj = E.public_json(j)
    assert "evidence" not in pj and "evidence" not in pj["relations"][0] and "as_written" not in pj["study_period"]
    f = E.flat_columns(j)
    assert f["ent_tick_material"] == "eggs" and f["ent_countries"] == "BRA" and f["ent_study_start"] == 2018
    d3 = E.dict_extract_v3("Eggs", "collected from 2015 to 2017 on farms; 16S rRNA by real-time PCR", {"hosts": ["cattle"]})
    assert d3["study_period"] == ["2015-2017"] and "16S rRNA" in d3["molecular_targets"] and "qpcr" in d3["lab_techniques"]


def test_clean_llm_name():
    assert E.clean_llm_name("Heamaphysalis sulcata") == "Haemaphysalis sulcata"
    assert E.clean_llm_name("Hya. (Hya.) dromedarii") == "Hya. dromedarii"
    assert E.clean_llm_name("R. (B.) microplus") == "R. microplus"
    assert E.clean_llm_name("ORNITHODOROS-DENMARKI") == "Ornithodoros denmarki"
    assert E.clean_llm_name("TBEV", "pathogens") == "TBEV"
    assert E.clean_llm_name("Boophilusdecoloratus") == "Boophilus decoloratus"
    assert E.clean_llm_name("Rhipicephalusevertsievertsi") == "Rhipicephalus evertsi"


def test_v4_drivers_and_no_mesh():
    assert E.USE_MESH is False and "MeSH" not in E.ENTITY_PROMPT_V4 and "drivers" in E.ENTITY_PROMPT_V4
    o = E.llm_validate_v4({"drivers": [
        {"factor_category": "Temperature", "factor_as_written": "températures", "factor_en": "temperatures",
         "outcome": "tick activity questing", "direction": "increase", "evidence_type": "model projection"},
        {"factor_category": "x", "outcome": "y"}]})
    assert o["drivers"] == ["temperature > tick_activity_questing"]
    assert o["detail"]["drivers"][0]["evidence_type"] == "model_projection"
    row = next(pd.DataFrame([{"oa_id": "W1", "oa_title": "t", "abstract": "", "oa_year": 2011, "kw_author": "",
                              "kw_mesh": "Dogs|France"}]).itertuples())
    assert E._kw_text(row) == ""
    j = E.record_json(row, o, [], [], {}, "x")
    f = E.flat_columns(j)
    assert f["ent_drivers"] == "temperature>tick_activity_questing:increase"
    assert "factor_as_written" not in E.public_json(j)["drivers"][0]
    assert E.dict_extract("Brown dog tick in France", "")["hosts"] == []


def test_normalize_drivers_v5():
    ds = [{"factor_category": "other", "factor_en": "age", "outcome": "host_infestation"},
          {"factor_category": "other", "factor_en": "ecological factors", "outcome": "tick_abundance_density"},
          {"factor_category": "other", "factor_en": "Alfisols and Inceptisols", "outcome": "tick_distribution_spread"},
          {"factor_category": "climate_change_general", "factor_en": "climate change", "outcome": "tick_distribution_spread"},
          {"factor_category": "other", "factor_en": "HlPDI-1 RNAi", "outcome": "tick_survival_development"}]
    out = E.normalize_drivers(ds)
    assert [d["factor_category"] for d in out] == ["host_traits_age_sex_condition", "soil_geology", "climate_general",
                                                    "molecular_mechanism"]
    o = E.llm_validate_v5({"drivers": [{"factor_category": "soil geology", "factor_en": "sandy soils",
                                        "outcome": "tick survival development", "direction": "decrease",
                                        "evidence_type": "measured association"}]})
    assert o["drivers"] == ["soil_geology > tick_survival_development"]


def test_curation_roundtrip(tmp_path):
    from gtra import taxa_lexicon as T
    from tests.test_taxa_lexicon import LEX
    R = T.Resolver(LEX, additions=[])
    assert E.clean_llm_name("Tbev", "pathogens") == "TBEV" and E.clean_llm_name("Cchf virus", "pathogens") == "CCHFV"
    assert E.clean_llm_name("Rh. Microplus") == "Rh. microplus" and E.clean_llm_name("Ixodesticks") == "Ixodes"
    assert E.clean_llm_name("D. ​nuttalli") == "D. nuttalli"
    layers = pd.DataFrame([{"record_no": 1, "oa_id": "W", "facet": "pathogens", "layer": "gold",
                            "items": ["Pasteurella", "Human pathogens", "CCHFV"]}])
    un = E.unresolved_names(layers, R)
    assert list(un["found_as"]) == ["Pasteurella"]
    ncbi = pd.DataFrame([{"query": "Pasteurella", "n_hits": 1, "taxid": "745", "sci_name": "Pasteurella", "rank": "genus",
                          "division": "a-proteobacteria", "common": "", "alternatives": "Pasteurella|a-proteobacteria|genus|745"}])
    q = E.curation_queue(un, ncbi)
    assert bool(q.loc[0, "auto_accept"]) and q.loc[0, "decision"] == "accept"
    E.apply_curation(q, tmp_path / "add.csv")
    R2 = T.Resolver(LEX, additions=[tmp_path / "add.csv"])
    assert [m["name"] for m in R2.resolve("Pasteurella")] == ["Pasteurella"]


def test_llm_name_suggestions_need_confirmation():
    from gtra import taxa_lexicon as T
    from tests.test_taxa_lexicon import LEX
    R = T.Resolver(LEX, additions=[])
    unres = pd.DataFrame([{"facet": "tick_taxa", "found_as": "H. dromaderii", "cleaned": "H. dromaderii"},
                          {"facet": "pathogens", "found_as": "IRS3x", "cleaned": "IRS3x"},
                          {"facet": "tick_taxa", "found_as": "Ixodes fakeus", "cleaned": "Ixodes fakeus"}])
    q = E.curation_queue(unres, pd.DataFrame(columns=["query", "n_hits", "taxid", "sci_name", "rank", "division", "common", "alternatives"]))
    layers = pd.DataFrame([{"record_no": 1, "facet": "tick_taxa", "items": ["H. dromaderii", "Ixodes fakeus"]},
                           {"record_no": 1, "facet": "pathogens", "items": ["IRS3x"]}])
    ctx = E.name_contexts(unres, layers, pd.DataFrame({"record_no": [1], "oa_title": ["Hyalomma on camels"]}))
    ans = {ctx.oa_id[0]: E.names_validate({"kind": "tick", "corrected_name": "Hyalomma dromedarii", "level": "species"}),
           ctx.oa_id[1]: E.names_validate({"kind": "protein_or_gene"}),
           ctx.oa_id[2]: E.names_validate({"kind": "tick", "corrected_name": "Ixodes fakeus", "level": "species"})}
    q2 = E.add_llm_suggestions(q, ctx, ans, R, ncbi_fn=None).set_index("found_as")
    assert q2.loc["H. dromaderii", "edit_name"] == "Hyalomma dromedarii" and q2.loc["H. dromaderii", "verified_by"] == "lexicon"
    assert q2.loc["IRS3x", "decision"] == "move" and q2.loc["IRS3x", "edit_facet"] == "molecule"
    assert q2.loc["Ixodes fakeus", "decision"] == ""          # LLM name not confirmed -> left for you
    assert E.pathogen_group("Francisella-like endosymbiont") == "tick_symbiont"
    assert E.pathogen_group("Staphylococcus", taxid=1) == "other_microbe"
    assert E.pathogen_group("Borreliella burgdorferi") == "tick_borne"


def test_group_names_of_organisms_are_kept():
    from gtra import taxa_lexicon as T
    from tests.test_taxa_lexicon import LEX
    R = T.Resolver(LEX, additions=[])
    unres = pd.DataFrame([{"facet": "other_organisms", "found_as": "Aphids", "cleaned": "Aphids"}])
    q = E.curation_queue(unres, pd.DataFrame(columns=["query", "n_hits", "taxid", "sci_name", "rank", "division", "common", "alternatives"]))
    ctx = E.name_contexts(unres, pd.DataFrame([{"record_no": 1, "facet": "other_organisms", "items": ["Aphids"]}]),
                          pd.DataFrame({"record_no": [1], "oa_title": ["Arthropods on apple trees"]}))
    ans = {ctx.oa_id[0]: E.names_validate({"kind": "group_word", "organism_kind": "other_insect", "en": "aphids"})}
    q2 = E.add_llm_suggestions(q, ctx, ans, R)
    assert q2.loc[0, "decision"] == "edit" and q2.loc[0, "edit_kind"] == "other_insect"
    s = T.summarize(R.resolve("Vosy, vcely, komary, mouchy, blechy, roztoce a klisťata"))
    assert {"bee_wasp_ant", "mosquito", "other_fly", "flea", "mite"} <= set(s["other_kinds"]) and s["tick_level"] == "unspecified"


def test_nothing_dropped_molecules_stages_places():
    from gtra import taxa_lexicon as T
    from tests.test_taxa_lexicon import LEX
    add = pd.DataFrame([{"term": "IRS3", "facet": "molecule", "name": "IRS3", "level": "", "kind": "tick_protein",
                         "taxid": "", "note": ""}])
    R = T.Resolver(LEX, additions=add)
    o = E.llm_validate_v6({"pathogens": [{"as_written": "IRS3", "en": "IRS3"}, {"as_written": "Larvae", "en": "larvae"}],
                           "tick_mentions": [{"as_written": "nymphs", "en": "nymphs", "level": "unspecified"}],
                           "molecules": [{"as_written": "Bm86", "en": "Bm86", "organism": "Rhipicephalus microplus"}]})
    row = next(pd.DataFrame([{"oa_id": "W1", "oa_title": "IRS3 in Ixodes ricinus", "abstract": "", "oa_year": 2019}]).itertuples())
    j = E.record_json(row, o, R.resolve("IRS3 in Ixodes ricinus"), [], {}, "x", R)
    names = {m["name"] for m in j["molecules"]}
    assert {"IRS3", "Bm86"} <= names and not any(p["name"] == "IRS3" for p in j["pathogens"])
    assert {"larvae", "nymphs"} <= set(j["ticks"]["stages"])
    assert "IRS3" in E.flat_columns(j)["ent_molecules"]


def test_non_ticks_never_stay_in_tick_list():
    from gtra import taxa_lexicon as T
    from tests.test_taxa_lexicon import LEX
    lex = pd.concat([LEX, pd.DataFrame([("demodex canis", "Demodex canis", 99, "other_organisms", "scientific name", "species",
                                          "species", "Demodex canis", "Demodex canis", "Demodex", "mite")], columns=LEX.columns)])
    R = T.Resolver(lex, additions=[])
    o = E.llm_validate_v6({"tick_mentions": [{"as_written": "Demodex canis", "en": "Demodex canis", "level": "species"},
                                             {"as_written": "Ixodes ricinus", "en": "Ixodes ricinus", "level": "species"},
                                             {"as_written": "Foo bar", "en": "Foo bar", "level": "species"}]})
    row = next(pd.DataFrame([{"oa_id": "W1", "oa_title": "t", "abstract": "", "oa_year": 2019}]).itertuples())
    j = E.record_json(row, o, [], [], {}, "x", R)
    ticks = {t["name"] for t in j["ticks"]["taxa"]}
    assert "Demodex canis" not in ticks and "Ixodes ricinus" in ticks
    assert any(x["name"] == "Demodex canis" and x["kind"] == "mite" for x in j["other_organisms"])
    assert "Foo bar" not in E.flat_columns(j)["ent_tick_taxa"]


def test_v8_policies():
    from gtra import taxa_lexicon as T
    regs, sc = E.clean_regions([{"en": "worldwide"}, {"en": "sub-Saharan drought"}], "not_applicable")
    assert regs == [] and sc == "global"
    assert E.normalize_drivers([{"factor_en": "climatic conditions", "factor_category": "other"}])[0]["factor_category"] \
        == "climate_general"
    assert E.pathogen_group("Qīnghăi Lake virus 3") == "tick_associated_virus"
    assert E.pathogen_group("Plasmodium falciparum") == "other_microbe"
    a = pd.DataFrame([{"term": "Worms", "facet": "ignore", "name": "", "level": "", "kind": "", "taxid": "", "note": "LLM: group_word"},
                      {"term": "Wolbachia", "facet": "other_organisms", "name": "Wolbachia", "level": "genus", "kind": "bacteria",
                       "taxid": "", "note": ""},
                      {"term": "Colorado tick", "facet": "tick_taxa", "name": "Dermacentor andersoni", "level": "species",
                       "kind": "other_arthropod", "taxid": "", "note": ""}])
    t = T.tidy_additions(a)
    assert "ignore" not in set(t["facet"])
    assert t.set_index("term").loc["Wolbachia", "facet"] == "pathogens"
    assert t.set_index("term").loc["Colorado tick", "kind"] == ""
    for k in ("climatic conditions", "sub-Saharan drought", "vertebrate (", "winter tick"):
        assert k in E.ENTITY_PROMPT_V8


def test_prompt_keys_line_lists_every_field():
    """The closing keys line must ask for every field the validators read (drivers were silently lost in v5-v8)."""
    for name, need in (("ENTITY_PROMPT_V4", ["drivers"]), ("ENTITY_PROMPT_V5", ["drivers"]),
                       ("ENTITY_PROMPT_V9", ["drivers", "molecules", "study_regions", "geographic_scope",
                                             "tick_mentions", "other_organisms", "likely_vector"])):
        p = getattr(E, name)
        keys = p[p.rfind("with keys:"):]
        for k in need:
            assert k in keys, (name, k)


def test_kindless_names_go_to_the_llm_and_are_stored():
    from gtra import taxa_lexicon as T
    from tests.test_taxa_lexicon import LEX
    import tempfile, os
    add = pd.DataFrame([{"term": "Nematoda", "facet": "other_organisms", "name": "Nematoda", "level": "unspecified",
                         "kind": "", "taxid": "6231", "note": "ncbi_online"}])
    d = tempfile.mkdtemp(); f = os.path.join(d, "a.csv"); add.to_csv(f, index=False)
    R = T.Resolver(LEX, additions=[f])
    lay = pd.DataFrame([{"record_no": 1, "oa_id": "W", "facet": "other_organisms", "layer": "llm", "items": ["Nematoda"]}])
    u = E.unresolved_names(lay, R)
    assert list(u["need"]) == ["kind"]
    q = E.curation_queue(u, pd.DataFrame(columns=["query", "n_hits", "taxid", "sci_name", "rank", "division", "common",
                                                  "alternatives"]))
    ctx = u.assign(context_title="Parasites of a seabird", oa_id="N1")
    llm = {"N1": {"kind": "group_word", "corrected_name": "", "level": "unspecified", "tick_borne": "",
                  "organism_kind": "helminth", "en": "Nematoda", "reason": "endoparasites"}}
    q = E.add_llm_suggestions(q, ctx, llm, R, None)
    assert q.loc[0, "decision"] == "edit" and q.loc[0, "edit_kind"] == "helminth"
    out = E.apply_curation(q, os.path.join(d, "local.csv"))
    assert out.set_index("term").loc["Nematoda", "kind"] == "helminth"


def test_driver_link_types():
    dd = E.normalize_drivers([
        {"factor_category": "control_interventions_programs", "factor_en": "afoxolaner", "outcome": "control_failure_success"},
        {"factor_category": "molecular_mechanism", "factor_en": "HlVg-2 knockdown", "outcome": "other"},
        {"factor_category": "temperature", "factor_en": "temperature", "outcome": "tick_activity_questing"}])
    assert [d["link_type"] for d in dd] == ["intervention", "mechanism", "driver"]


def test_v10_study_design():
    p = E.ENTITY_PROMPT_V10
    keys = p[p.rfind("with keys:"):]
    for k in ("study_design", "study_designs", "drivers", "molecules"):
        assert k in keys
    assert "field_survey" in p and "clinical_case" not in p
    o = {"tick_mentions": [{"as_written": "Ixodes ricinus", "en": "Ixodes ricinus", "level": "species"}],
         "study_design": "clinical_case", "study_designs": ["field_survey", "bogus"]}
    r = E.llm_validate_v10(o)
    assert r["study_design"] == ["clinical"] and r["study_designs"] == ["clinical", "field_survey"]


def test_v11_study_design():
    p = E.ENTITY_PROMPT_V11
    assert "social_science" in p and "unclear" in p and "judge the design from the title" in p
    assert "study_design, study_designs" in p[p.rfind("with keys:"):]
    base = {"tick_mentions": [{"as_written": "Ixodes ricinus", "en": "Ixodes ricinus", "level": "species"}]}
    r = E.llm_validate_v11(dict(base, study_design="Social_Science", study_designs=[]))
    assert r["study_design"] == ["social_science"] and r["study_designs"] == ["social_science"]
    r = E.llm_validate_v11(dict(base, study_design="nonsense"))
    assert r["study_design"] == ["unclear"]


def test_host_written_words():
    # group words from the LLM's hosts_written become groups; breeds keep their name with the species group
    j = {"hosts": {"groups": ["cattle"], "taxa": [
            {"name": "febrile patients", "taxid": None, "level": "", "host_group": "", "role": "studied"},
            {"name": "Holstein cows", "taxid": None, "level": "", "host_group": "", "role": "studied", "note": ""},
            {"name": "Apodemus flavicollis", "taxid": 54292, "level": "species", "host_group": "rodents",
             "role": "studied"}]}}
    import re
    keep, grp = [], set(j["hosts"]["groups"])
    for t in j["hosts"]["taxa"]:
        if t.get("taxid") or re.fullmatch(r"[A-Z][a-z]+( [a-z-]+){0,2}( sp+\.)?", t["name"]):
            keep.append(t)
        elif re.search(E.HOSTS["humans"], t["name"], re.I):
            grp.add("humans")
    assert [t["name"] for t in keep] == ["Holstein cows", "Apodemus flavicollis"] and "humans" in grp


def test_names_validate_host_group():
    o = E.names_validate({"kind": "host", "corrected_name": "Bos indicus", "level": "species", "host_group": "Cattle",
                          "reason": "breed"})
    assert o["host_group"] == "cattle"
    assert E.names_validate({"kind": "host", "host_group": "unicorns"})["host_group"] == ""
    assert "host_group" in E.NAMES_PROMPT and E.NAMES_VERSION == "gtra-names-v4"
