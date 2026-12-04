from gtra import dataset as D


def rec():
    org = lambda name, taxid, role="studied", **k: {"name": name, "taxid": taxid, "level": "species", "kind": "",
                                                     "host_group": "", "as_written": [name.split()[0][0] + ". x"],
                                                     "methods": [], "sources": ["llm"], "note": "", "role": role, **k}
    return {
        "oa_id": "W1", "schema": "gtra-entities-2", "extractor": "v11", "lexicon": "L", "language": "ru",
        "inputs": {"title": True, "abstract": True, "author_keywords": False},
        "ticks": {"level": "species", "taxa": [org("Ixodes ricinus", 34613), org("Ornithodoros moubata", 6938)],
                  "groups_mentioned": [], "stages": ["nymphs", "not_stated"],
                  "material": [{"category": "whole_tick", "as_written": "клещи", "en": "ticks"}],
                  "likely_vector": [{"name": "Ixodes spp.", "genus": "Ixodes", "reason": "Lyme"}]},
        "pathogens": [org("Borrelia afzelii", 29518, group="tick_borne"), org("Tick-borne encephalitis virus", 11084,
                                                                              group="tick_borne")],
        "other_organisms": [org("Varroa destructor", 109461, kind="mite")],
        "hosts": {"groups": ["cattle"], "taxa": [org("Homo sapiens", 9606, role="mentioned", host_group="humans")]},
        "diseases": [{"as_written": "Болезнь Лайма", "en": "Lyme disease"}],
        "geography": {"countries": ["RUS"], "places": [{"as_written": "Москва", "en": "Moscow"}], "regions": [],
                      "un_subregions": ["Eastern Europe"], "continents": ["Europe"], "scope": "local"},
        "study_periods": [{"start": 2019, "end": 2021, "as_written": "2019–2021"}],
        "habitat": ["forest"], "control": {"tools": ["pyrethroid"], "actives": [{"as_written": "цифлутрин", "en": "cyfluthrin"}],
                                           "outcomes": [{"outcome": "efficacy_reported", "tool_or_active": "цифлутрин",
                                                         "value_as_written": "98,5 % гибели клещей"}]},
        "molecular": {"targets": ["16S rRNA"], "techniques": ["qpcr"]}, "methods": ["field_collection"],
        "study_design": "field_survey", "study_designs": ["field_survey"], "one_health": ["animal", "human"],
        "drivers": [{"factor_category": "temperature", "factor_as_written": "температура", "factor_en": "temperature",
                     "outcome": "tick_activity_questing", "direction": "increase", "evidence_type": "measured_association",
                     "link_type": "driver"},
                    {"factor_category": "control_interventions_programs", "factor_en": "cyfluthrin",
                     "outcome": "control_failure_success", "direction": "increase", "evidence_type": "experiment",
                     "link_type": "intervention"}],
        "molecules": [], "relations": [{"tick": "иксодовых клещей", "pathogen": "Borrelia afzelii", "host": "коровы",
                                        "country": "Россия", "evidence": "verbatim"}],
        "evidence": "verbatim sentence",
    }


def test_to_v3_blocks_and_papers_row():
    v = D.to_v3(rec())
    assert v["schema"] == D.SCHEMA_V3 and all(b in v for b in D.BLOCKS)
    types = {(o["type"], o["role"]) for o in v["organisms"]["taxa"]}
    assert ("tick", "guessed") in types and ("host", "mentioned") in types
    r = D.paper_row(v)
    assert r["tick_hard"] and r["tick_soft"] and r["tick_n_species"] == 2
    assert r["tick_stages"] == "nymphs" and r["tick_likely_vector"] == "Ixodes spp."
    assert r["path_has_virus"] and r["path_has_bacteria"] and r["path_has_tickborne"]
    assert r["host_livestock"] and not r["host_humans"]          # the human host is only mentioned
    assert r["drv_categories"] == "temperature" and r["drv_climate"] and r["drv_n"] == 1
    assert "cyfluthrin" in r["drv_intervention_links"]
    assert r["oth_has_other_vectors"] and r["geo_europe"] and r["time_span_years"] == 3


def test_public_has_no_verbatim_text():
    import json
    v = D.to_v3(rec())
    k = json.dumps(D.public_v3(v), ensure_ascii=False)
    for bad in ("as_written", "Болезнь", "Москва", "цифлутрин", "verbatim", "гибели", "температура"):
        assert bad not in k, bad
    out = D.public_v3(v)["control"]["outcomes"][0]
    assert out["value_pct"] == 98.5 and out["tool_or_active"] == "cyfluthrin"


def test_long_tables_and_relations():
    v = D.to_v3(rec())
    B = D.build_long([v])
    assert set(B["paper_organisms"]["org_type"]) == {"tick", "pathogen", "host", "other"}
    assert "org_as_written" not in B["paper_organisms"]
    rel = B["paper_relations"].iloc[0]
    assert rel["rel_tick"] == "Ixodida (unspecified)" and rel["rel_country"] == "RUS"
    assert B["paper_control"].query("ctrl_kind == 'outcome'")["ctrl_name"].iloc[0] == "cyfluthrin"
    assert set(B["paper_drivers"]["drv_link_type"]) == {"driver", "intervention"}
    voc = D.build_vocabulary()
    assert {"study_design", "drv_link_type", "org_role"} <= set(voc["field"])


def test_names_from_records():
    import pandas as pd
    from gtra import entities as E
    r = rec()
    r["ticks"]["taxa"].append({"name": "O. nereensis", "taxid": None, "level": "species", "as_written": ["O. nereensis"],
                               "note": "not in lexicon (kept as written by the LLM)", "role": "studied"})
    r["other_organisms"].append({"name": "Nematoda", "taxid": 6231, "level": "unspecified", "kind": "",
                                 "as_written": ["nematodes"], "note": "", "role": "studied"})
    r["hosts"]["taxa"].append({"name": "Nelore", "taxid": None, "level": "", "host_group": "", "role": "studied"})
    u, lay = E.names_from_records([r], pd.DataFrame({"oa_id": ["W1"], "record_no": [1], "oa_title": ["t"]}))
    assert dict(zip(u["found_as"], u["need"])) == {"O. nereensis": "name", "Nematoda": "kind", "Nelore": "host_group"}
    assert set(lay["facet"]) == {"tick_taxa", "other_organisms", "hosts"}


def test_write_records_smoke(tmp_path):
    import pandas as pd
    from gtra import entities as E
    from gtra import taxa_lexicon as T
    from tests.test_taxa_lexicon import LEX
    recs = pd.DataFrame({"oa_id": ["W1"], "oa_title": ["Ixodes ricinus in Spain"], "abstract": ["Ticks."],
                         "oa_year": [2020], "kw_author": [""], "kw_mesh": [""]})
    llm = {"W1": E.llm_validate_v11({"tick_mentions": [{"as_written": "Ixodes ricinus", "en": "Ixodes ricinus",
                                                        "level": "species"}], "study_design": "field_survey"})}
    n = E.write_records(recs, llm, T.Resolver(LEX), tmp_path / "r.jsonl", E.ENTITY_VERSION_V11)
    assert n == 1 and (tmp_path / "r.jsonl").read_text().count("\n") == 1


def test_host_detail_and_group_rows():
    r = rec()
    r["hosts"] = {"groups": ["cattle", "humans"], "as_written": [{"as_written": "Nelore", "en": "Nelore cattle"},
                                                                  {"as_written": "pacientes", "en": "patients"}],
                  "taxa": [{"name": "Bos indicus", "taxid": 9915, "level": "species", "host_group": "cattle",
                            "as_written": ["Nelore"], "methods": [], "sources": ["llm"], "note": "", "role": "studied"}]}
    v = D.to_v3(r)
    hosts = [o for o in v["organisms"]["taxa"] if o["type"] == "host"]
    grp = [o for o in hosts if o["level"] == "group"]
    assert [o["name"] for o in grp] == ["humans"] and grp[0]["label_en"] == "patients"
    det = D.paper_row(v)["host_detail"]
    assert det == "cattle: Bos indicus (Nelore cattle) | humans: group word only"
    B = D.build_long([v])
    assert {"org_basis", "org_label_en"} <= set(B["paper_organisms"].columns)


def test_short_label_cleaning():
    from gtra import dataset as D
    assert D._short("moose (Alces alces)", "wild_mammals") == "moose"
    assert D._short("indigenous cattle", "birds") == ""
    assert D._short("chickens", "birds") == "chickens"
    assert D._short("guinea pigs", "rodents") == "guinea pigs"
    assert D._short("prairie dogs", "rodents") == "prairie dogs"
