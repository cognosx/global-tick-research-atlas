"""The regression set and its scorer (no network)."""
import gtra.fulltext_extract as F
import gtra.fulltext_facts as X
import gtra.regression as RG


def test_cases_are_well_formed():
    cs = RG.load_cases()
    assert len(RG.load_cases("entities")) >= 20 and len(RG.load_cases("facts")) >= 10
    assert len({c["id"] for c in cs}) == len(cs)
    for c in cs:
        assert (c.get("text") or c.get("record")) and c["checks"] and c["why"]
        for ch in c["checks"]:
            if c["kind"] == "entities":
                assert ch["field"] in F.FIELDS and (ch.get("include") or ch.get("exclude"))
            else:
                assert "path" in ch or ch.get("in") in ("prevalence", "infestation", "lab_work", "strains", "control",
                                                        "occurrences", "claims", "funders", "items", "coinfections", "cases", "risk_factors")
    r = RG.records(cs)
    assert r.oa_id.is_unique and r.oa_id.str.startswith("REG-").all()


def test_name_matching():
    assert RG.same("Rickettsia raoultii", "R. raoultii") and RG.same("R. raoultii", "Rickettsia raoultii")
    assert not RG.same("Rickettsia raoultii", "Rickettsia africae") and not RG.same("Babesia canis", "Ehrlichia canis")
    assert RG.same("Ehrlichia", "Ehrlichia sp.") and not RG.same("Ehrlichia chaffeensis", "Ehrlichia")
    assert RG.same("Borrelia burgdorferi", "Borrelia burgdorferi s.l.")
    assert RG._match("CCHFV", ["Crimean-Congo hemorrhagic fever virus"])


def _ent(case, raw):
    c = [c for c in RG.load_cases("entities") if c["id"] == case]
    return c, {RG._oa_id(c[0]): F.validate_ft({"study_design": "field_survey", **raw})}


def test_score_entities_catches_v5_regression_and_lab_tools():
    c, good = _ent("E01", {"pathogens": [{"as_written": "R. raoultii", "role": "detected", "quote": "identical to R. raoultii"}],
                           "tick_mentions": [{"as_written": "Dermacentor marginatus", "level": "species", "role": "detected"}]})
    assert RG.score_entities(c, good).passed.all()
    c, bad = _ent("E01", {"pathogens": [{"as_written": "R. raoultii", "role": "reference"}],   # v5-like: dropped
                          "tick_mentions": [{"as_written": "Dermacentor marginatus", "level": "species"}]})
    s = RG.score_entities(c, bad)
    assert s.passed.tolist() == [False, True]
    c, ok = _ent("E06", {"pathogens": [{"as_written": "B. gibsoni", "role": "detected"},
                                       {"as_written": "Babesia canis", "role": "lab_tool"},
                                       {"as_written": "Babesia vogeli", "role": "lab_tool"},
                                       {"as_written": "Hepatozoon canis", "role": "lab_tool"}]})
    assert RG.score_entities(c, ok).passed.all()
    c, leak = _ent("E06", {"pathogens": ["Babesia gibsoni", "Babesia canis"]})               # v4-like: panel kept
    s = RG.score_entities(c, leak)
    assert s.passed.sum() == 3 and s.loc[~s.passed, "check"].item() == "pathogens excludes Babesia canis"
    assert not RG.score_entities(c, {}).passed.any()                                         # no answer = fail


def test_score_facts():
    cs = {c["id"]: c for c in RG.load_cases("facts")}
    good = {RG._oa_id(cs["F03"]): X.validate_facts({"prevalence": [
        {"pathogen": "Borrelia burgdorferi s.l.", "n_tested": 512, "n_positive": 67, "level": "total"},
        {"pathogen": "B. afzelii", "n_tested": 512, "n_positive": 41, "of_positive": 67}]}),
        RG._oa_id(cs["F01"]): X.validate_facts({"sampling": {"n_ticks_collected": 1054, "n_ticks_tested": 167}}),
        RG._oa_id(cs["F09"]): X.validate_facts({"sampling": {"identification": "morphology",
                                                             "identification_key": "Walker et al. 2003"}})}
    s = RG.score_facts([cs["F03"], cs["F01"], cs["F09"]], good)
    assert s.passed.all(), s[~s.passed]
    bad = {RG._oa_id(cs["F03"]): X.validate_facts({"prevalence": [{"pathogen": "B. afzelii", "n_tested": 67, "n_positive": 41}]})}
    s = RG.score_facts([cs["F03"]], bad)
    assert s.passed.tolist() == [False, False, False]
    nosum = {RG._oa_id(cs["F02"]): X.validate_facts({"sampling": {"n_ticks_collected": 435,
                                                                  "counts_as_written": ["153 ticks at site A"]}})}
    assert RG.score_facts([cs["F02"]], nosum).passed.tolist() == [False, True]


def test_role_review_sheet(tmp_path):
    import pandas as pd
    v = F.validate_ft({"study_design": "field_survey", "pathogens": [
        {"as_written": "R. africae", "role": "detected", "quote": "R. africae in 15"},
        {"as_written": "E. coli DH5a", "role": "lab_tool", "quote": "cloned in E. coli DH5a"},
        {"as_written": "Coxiella", "role": "unclear", "quote": "Coxiella"}]})
    q = F.quote_check(F.roles_table({"W1": v}), {"W1": "cloned in E. coli DH5a; R. africae in 15"})
    S = pd.DataFrame({"oa_id": ["W1"], "oa_title": ["T"]})
    p = tmp_path / "r.xlsx"
    df = F.role_review_sheet(q, S, p)
    assert df["item"].tolist() == ["E. coli DH5a", "Coxiella"]
    x = pd.read_excel(p, sheet_name="review", dtype=str).fillna(""); x.loc[0, "correct"] = "yes"
    with pd.ExcelWriter(p) as xw:
        x.to_excel(xw, sheet_name="review", index=False)
    assert F.role_review_sheet(q, S, p).loc[0, "correct"] == "yes"


def test_reapply_roles_uses_the_sentence():
    c = [c for c in RG.load_cases("entities") if c["id"] == "E06"][0]
    q = "Babesia canis, Babesia vogeli and Hepatozoon canis; none was amplified."
    raw = {"study_design": "method_development", "pathogens": [
        {"as_written": n, "role": "tested_negative", "quote": q} for n in ("Babesia canis", "Babesia vogeli", "Hepatozoon canis")]
        + [{"as_written": "B. gibsoni", "role": "detected", "quote": "The assay detected B. gibsoni in 22 of 180 dog blood samples."}]}
    w = RG._oa_id(c)
    v = {w: F.validate_ft(raw)}                       # the v8 answer as cached: panel kept
    assert not RG.score_entities([c], v).passed.all()
    v2 = F.reapply_roles(v, {w: c["title"] + "\n" + c["text"]})
    assert RG.score_entities([c], v2).passed.all()
    assert v2[w]["pathogens"] == ["B. gibsoni"]
    assert [r["role"] for r in v2[w]["detail"]["organism_roles"]][:3] == ["lab_tool"] * 3
    # a real negative result stays
    t = "We tested 240 ticks. None of the 240 ticks was positive for CCHFV."
    n = {"W": F.validate_ft({"pathogens": [{"as_written": "CCHFV", "role": "tested_negative",
                                            "quote": "None of the 240 ticks was positive for CCHFV."}]})}
    assert F.reapply_roles(n, {"W": t})["W"]["pathogens"] == ["CCHFV"]


def test_sex_split_and_idempotent_facts_validation():
    import json
    a = X.validate_facts({"prevalence": [{"pathogen": "A. ovis", "n_tested": 60, "n_positive": 10, "life_stage": "female",
                                          "split_by": "life_stage"},
                                         {"pathogen": "A. ovis", "n_tested": 50, "n_positive": 3, "life_stage": "nymph",
                                          "split_by": "life_stage"}]})
    assert [r["split_by"] for r in a["prevalence"]] == ["sex", "life_stage"]
    assert X.validate_facts(json.loads(json.dumps(a))) == a
    c = [c for c in RG.load_cases("facts") if c["id"] == "F11"]
    assert RG.score_facts(c, {RG._oa_id(c[0]): a}).passed.all()


def test_cache_reads_only_its_version(tmp_path):
    import json
    import gtra.llm_label as LL
    loc = tmp_path / "local.jsonl"
    loc.write_text("\n".join(json.dumps({"key": f"W1|p|{v}", "oa_id": "W1", "provider": "p", "obj": {"v": v}})
                             for v in ("facts-v4", "ent-v8")) + "\n")
    c = LL._Cache(tmp_path / "drive", "ent-v8", str(loc))
    assert list(c.data) == ["W1|p|ent-v8"]


def test_classic_lab_organisms_become_lab_tools_unless_in_title():
    raw = {"study_design": "experimental", "pathogens": [
        {"as_written": "Escherichia coli", "role": "studied", "quote": "Gram-negative Escherichia coli (1106)"},
        {"as_written": "Micrococcus luteus", "role": "studied", "quote": "Micrococcus luteus (CIP A270)"},
        {"as_written": "Babesia microti", "role": "studied", "quote": "mice infected with B. microti"}]}
    v = {"W": F.validate_ft(raw)}
    out = F.reapply_roles(v, {"W": "Activation of the tick Toll pathway to control infection\nbody"})["W"]
    assert out["pathogens"] == ["Babesia microti"]
    keep = F.reapply_roles(v, {"W": "Escherichia coli O157 in Ixodes ticks\nbody"})["W"]
    assert "Escherichia coli" in keep["pathogens"] and "Micrococcus luteus" not in keep["pathogens"]


def test_union_roles_release_public_tables():
    import pandas as pd
    ent = {"W1": F.validate_ft({"study_design": "field_survey", "pathogens": [{"as_written": "R. africae", "role": "detected",
                                                                              "quote": "R. africae in 15"}]})}
    cc = pd.DataFrame({"oa_id": ["W1", "W1"], "pathogen_in_prevalence": ["Bartonella henselae", "Pathogens"], "records": [1, 1]})
    u, added = F.union_pathogens(ent, cc)
    assert u["W1"]["pathogens"] == ["R. africae", "Bartonella henselae"] and added.pathogen_in_prevalence.tolist() == ["Bartonella henselae"]
    assert ent["W1"]["pathogens"] == ["R. africae"]                       # input unchanged
    pub = F.roles_release(u)
    assert "quote" not in pub and pub.relabelled.notna().sum() == 1
    t = {"prevalence": pd.DataFrame({"oa_id": ["W1", "W1"], "evidence": ["Table 3", "Twenty-six of 55 ticks were positive"]})}
    assert X.public_tables(t)["prevalence"].evidence.tolist() == ["Table 3", ""]


def test_occurrence_validate_score_dwc_checks():
    import pandas as pd
    import gtra.fulltext_occurrence as O
    cs = {c["id"]: c for c in RG.load_cases("occurrence")}
    assert len(cs) >= 10
    raw = {"occurrences": [
        {"species": "I. ricinus", "status": "present", "life_stage": "mixed", "count": 120, "place": "site A",
         "lat": 46.05, "lon": 14.5, "date_from": "2021-06", "date_to": "2021-06", "date_precision": "month"},
        {"species": "I. ricinus", "count": 85, "place": "site B", "lat": 45.8, "lon": 15.1667, "date_from": "2021-06"},
        {"species": "D. reticulatus", "count": 14, "place": "site B", "date_from": "2021-06"},
        {"species": "D. reticulatus", "status": "absent", "place": "site A", "date_from": "2021-06"},
        {"species": "X", "lat": 95, "lon": 10, "date_from": "June 2021"}]}
    v = O.validate_occ(raw)
    assert v["occurrences"][3]["count"] == 0 and v["occurrences"][4]["lat"] is None and v["occurrences"][4]["date_from"] == ""
    assert RG.score_facts([cs["O01"]], {RG._oa_id(cs["O01"]): v}).passed.all()
    bad = O.validate_occ({"occurrences": [{"species": "I. ricinus", "count": 205, "place": "all sites"}]})
    assert not RG.score_facts([cs["O01"]], {RG._oa_id(cs["O01"]): bad}).passed.any()
    S = pd.DataFrame({"oa_id": ["W1"], "oa_doi": ["10.1/x"], "parser": ["jats"], "oa_title": ["T"]})
    d = O.table({"W1": v}, S)
    text = cs["O01"]["text"]
    c = O.checks(d.assign(country=["SVN"] * len(d)), {"W1": text}, {"W1": 2022})
    assert c.species_in_text.tolist() == [True] * 4 + [False]
    c = c.iloc[:4]
    assert c.species_in_text.all() and c.count_in_text.all() and c.coords_in_rules.dropna().all()
    assert c.year_ok.dropna().all() and c.coords_sign_ok.dropna().all()
    dwc = O.to_dwc(d, S)
    assert dwc.basisOfRecord.eq("MaterialCitation").all() and dwc.references.iloc[0] == "https://doi.org/10.1/x"
    assert dwc.loc[3, "occurrenceStatus"] == "absent" and dwc.eventDate.iloc[0] == "2021-06"
    assert "gtra_evidence" not in dwc and "gtra_evidence" in O.to_dwc(d, S, public=False)
    s = O.summary(c)
    assert s.loc["records (ticks)", "value"] == 4 and s.loc["absences", "value"] == 1 and s.loc["with coordinates", "value"] == 0.667


def test_occurrence_taxon_groups_duplicates_and_bad_coords():
    import pandas as pd
    import gtra.fulltext_occurrence as O
    g = O.taxon_group
    assert [g(x) for x in ("I. ricinus", "Hy. dromeddari", "R (B). microplus", "Ambylomma americanum", "Riphicephalus sanguineus",
                           "Rhipicentor nuttalli/bicornis", "Anocentor nitens", "Antricola sp.")] == ["tick"] * 8
    assert [g(x) for x in ("Pulex irritans", "Ctenocephalides felis felis", "Chaetopsylla rothschildi")] == ["non_tick"] * 3
    assert [g(x) for x in ("tick", "Ticks", "Unknown larvae", "blacklegged")] == ["unidentified"] * 4
    v = O.validate_occ({"occurrences": [{"species": "A. cajennense", "count": 9, "place": "Dzidzantun", "country": "MEX",
                                         "lat": -23.633, "lon": -46.183}] * 2 + [{"species": "Pulex irritans", "count": 7}]})
    d = O.table({"W1": v})
    assert len(d) == 3                                            # the two identical dogs are two records
    c = O.checks(d, {"W1": "Dzidzantun (46°11W, 23°38′S) 9 9 7 A. cajennense Pulex irritans"})
    assert c.coords_sign_ok.tolist()[:2] == [False, False]
    dwc = O.to_dwc(c)
    assert len(dwc) == 2 and dwc.decimalLatitude.isna().all() and dwc.georeferenceRemarks.str.len().gt(0).all()
    assert O.summary(c).loc["set aside: not ticks", "value"] == 1


def test_occurrence_full_names():
    import gtra.fulltext_occurrence as O
    t = "Hyalomma dromedarii and Hy. trunctaum; Haemaphysalis punctata, Ixodes ricinus; Rhipicephalus (Boophilus) microplus"
    assert O.full_name("Hy. dromeddari", t) == "Hyalomma dromeddari"
    assert O.full_name("Hae. punctata", t) == "Haemaphysalis punctata"
    assert O.full_name("I. ricinus", t) == "Ixodes ricinus"
    assert O.full_name("R (B). microplus", t) == "Rhipicephalus microplus"
    assert O.full_name("Ambylomma americanum") == "Amblyomma americanum"
    assert O.full_name("H. marginatum", "Hyalomma marginatum and Haemaphysalis concinna") == "Hyalomma marginatum"
    assert O.full_name("H. marginatum", "no genus written") == "H. marginatum"     # ambiguous: left as written
    assert O.full_name("Pulex irritans") == "Pulex irritans"
    assert O.full_name("R. (B.) decoloratus", t) == "Rhipicephalus decoloratus"
    assert O.full_name("Rhipicephalus (Boophilus) microplus") == "Rhipicephalus microplus"
    assert O.full_name("B. annulatus", "") == "Rhipicephalus annulatus"
    assert O.full_name("Rh. Sanguineus", "Rhipicephalus sanguineus") == "Rhipicephalus sanguineus"
    assert O.full_name("H. m. marginatum", "Hyalomma marginatum marginatum and Haemaphysalis") == "Hyalomma m. marginatum"


def test_occurrence_known_names():
    import pandas as pd
    import gtra.fulltext_occurrence as O
    d = pd.DataFrame({"oa_id": ["W", "W"], "species": ["H. punctata", "H. dromedarii"]})
    out = O.scientific_names(d, {"W": "Hyalomma and Haemaphysalis"},
                             known={"W": ["Haemaphysalis punctata", "Hyalomma dromedarii", "Ixodes ricinus"]})
    assert out.scientificName.tolist() == ["Haemaphysalis punctata", "Hyalomma dromedarii"]
    d2 = pd.DataFrame({"oa_id": ["V", "W"], "species": ["H. dromedarii", "Hyalomma dromedarii"]})
    assert O.scientific_names(d2, {}).scientificName.tolist() == ["Hyalomma dromedarii"] * 2   # corpus-wide


def test_occurrence_resolver():
    import pandas as pd
    import gtra.fulltext_occurrence as O
    import gtra.taxa_lexicon as T
    from tests.test_taxa_lexicon import LEX
    d = pd.DataFrame({"oa_id": ["W", "W"], "species": ["I. ricinus", "Hy. dromeddari"]})
    out = O.scientific_names(d, {"W": "Ixodes ricinus Hyalomma"}, resolver=T.Resolver(LEX))
    assert out[["scientificName", "taxonID"]].values.tolist() == [["Ixodes ricinus", "NCBI:txid34613"], ["Hyalomma dromeddari", ""]]


class _FakeResolver:
    SPECIES = {"Hyalomma dromedarii": 34627, "Haemaphysalis sulcata": 1, "Rhipicephalus decoloratus": 2,
               "Ixodes ricinus": 34613, "Hyalomma marginatum": 3}
    GENERA = {"Hyalomma": 34625, "Haemaphysalis": 34622, "Rhipicephalus": 34630, "Ixodes": 6944}

    def resolve_name(self, n):
        if n in self.SPECIES:
            return [{"facet": "tick_taxa", "name": n, "taxid": self.SPECIES[n], "level": "species", "rank": "species"}]
        if n.startswith("Hyalomma marginatum"):
            return [{"facet": "tick_taxa", "name": "Hyalomma marginatum", "taxid": 3, "level": "species", "rank": "species"}]
        g = n.split()[0]
        return [{"facet": "tick_taxa", "name": g, "taxid": self.GENERA[g], "level": "genus", "rank": "genus"}] if g in self.GENERA else []


def test_resolve_never_falls_back_to_genus():
    import gtra.fulltext_occurrence as O
    r, pool = _FakeResolver(), ["Hyalomma dromedarii", "Rhipicephalus decoloratus"]
    assert O.resolve("Hyalomma dromeddari", r, pool) == ("Hyalomma dromedarii", "NCBI:txid34627")
    assert O.resolve("Rhipicephalus decolaratus", r, pool) == ("Rhipicephalus decoloratus", "NCBI:txid2")
    assert O.resolve("H. sulcata", r, pool) == ("Haemaphysalis sulcata", "NCBI:txid1")
    assert O.resolve("Haemaphysalis longinus", r, pool) == ("Haemaphysalis longinus", "")       # no genus fallback
    assert O.resolve("Hyalomma spp.", r, pool) == ("Hyalomma", "NCBI:txid34625")              # genus asked: genus
    assert O.resolve("Hyalomma marginatum marginatum", r, pool)[1] == "NCBI:txid3"
    assert O.resolve("Hyalomma m. marginatum", r, pool)[1] == "NCBI:txid3"
    assert O.resolve("H. m. marginatum", r, pool)[1] == "NCBI:txid3"


def test_llm_name_help_only_when_ncbi_confirms():
    import pandas as pd
    import gtra.fulltext_occurrence as O
    r = _FakeResolver()
    d = pd.DataFrame({"oa_id": ["W", "W", "W"], "species": ["H. otophila", "Haemaphysalis longinus", "I. ricinus"],
                      "country": ["ITA"] * 3})
    d["taxon_group"] = "tick"
    d = O.scientific_names(d, {"W": "Ixodes ricinus. H. otophila on hedgehogs. Hyalomma and Haemaphysalis longinus"}, resolver=r)
    assert d.name_method.tolist() == ["unmatched", "unmatched", "ncbi"]
    q = O.name_queue(d, {"W": "Title\nH. otophila on hedgehogs"})
    assert q.name.tolist() == ["H. otophila", "Haemaphysalis longinus"] and "otophila" in q.context.iloc[0]
    ans = {q.oa_id[0]: O.occ_names_validate({"name": "Haemaphysalis sulcata", "confidence": "high"}),   # confirmed
           q.oa_id[1]: O.occ_names_validate({"name": "Haemaphysalis longicornis", "confidence": "low"})}  # too unsure
    d2, dec = O.apply_llm_names(d, q, ans, r)
    assert dec.accepted.tolist() == [True, False]
    assert d2.name_method.tolist() == ["llm+ncbi", "unmatched", "ncbi"] and d2.taxonID.iloc[0] == "NCBI:txid1"
    ans2 = {q.oa_id[0]: O.occ_names_validate({"name": "Hyalomma otophila", "confidence": "high"})}  # not a known species
    assert not O.apply_llm_names(d, q, ans2, r)[1].accepted.iloc[0]
    assert "NAME: H. otophila" in O.occ_names_message(q.to_dict("records"))


def test_qualifier_and_boophilus():
    import pandas as pd
    import gtra.fulltext_occurrence as O
    assert O.qualifier("Rhipicephalus sp. near warburtoni") == "sp. near warburtoni"
    assert O.qualifier("Rhipicephalus near pravus") == "near pravus"
    assert O.qualifier("Ixodes cf. ricinus") == "cf. ricinus"
    assert O.qualifier("Ixodes ricinus") == "" and O.qualifier("Amblyomma spp.") == ""
    r = _FakeResolver()
    d = pd.DataFrame({"oa_id": ["W"] * 3, "species": ["Rhipicephalus sp. near warburtoni", "Boophilus", "Ixodes ricinus"],
                      "level": ["species", "genus", "species"]})
    out = O.scientific_names(d, {}, resolver=r)
    assert out.scientificName.tolist() == ["Rhipicephalus", "Rhipicephalus", "Ixodes ricinus"]
    assert out.taxonID.tolist()[:2] == ["NCBI:txid34630"] * 2
    dwc = O.to_dwc(out.assign(status="present", life_stage="adult", count=1, place="", admin="", country="", lat=None,
                              lon=None, coords_as_written="", elevation_m=None, date_from="", date_to="",
                              date_as_written="", protocol="", host="", habitat="", evidence="", n=[1, 2, 3]))
    assert dwc.identificationQualifier.tolist() == ["sp. near warburtoni", "", ""] and dwc.taxonRank.tolist()[0] == "genus"


def _fake_gbif(name):
    db = {"Haemaphysalis otophila": {"usageKey": 2183110, "canonicalName": "Haemaphysalis otophila", "rank": "SPECIES",
                                     "status": "ACCEPTED", "matchType": "EXACT", "confidence": 99, "order": "Ixodida"},
          "Haemaphysalis numidiana": {"usageKey": 2183120, "canonicalName": "Haemaphysalis numidiana", "rank": "SPECIES",
                                      "status": "SYNONYM", "species": "Haemaphysalis numidiana", "acceptedUsageKey": 2183121,
                                      "matchType": "EXACT", "confidence": 98, "order": "Ixodida"},
          "Hyalomma otophila": {"matchType": "HIGHERRANK", "rank": "GENUS", "order": "Ixodida", "confidence": 95},
          "Argas argas": {"matchType": "HIGHERRANK", "rank": "GENUS", "order": "Ixodida", "confidence": 94},
          "Ixodes pulex": {"usageKey": 1, "canonicalName": "Pulex irritans", "rank": "SPECIES", "status": "ACCEPTED",
                           "matchType": "FUZZY", "confidence": 92, "order": "Siphonaptera"}}
    return db.get(name, {"matchType": "NONE"})


def test_gbif_review_and_genus_fallback(tmp_path):
    import pandas as pd
    import gtra.fulltext_occurrence as O
    gb = O.GbifNames(tmp_path / "gbif.json", fetch=_fake_gbif)
    assert gb("Haemaphysalis otophila") == {"name": "Haemaphysalis otophila", "key": 2183110, "rank": "SPECIES"}
    assert gb("Haemaphysalis numidiana")["key"] == 2183121 and gb("Ixodes pulex") is None and gb("Argas argas") is None
    assert O.GbifNames(tmp_path / "gbif.json", fetch=lambda n: 1 / 0)("Haemaphysalis otophila")   # cached on disk
    r = _FakeResolver()
    r.GENERA["Argas"] = 34601
    assert O.resolve("H. otophila", r, [], gb) == ("Haemaphysalis otophila", "GBIF:2183110")     # only one genus exists
    d = pd.DataFrame({"oa_id": ["W1", "W2", "W3", "W3"], "species": ["H. otophila", "Argas argas", "Ixodes ricinus", "Ixodes xyz"],
                      "level": ["species"] * 4, "taxon_group": ["tick"] * 4})
    d = O.scientific_names(d, {"W1": "Haemaphysalis and Hyalomma"}, resolver=r, gbif=gb)
    assert d.name_method.tolist() == ["gbif", "unmatched", "ncbi", "unmatched"]
    sheet = O.names_review_sheet(d, None, pd.DataFrame(columns=["paper", "name", "context"]), tmp_path / "rev.xlsx")
    assert sheet.name.tolist() == ["Argas argas", "Ixodes xyz"]
    x = pd.read_excel(tmp_path / "rev.xlsx", sheet_name="review", dtype=str).fillna("")
    x.loc[1, "decision"], x.loc[1, "corrected_name"] = "use_corrected_name", "Ixodes ricinus"
    with pd.ExcelWriter(tmp_path / "rev.xlsx") as xw:
        x.to_excel(xw, sheet_name="review", index=False)
    again = O.names_review_sheet(d, None, pd.DataFrame(columns=["paper", "name", "context"]), tmp_path / "rev.xlsx")
    assert again.decision.tolist() == ["", "use_corrected_name"]                                   # your answer kept
    f = O.apply_names_review(d, again, r, gbif=gb)
    assert f.name_method.tolist() == ["gbif", "genus_fallback", "ncbi", "reviewed"]
    assert f.scientificName.tolist() == ["Haemaphysalis otophila", "Argas", "Ixodes ricinus", "Ixodes ricinus"]
    assert f.identificationRemarks.iloc[1] == "published as 'Argas argas', not matched to a recognised species"
    dwc = O.to_dwc(f.assign(status="present", life_stage="adult", count=1, place="", admin="", country="", lat=None,
                            lon=None, coords_as_written="", elevation_m=None, date_from="", date_to="",
                            date_as_written="", protocol="", host="", habitat="", evidence="", n=[1, 2, 3, 4]))
    assert dwc.taxonRank.tolist() == ["species", "genus", "species", "species"] and dwc.taxonID.iloc[0] == "GBIF:2183110"


def test_candidates_and_constrained_choice(tmp_path):
    import pandas as pd
    import gtra.fulltext_occurrence as O
    r = _FakeResolver()
    r.lex = pd.DataFrame({"facet": "tick_taxa", "level": "species",
                          "name": ["Haemaphysalis sulcata", "Haemaphysalis punctata", "Hyalomma dromedarii", "Hyalomma marginatum",
                                   "Harmophysalis sulcata", "Haemaphysalis numidianus"],
                          "cls": ["scientific name"] * 4 + ["misspelling", "misspelling"],
                          "genus": ["Haemaphysalis", "Haemaphysalis", "Hyalomma", "Hyalomma", "Haemaphysalis", "Haemaphysalis"]})
    gl = {"Haemaphysalis": [{"name": "Haemaphysalis numidica", "key": 9, "genus": "Haemaphysalis", "order": "Ixodida",
                             "status": "ACCEPTED"},
                            {"name": "Haemaphysalis parva", "key": 8, "genus": "Haemaphysalis", "order": "Ixodida", "status": "ACCEPTED"},
                            {"name": "Haemaphysalis numidiaa", "key": 6, "genus": "Haemaphysalis", "order": "Ixodida",
                             "status": "MISAPPLIED"},
                            {"name": "Coxiella endosymbiont numidica", "key": 5, "genus": "Coxiella", "order": "Legionellales",
                             "status": "ACCEPTED"}],
          "Hyalomma": [{"name": "Hyalomma lusitanicum", "key": 7, "genus": "Hyalomma", "order": "Ixodida", "status": "ACCEPTED"}]}
    def fetch(n):                         # the match service does not know it: accepted via the genus list
        return {"matchType": "HIGHERRANK"} if n == "Haemaphysalis numidica" else {"usageKey": 9, "canonicalName": n, "rank": "SPECIES", "status": "ACCEPTED", "matchType": "EXACT",
                "confidence": 99, "order": "Ixodida"} if n == "Haemaphysalis numidica" else {"matchType": "NONE"}
    gb = O.GbifNames(tmp_path / "g.json", fetch=fetch, fetch_list=lambda g: gl.get(g, []))
    c = O.candidates("H. numidiana", r, gb)
    assert c[0] == "Haemaphysalis numidica" and "Haemaphysalis numidiaa" not in c and not any("Coxiella" in x for x in c)
    assert gb.listed("Haemaphysalis numidica") == {"name": "Haemaphysalis numidica", "key": 9}
    assert O.candidates("Hyalomma dromeddari", r, gb)[0] == "Hyalomma dromedarii"
    assert O.candidates("Ixodes", r, gb) == [] and O.candidates("tick", r, gb) == []
    d = pd.DataFrame({"oa_id": ["W", "W"], "species": ["H. numidiana", "H. xxxxx"], "level": "species", "taxon_group": "tick",
                      "country": "DZA"})
    d = O.scientific_names(d, {"W": "Hyalomma and Haemaphysalis"}, resolver=r, gbif=gb)
    q = O.name_queue(d, {"W": "Title\nH. numidiana on hedgehogs"}, resolver=r, gbif=gb)
    assert "Haemaphysalis numidica" in q.candidates.iloc[0] and "CANDIDATES: Haemaphysalis numidica" in O.occ_names_message(q.to_dict("records"))
    ans = {q.oa_id[0]: O.occ_names_validate({"choice": "Haemaphysalis numidica", "confidence": "high"}),
           q.oa_id[1]: O.occ_names_validate({"choice": "Ixodes ricinus", "confidence": "high"})}    # not a candidate
    d2, dec = O.apply_llm_names(d, q, ans, r, gbif=gb)
    assert dec.accepted.tolist() == [True, False] and dec.from_candidates.tolist() == [True, False]
    assert d2.scientificName.iloc[0] == "Haemaphysalis numidica" and d2.taxonID.iloc[0] == "GBIF:9"
    assert d2.name_method.tolist() == ["llm+gbif", "unmatched"]
    sheet = O.names_review_sheet(d2, dec, q, tmp_path / "r.xlsx")
    assert sheet.name.tolist() == ["H. xxxxx"]


def test_facts_source():
    import pandas as pd
    assert X.source_from_text("ticks from livestock") == "livestock"
    assert X.source_from_text("ticks collected from dogs") == "dogs"
    assert X.source_from_text("questing I. ricinus") == "vegetation" and X.source_from_text("I. ricinus") == ""
    v = X.validate_facts({"prevalence": [{"pathogen": "CCHFV", "tested_organism": "H. marginatum", "sample_type": "tick",
                                          "source": "Cattle", "n_tested": 120, "n_positive": 9}]})
    assert v["prevalence"][0]["source"] == "Cattle"
    c = [c for c in RG.load_cases("facts") if c["id"] == "F12"]
    v2 = X.validate_facts({"prevalence": [
        {"pathogen": "CCHFV", "tested_organism": "Hyalomma marginatum", "sample_type": "tick", "source": s, "n_tested": a,
         "n_positive": b} for s, a, b in (("cattle", 120, 9), ("sheep", 60, 2), ("vegetation", 80, 0))]})
    assert RG.score_facts(c, {RG._oa_id(c[0]): v2}).passed.all()
    old = {"prevalence": [{"pathogen": "R", "tested_organism": "ticks from livestock", "sample_type": "tick",
                           "n_tested": 5, "n_positive": 1}]}                  # a v4 answer: no source
    t = X.tables({"W": X.validate_facts(old)}, pd.DataFrame({"oa_id": ["W"], "parser": ["jats"]}))
    assert t["prevalence"][["source", "source_basis"]].values.tolist() == [["livestock", "from_tested_organism"]]
