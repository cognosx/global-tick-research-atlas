import pandas as pd
from gtra import taxa_lexicon as T

LEX = pd.DataFrame([
    # key, name, taxid, facet, cls, rank, level, accepted, display, genus, host_group
    ("rhipicephalus microplus", "Rhipicephalus microplus", 6941, "tick_taxa", "scientific name", "species", "species", "Rhipicephalus microplus", "Rhipicephalus microplus", "Rhipicephalus", ""),
    ("boophilus microplus", "Boophilus microplus", 6941, "tick_taxa", "synonym", "species", "species", "Rhipicephalus microplus", "Rhipicephalus microplus", "Rhipicephalus", ""),
    ("rhipicephalus sanguineus", "Rhipicephalus sanguineus", 34632, "tick_taxa", "scientific name", "species", "species", "Rhipicephalus sanguineus", "Rhipicephalus sanguineus", "Rhipicephalus", ""),
    ("ixodes scapularis", "Ixodes scapularis", 6945, "tick_taxa", "scientific name", "species", "species", "Ixodes scapularis", "Ixodes scapularis", "Ixodes", ""),
    ("ixodes dammini", "Ixodes dammini", 6945, "tick_taxa", "synonym", "species", "species", "Ixodes scapularis", "Ixodes scapularis", "Ixodes", ""),
    ("ixodes ricinus", "Ixodes ricinus", 34613, "tick_taxa", "scientific name", "species", "species", "Ixodes ricinus", "Ixodes ricinus", "Ixodes", ""),
    ("hyalomma dromedarii", "Hyalomma dromedarii", 34627, "tick_taxa", "scientific name", "species", "species", "Hyalomma dromedarii", "Hyalomma dromedarii", "Hyalomma", ""),
    ("haemaphysalis doenitzi", "Haemaphysalis doenitzi", 1, "tick_taxa", "scientific name", "species", "species", "Haemaphysalis doenitzi", "Haemaphysalis doenitzi", "Haemaphysalis", ""),
    ("dermacentor variabilis", "Dermacentor variabilis", 34621, "tick_taxa", "scientific name", "species", "species", "Dermacentor variabilis", "Dermacentor variabilis", "Dermacentor", ""),
    ("ixodidae", "Ixodidae", 6939, "tick_taxa", "scientific name", "family", "family", "Ixodidae", "Ixodidae", "", ""),
    ("ixodida", "Ixodida", 6935, "tick_taxa", "scientific name", "order", "unspecified", "Ixodida", "Ixodida", "", ""),
    ("cchfv", "CCHFV", 3052518, "pathogens", "acronym", "species", "species", "Orthonairovirus haemorrhagiae", "Crimean-Congo hemorrhagic fever virus", "", ""),
    ("borreliella burgdorferi", "Borreliella burgdorferi", 139, "pathogens", "scientific name", "species", "species", "Borreliella burgdorferi", "Borreliella burgdorferi", "Borreliella", ""),
    ("dogs", "dogs", 9615, "hosts", "common name", "subspecies", "species", "Canis lupus familiaris", "Canis lupus familiaris", "Canis", "dogs"),
    ("turkey", "turkey", 9103, "hosts", "genbank common name", "species", "species", "Meleagris gallopavo", "Meleagris gallopavo", "Meleagris", "birds"),
], columns=["key", "name", "taxid", "facet", "cls", "rank", "level", "accepted", "display", "genus", "host_group"])


def res(t, a="", y=None, cc=None):
    return T.Resolver(LEX).resolve(t, a, y, cc)


def test_synonyms_abbrev_and_levels():
    ms = res("Boophilus microplus and hard ticks", "R. microplus larvae; Hy. dromedarii; Ha. doenitzi")
    names = [(m["name"], m["level"], m["method"]) for m in ms]
    assert ("Rhipicephalus microplus", "species", "synonym") in names
    assert ("Ixodidae", "family", "group_word") in names
    assert ("Rhipicephalus microplus", "species", "abbreviation") in names
    assert ("Hyalomma dromedarii", "species", "abbreviation") in names
    assert ("Haemaphysalis doenitzi", "species", "abbreviation") in names
    assert T.summarize(ms)["tick_level"] == "species"


def test_vernacular_context_and_rules():
    us = {m["as_written"]: m for m in res("Dog ticks and deer ticks", "Ixodes dammini", 1990, ["USA"])}
    assert us["Dog ticks"]["name"] == "Dermacentor variabilis" and us["Dog ticks"]["method"] == "vernacular_context"
    assert us["deer ticks"]["name"] == "Ixodes scapularis"
    amb = res("Dog ticks", "")[0]
    assert amb["method"] == "vernacular_ambiguous" and amb["name"] == "" and "Dermacentor variabilis" in amb["candidates"]
    rs = [m for m in res("Rhipicephalus sanguineus on dogs in Turkey") if m["facet"] == "tick_taxa"][0]
    assert rs["name"] == "Rhipicephalus sanguineus s.l." and rs["level"] == "complex"
    au = [m for m in res("Rhipicephalus microplus in Queensland", "", 2015, ["AUS"]) if m["facet"] == "tick_taxa"][0]
    assert au["name"] == "Rhipicephalus australis"


def test_pathogens_hosts_and_unspecified():
    ms = res("Ticks from dogs", "CCHFV and Borrelia burgdorferi sensu lato; turkey vultures in Turkey")
    s = T.summarize(ms)
    assert s["tick_level"] == "unspecified" and s["tick_taxa"] == []
    assert "Crimean-Congo hemorrhagic fever virus" in s["pathogens"] and "Borrelia burgdorferi s.l." in s["pathogens"]
    assert s["hosts"] == ["birds", "dogs"]
    assert T.summarize(res("Rhipicephalus microplus in rhipicephalus microplus"))["tick_taxa"] == ["Rhipicephalus microplus"]


def test_review_fixes(tmp_path):
    lex = pd.concat([LEX, pd.DataFrame([
        ("arizona", "Arizona", 2, "hosts", "scientific name", "genus", "genus", "Arizona", "Arizona", "Arizona", "reptiles"),
        ("ornithodoros guaporensis", "Ornithodoros guaporensis", 3, "tick_taxa", "synonym", "species", "species", "Alectorobius guaporensis", "Alectorobius guaporensis", "Alectorobius", ""),
    ], columns=LEX.columns)])
    ms = T.Resolver(lex).resolve("Ticks in Arizona", "Ornithodoros guaporensis; deer ticks", 2010, ["DEU"])
    names = {m["as_written"]: m["name"] for m in ms}
    assert "Arizona" not in names
    assert names["Ornithodoros guaporensis"] == "Ornithodoros guaporensis"
    assert names["deer ticks"] == "Ixodes"
    p = tmp_path / "lex"
    lex.to_parquet(tmp_path / f"lex_{T.LEXICON_VERSION}.parquet")
    assert len(T.load_or_build(tmp_path / "lex.parquet", tmp_path)) == len(lex)


def test_tidy_reviewed_wins_and_tick_family_words():
    import pandas as pd
    from gtra import taxa_lexicon as T
    a = pd.DataFrame([
        {"term": "lone star nymphs", "facet": "stage", "name": "Amblyomma americanum", "level": "", "kind": "", "taxid": "", "note": "LLM"},
        {"term": "lone star nymphs", "facet": "tick_taxa", "name": "Amblyomma americanum", "level": "species", "kind": "",
         "taxid": "", "note": "reviewed 2026-12-03"},
        {"term": "ARGASIDEA", "facet": "ignore", "name": "", "level": "", "kind": "", "taxid": "", "note": "LLM: group_word (no organism to keep)"}])
    t = T.tidy_additions(a)
    assert list(t["facet"]) == ["tick_taxa"]


def test_short_curated_terms_only_for_names_given_alone(tmp_path):
    import pandas as pd
    from gtra import taxa_lexicon as T
    f = tmp_path / "a.csv"
    pd.DataFrame([
        {"term": "Ir", "facet": "tick_taxa", "name": "Ixodes ricinus", "level": "species", "kind": "", "taxid": "", "note": "LLM"},
        {"term": "H. spp.", "facet": "ignore", "name": "", "level": "", "kind": "", "taxid": "", "note": "LLM: group_word"},
        {"term": "I", "facet": "tick_taxa", "name": "Ixodes", "level": "genus", "kind": "", "taxid": "", "note": "LLM"},
    ]).to_csv(f, index=False)
    R = T.Resolver(LEX, additions=[f])
    assert [m["name"] for m in R.resolve_name("Ir")] == ["Ixodes ricinus"]
    free = [m for m in R.resolve("I found Ir here", "") if m["facet"] == "tick_taxa"]
    assert not free                                   # "I" dropped, "Ir" not matched in free text


def test_bare_adjectives_never_global_host_names():
    from gtra.taxa_lexicon import GENERIC_HOST_RX
    for t in ["Indigenous", "native", "Crossbred", "local breeds", "Animal"]:
        assert GENERIC_HOST_RX.match(t), t
    for t in ["Indians", "Muturu", "Gallus gallus"]:
        assert not GENERIC_HOST_RX.match(t), t
