import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import entities as E


def _queue():
    base = {"need": "name", "suggested_name": "", "suggested_facet": "", "suggested_level": "", "division": "", "taxid": "",
            "gbif_key": "", "n_hits": 0, "source": "none", "auto_accept": False, "decision": "", "edit_name": "",
            "edit_facet": "", "edit_level": "", "edit_kind": "", "note": "", "llm_kind": "", "llm_name": "",
            "llm_tick_borne": "", "llm_reason": "", "verified_by": ""}
    rows = [dict(base, facet="tick_taxa", found_as="H. dromaderii", cleaned="H. dromaderii", llm_kind="tick",
                 llm_name="Hyalomma dromedarii", llm_reason="abbreviation expanded from the title"),
            dict(base, facet="tick_taxa", found_as="Ixodes foo", cleaned="Ixodes foo", source="gbif_fuzzy",
                 suggested_name="Ixodes fuscipes", suggested_facet="tick_taxa", suggested_level="species"),
            dict(base, facet="pathogens", found_as="Bm86", cleaned="Bm86", llm_kind="protein_or_gene", llm_name="Bm86"),
            dict(base, facet="hosts", found_as="weird", cleaned="weird")]
    return pd.DataFrame(rows)


def test_ok_flow(tmp_path):
    path = tmp_path / "names.xlsx"
    q = E.save_review_queue(_queue(), path)
    assert list(q.columns[:2]) == ["ok", "proposal"] and q.proposal.str.startswith("LLM: Hyalomma dromedarii").any()
    sheet = pd.read_excel(path, sheet_name="review", dtype=str).fillna("")
    sheet.loc[sheet.found_as.eq("H. dromaderii"), "ok"] = "y"
    sheet.loc[sheet.found_as.eq("Ixodes foo"), "ok"] = "Y"
    sheet.loc[sheet.found_as.eq("Bm86"), "ok"] = "y"
    sheet.loc[sheet.found_as.eq("weird"), "ok"] = "n"
    with pd.ExcelWriter(path) as xw:
        sheet.to_excel(xw, sheet_name="review", index=False)
    q2 = E.save_review_queue(_queue(), path).set_index("found_as")             # rebuilt: typed ok kept and applied
    assert q2.loc["H. dromaderii", ["decision", "edit_name", "edit_facet", "edit_level"]].tolist() == \
        ["edit", "Hyalomma dromedarii", "tick_taxa", "species"]
    assert q2.loc["Ixodes foo", "decision"] == "accept" and q2.loc["Bm86", "decision"] == "move"
    assert q2.loc["weird", "decision"] == "skip"
    add = E.apply_curation(pd.read_excel(path).fillna(""), tmp_path / "additions.csv")
    a = add.set_index("term")
    assert a.loc["H. dromaderii", "name"] == "Hyalomma dromedarii" and a.loc["Ixodes foo", "name"] == "Ixodes fuscipes"
    assert a.loc["Bm86", "facet"] == "molecule" and "weird" not in a.index


def test_occurrence_ok():
    from gtra import fulltext_occurrence as O

    class R:
        def resolve_name(self, n):
            return [{"facet": "tick_taxa", "name": n, "level": "species", "taxid": "1"}] if n == "Hyalomma dromedarii" else []
    d = pd.DataFrame({"oa_id": ["W1", "W1"], "scientificName": ["H. dromaderii", "X y"], "species": ["H. dromaderii", "X y"],
                      "taxonID": "", "name_method": "unmatched", "taxon_group": "tick", "identificationQualifier": ""})
    rev = pd.DataFrame({"paper": ["W1", "W1"], "name": ["H. dromaderii", "X y"], "suggested": ["Hyalomma dromedarii", ""],
                        "ok": ["y", "n"], "decision": ["", ""], "corrected_name": ["", ""], "now": ["", ""]})
    out = O.apply_names_review(d, rev, R())
    assert out.loc[0, "name_method"] == "reviewed" and out.loc[1, "name_method"] == "reviewed_as_written"


def test_occurrence_not_a_tick():
    from gtra import fulltext_occurrence as O
    d = pd.DataFrame({"oa_id": ["W1"], "scientificName": ["C. felis"], "species": ["C. felis"], "taxonID": "",
                      "name_method": "unmatched", "taxon_group": "tick", "identificationQualifier": ""})
    rev = pd.DataFrame({"paper": ["W1"], "name": ["C. felis"], "suggested": ["Ctenocephalides felis"], "ok": ["y"],
                        "decision": [""], "corrected_name": [""], "now": [""]})
    out = O.apply_names_review(d, rev, None)
    assert out.loc[0, "taxon_group"] == "non_tick" and out.loc[0, "name_method"] == "reviewed_not_tick"


def test_llm_not_tick_set_aside():
    from gtra import fulltext_occurrence as O
    d = pd.DataFrame({"oa_id": ["W1", "W1"], "scientificName": ["D. gallinae", "H. foo"], "species": ["D. gallinae", "H. foo"],
                      "taxonID": "", "name_method": "unmatched", "taxon_group": "tick"})
    q = pd.DataFrame({"oa_id": ["k1", "k2"], "paper": ["W1", "W1"], "name": ["D. gallinae", "H. foo"], "candidates": ["", ""]})
    ans = {"k1": {"name": "Dermanyssus gallinae", "confidence": "high", "reason": "poultry red mite"},
           "k2": {"name": "Hyalomma foo", "confidence": "low", "reason": "?"}}
    class R:
        def resolve_name(self, n):
            return []
    out, dec = O.apply_llm_names(d, q, ans, R())
    assert out.loc[0, "taxon_group"] == "non_tick" and out.loc[0, "name_method"] == "llm_not_tick"
    assert out.loc[1, "taxon_group"] == "tick" and dec.set_aside.tolist() == [True, False]


def test_ok_column_accepts_a_typed_name():
    from gtra import entities as E
    q = pd.DataFrame({"facet": ["pathogens", "pathogens", "tick_taxa", "pathogens", "pathogens", "tick_taxa"],
                      "found_as": ["BLTV1", "B. burgdorferi", "H. spp.", "ECF", "BAL", "Rsa"],
                      "cleaned": ["BLTV1", "B. burgdorferi", "H. spp.", "ECF", "BAL", "Rsa"],
                      "ok": ["Bole tick virus 1", "Borrelia burgdorferi", "Hyalomma", "East Coast fever", "/",
                             "South Africa"],
                      "decision": "", "edit_name": "", "edit_facet": "", "edit_level": "", "edit_kind": "", "note": "",
                      "proposal_action": ""})
    out = E.ok_to_decision(q)
    assert out.decision.tolist() == ["edit", "edit", "edit", "edit", "", ""]
    assert out.edit_name.tolist()[:4] == ["Bole tick virus 1", "Borrelia burgdorferi", "Hyalomma", "Theileria parva"]
    assert out.edit_level.tolist()[:3] == ["species", "species", "genus"]
    # a disease is translated to its pathogen and said so; "/" stays open; a non-tick name in tick_taxa is refused
    assert "is a disease" in out.note.iloc[3] and "left open" in out.note.iloc[4]
    assert "does not start with a tick genus" in out.note.iloc[5]


def test_verify_edits():
    from gtra import entities as E
    q = pd.DataFrame({"decision": ["edit", "edit"], "edit_name": ["Ornithodoros puertoricensis", "Awat tick nairovirus"],
                      "note": ""})
    ncbi = lambda ns: pd.DataFrame([{"query": "Ornithodoros puertoricensis", "taxid": "1", "sci_name": "Alectorobius puertoricensis"}])
    gbif = lambda ns: pd.DataFrame(columns=["query", "gbif_key", "gbif_name"])
    out = E.verify_edits(q, ncbi, gbif)
    assert out.edit_taxid.tolist() == ["1", ""] and "Alectorobius" in out.note.iloc[0]
    assert "not in NCBI or GBIF" in out.note.iloc[1]


def test_accepted_name_is_kept_beside_the_literature_name(tmp_path):
    from gtra import entities as E, taxa_lexicon as TX
    q = pd.DataFrame({"decision": ["edit"], "edit_name": ["Dhori virus"], "facet": ["pathogens"], "found_as": ["DHOV"],
                      "cleaned": ["DHOV"], "edit_facet": [""], "edit_level": ["species"], "edit_kind": [""], "note": [""],
                      "suggested_name": [""], "suggested_facet": [""], "suggested_level": [""], "taxid": [""],
                      "llm_tick_borne": [""]})
    ncbi = lambda ns: pd.DataFrame([{"query": "Dhori virus", "taxid": "11569", "sci_name": "Thogotovirus dhoriense"}])
    q = E.verify_edits(q, ncbi, lambda ns: pd.DataFrame(columns=["query", "gbif_key", "gbif_name"]))
    assert q.edit_accepted_name.iloc[0] == "Thogotovirus dhoriense" and q.edit_taxid.iloc[0] == "11569"
    add = tmp_path / "add.csv"
    E.apply_curation(q, add)
    a = pd.read_csv(add, dtype=str).fillna("")
    assert "accepted_name" in TX.ADDITION_COLS
    row = a[a.term.eq("DHOV")].iloc[0]
    assert row["name"] == "Dhori virus" and row.accepted_name == "Thogotovirus dhoriense" and row.taxid == "11569"
    # and it reaches the resolver's mentions
    lex = pd.DataFrame(columns=["key", "name", "taxid", "facet", "cls", "rank", "level", "accepted", "display", "genus",
                                "host_group"])
    r = TX.Resolver(lex, additions=[str(add)])
    hits = [m for m in r.resolve_name("DHOV") if m.get("name")]
    assert hits and hits[0]["accepted_name"] == "Thogotovirus dhoriense"


def test_many_names_one_organism():
    """Every way the papers write a virus maps to one taxid and one shown name, with the authority's name beside it."""
    from gtra import taxa_lexicon as TX
    rows = [("hepatitis c virus", "Hepatitis C virus", "scientific name"), ("hcv", "HCV", "acronym"),
            ("hepacivirus hominis", "Hepacivirus hominis", "synonym"), ("hepatitis c", "hepatitis C", "common name")]
    lex = pd.DataFrame([{"key": k, "name": n, "taxid": 11103, "facet": "pathogens", "cls": c, "rank": "species",
                         "level": "species", "accepted": "Hepacivirus hominis", "display": "Hepatitis C virus",
                         "genus": "Hepacivirus", "host_group": ""} for k, n, c in rows])
    r = TX.Resolver(lex)
    for written in ("HCV", "hepatitis C virus", "Hepacivirus hominis", "hepatitis C"):
        hits = [m for m in r.resolve_name(written) if m.get("name")]
        assert hits, written
        assert hits[0]["name"] == "Hepatitis C virus" and hits[0]["taxid"] == 11103
        assert hits[0]["accepted_name"] == "Hepacivirus hominis"


def test_legend_disease_and_not_a_taxon():
    from gtra import entities as E
    legend = "AMP: Amphistome, MON: Moniezia, COC: Coccidia, BAL: Balantidium, STR: Strongyle"
    q = pd.DataFrame({"facet": ["pathogens"] * 3 + ["tick_taxa", "hosts", "pathogens"],
                      "found_as": ["AMP", "BAL", "ZZZ", "TCL", "Vero cells", "ECF"],
                      "cleaned": ["AMP", "BAL", "ZZZ", "TCL", "Vero cells", "ECF"],
                      "ok": [legend, legend, legend, "tick count (TCL)", "Vero cells", "East Coast Fever"],
                      "decision": "", "edit_name": "", "edit_facet": "", "edit_level": "", "edit_kind": "", "note": "",
                      "proposal_action": ""})
    out = E.ok_to_decision(q)
    assert out.edit_name.tolist()[:2] == ["Amphistome", "Balantidium"]
    assert out.decision.iloc[2] == "" and "no entry" in out.note.iloc[2]
    assert "variable" in out.note.iloc[3] and "cell line" in out.note.iloc[4]
    assert out.loc[5, ["decision", "edit_name", "edit_facet"]].tolist() == ["edit", "Theileria parva", "pathogens"]


def test_codes_are_scoped_to_their_papers(tmp_path):
    from gtra import entities as E
    q = pd.DataFrame({"decision": ["edit", "edit"], "edit_name": ["Amblyomma testudinarium", "Haemaphysalis longicornis"],
                      "facet": ["tick_taxa", "tick_taxa"], "found_as": ["AT", "Haemaphysalis longicornis"],
                      "cleaned": ["AT", "Haemaphysalis longicornis"], "papers": ["W1 W2", "W3"],
                      "edit_facet": "", "edit_level": ["species", "species"], "edit_kind": "", "note": "",
                      "suggested_name": "", "suggested_facet": "", "suggested_level": "", "taxid": "",
                      "llm_tick_borne": ""})
    add = tmp_path / "a.csv"
    E.apply_curation(q, add)
    a = pd.read_csv(add, dtype=str).fillna("").set_index("term")
    assert a.loc["AT", "papers"] == "W1 W2"          # a code: only in its papers
    assert a.loc["Haemaphysalis longicornis", "papers"] == ""    # a real name: everywhere


def test_your_answer_overrides_a_machine_guess():
    """The LLM pre-filled decision = ignore ("group word"); the reviewer then names the genus. The reviewer wins."""
    from gtra import entities as E
    q = pd.DataFrame({"facet": ["tick_taxa", "tick_taxa", "tick_taxa"], "found_as": ["H. spp.", "R. spp.", "LST"],
                      "cleaned": ["H. spp.", "R. spp.", "LST"], "ok": ["Haemaphysalis", "Rhipicephalus", "y"],
                      "decision": ["ignore", "ignore", "ignore"],
                      "note": ["LLM: group_word (no organism to keep)"] * 3,
                      "decided_by": ["llm", "llm", "llm"], "edit_name": "", "edit_facet": "", "edit_level": "",
                      "edit_kind": "", "proposal_action": ["", "", ""]})
    out = E.ok_to_decision(q)
    assert out.decision.tolist() == ["edit", "edit", ""]
    assert out.edit_name.tolist()[:2] == ["Haemaphysalis", "Rhipicephalus"]
    assert out.edit_level.tolist()[:2] == ["genus", "genus"]
    assert out.decided_by.tolist()[:2] == ["you", "you"]
    assert "no proposal to accept" in out.note.iloc[2]     # y with nothing to accept is not silent


def test_a_decision_you_made_is_not_overwritten():
    from gtra import entities as E
    q = pd.DataFrame({"facet": ["hosts"], "found_as": ["X"], "cleaned": ["X"], "ok": ["Capreolus capreolus"],
                      "decision": ["ignore"], "note": ["not an organism"], "decided_by": ["you"], "edit_name": [""],
                      "edit_facet": [""], "edit_level": [""], "edit_kind": [""], "proposal_action": [""]})
    assert E.ok_to_decision(q).decision.iloc[0] == "ignore"


def test_clean_typed_name():
    """A reviewer types the phrase around the name; the name is taken out of it, a sentence is refused."""
    from gtra.entities import clean_typed_name as C
    assert C("Dermacentor taiwanensis Sugimoto (DT)")[0] == "Dermacentor taiwanensis"
    assert C("Haemaphysalis hystricis Supino (HH),")[0] == "Haemaphysalis hystricis"
    assert C("Ixodes ricinus Linnaeus 1758")[0] == "Ixodes ricinus"
    assert C("Babesia SP1 18S ribosomal RNA gene")[0] == "Babesia SP1"      # the sequence title goes, the code stays
    assert C("Borrelia garinii genotype 20047")[0] == "Borrelia garinii"
    # names that must come through untouched: virus names, informal taxa, numbered variants
    for keep in ("Nipah and Hendra viruses", "University of Helsinki virus", "Coxiella-like endosymbiont",
                 "hemoplasmas", "spirochetes", "CRESS DNA viruses", "Tobacco rattle virus RNA 1", "Ecotype 1",
                 "Medvezhye pound Haematopota Permuto-like virus"):
        assert C(keep)[0] == keep, keep
    assert C("Rhipicephalus sanguineus sensu lato")[0] == "Rhipicephalus sanguineus sensu lato"
    assert C("Rickettsia conorii subsp. caspia")[0] == "Rickettsia conorii subsp. caspia"
    assert C("Bole tick virus 1")[0] == "Bole tick virus 1" and C("Avian avulavirus 17")[0] == "Avian avulavirus 17"
    for sentence in ("Phylogeny of the Ixodes scapularis-associated nematode (ISN)",
                     "At least 3 strains of Coxiella were found prevalent in the investigated area",
                     "two new species were identified, the AT-type Rickettsia sp."):
        assert C(sentence)[0] == "" and "sentence" in C(sentence)[1]
    assert C("hemoplasmas (myc1)")[0] == "hemoplasmas (myc1)"              # informal taxon: kept as the paper has it


def test_sentences_never_become_names():
    from gtra import entities as E
    q = pd.DataFrame({"facet": ["pathogens"] * 2, "found_as": ["ISN", "DT"], "cleaned": ["ISN", "DT"],
                      "ok": ["Phylogeny of the Ixodes scapularis-associated nematode (ISN)",
                             "Dermacentor taiwanensis Sugimoto (DT)"],
                      "decision": "", "edit_name": "", "edit_facet": "", "edit_level": "", "edit_kind": "", "note": "",
                      "proposal_action": ""})
    out = E.ok_to_decision(q)
    assert out.decision.tolist() == ["", "edit"] and out.edit_name.iloc[1] == "Dermacentor taiwanensis"
    assert "sentence" in out.note.iloc[0]


def test_name_audit_and_fix():
    from gtra import entities as E
    add = pd.DataFrame([{"term": "ISN", "facet": "pathogens", "name": "Phylogeny of the Ixodes scapularis nematode (ISN)",
                         "note": ""},
                        {"term": "DT", "facet": "tick_taxa", "name": "Dermacentor taiwanensis Sugimoto (DT)", "note": ""},
                        {"term": "HL", "facet": "tick_taxa", "name": "Haemaphysalis longicornis", "note": ""}])
    rep = E.name_audit(add)
    assert set(rep.term) == {"ISN", "DT"}
    assert E.fix_names(add)[0].name.tolist() == add.name.tolist()          # report only by default
    out, _ = E.fix_names(add, apply=True)
    assert out.name.tolist() == ["", "Dermacentor taiwanensis", "Haemaphysalis longicornis"]
    assert out.facet.iloc[0] == "ignore" and "sentence" in out.note.iloc[0]


def test_papers_written_finds_curated_codes():
    """A code already in the lexicon has no curation layer row, so it must be looked up in the records."""
    import pandas as pd
    from gtra import abbreviations as AB
    recs = [{"oa_id": "W1", "ticks": {"taxa": ["AT"], "mentions": []}, "pathogens": [{"as_written": "Rickettsia sp."}],
             "other_organisms": [], "hosts_written": []},
            {"oa_id": "W2", "ticks": {"taxa": [], "mentions": []}, "pathogens": [{"as_written": "AT", "en": "AT"}],
             "other_organisms": [], "hosts_written": []}]
    by = AB.papers_written(recs)
    assert by[("tick_taxa", "AT")] == ["W1"] and by[("pathogens", "AT")] == ["W2"]
    add = pd.DataFrame([{"term": "AT", "facet": "tick_taxa", "name": "Amblyomma testudinarium", "papers": ""}])
    out, rev = AB.scope_codes(add, by)
    assert out.papers.iloc[0] == "W1" and len(rev) == 0       # scoped from the records, not left ambiguous


def test_papers_written_reads_as_written_lists():
    """write_records stores as_written as a list: each spelling must be indexed, not the list's repr."""
    from gtra import abbreviations as AB
    recs = [{"oa_id": "W9", "ticks": {"taxa": [{"name": "Amblyomma testudinarium", "as_written": ["AT", "A. testudinarium"]}]},
             "pathogens": [], "other_organisms": []}]
    by = AB.papers_written(recs)
    assert by[("tick_taxa", "AT")] == ["W9"] and ("tick_taxa", "A. testudinarium") in by
    assert not any("[" in k[1] for k in by)
