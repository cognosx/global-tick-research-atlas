"""A code means what the paper that defined it says: curated entries can be scoped to their papers."""
import pandas as pd

from gtra import taxa_lexicon as TX

LEX_COLS = ["key", "name", "taxid", "facet", "cls", "rank", "level", "accepted", "display", "genus", "host_group"]


def _resolver(add):
    return TX.Resolver(pd.DataFrame(columns=LEX_COLS), additions=pd.DataFrame(add))


def test_needs_paper_scope():
    for t in ("AT", "BAL", "AMP", "SP1", "CA4", "myc1", "G021", "H39", "XYHT19", "Is", "HL", "R.", "strain B31"):
        assert TX.needs_paper_scope(t), t
    for t in ("Amblyomma testudinarium", "Hyalomma", "Borrelia burgdorferi", "Awat tick nairovirus", "Ixodidae"):
        assert not TX.needs_paper_scope(t), t


def test_scoped_entry_applies_only_in_its_papers():
    add = [{"term": "AT", "facet": "tick_taxa", "name": "Amblyomma testudinarium", "level": "species", "kind": "",
            "taxid": "", "accepted_name": "", "papers": "W1 W2", "note": "defined in the paper"},
           {"term": "HL", "facet": "tick_taxa", "name": "Haemaphysalis longicornis", "level": "species", "kind": "",
            "taxid": "", "accepted_name": "", "papers": "", "note": "global"}]
    r = _resolver(add)
    assert [m["name"] for m in r.for_paper("W1").resolve_name("AT") if m["name"]] == ["Amblyomma testudinarium"]
    assert [m["name"] for m in r.for_paper("W9").resolve_name("AT") if m["name"]] == []      # another paper: no match
    assert [m["name"] for m in r.for_paper("").resolve_name("AT") if m["name"]] == []        # no paper set: no match
    assert [m["name"] for m in r.for_paper("W9").resolve_name("HL") if m["name"]] == ["Haemaphysalis longicornis"]
    assert [m["name"] for m in r.resolve_name("AT", paper="W2") if m["name"]] == ["Amblyomma testudinarium"]


def test_same_code_two_meanings():
    add = [{"term": "SP1", "facet": "pathogens", "name": "Babesia sp.", "level": "genus", "kind": "", "taxid": "",
            "accepted_name": "", "papers": "W1", "note": ""},
           {"term": "SP1", "facet": "hosts", "name": "Spermophilus", "level": "genus", "kind": "", "taxid": "",
            "accepted_name": "", "papers": "W2", "note": ""}]
    r = _resolver(add)
    assert [m["name"] for m in r.for_paper("W1").resolve_name("SP1") if m["name"]] == ["Babesia sp."]
    assert [m["name"] for m in r.for_paper("W2").resolve_name("SP1") if m["name"]] == ["Spermophilus"]


def test_unscoped_codes_are_reported():
    add = pd.DataFrame([{"term": "AT", "facet": "tick_taxa", "name": "Amblyomma testudinarium", "papers": "W1", "note": ""},
                        {"term": "KURV", "facet": "pathogens", "name": "Kuriyama virus", "papers": "", "note": ""},
                        {"term": "Hyalomma marginatum", "facet": "tick_taxa", "name": "Hyalomma marginatum",
                         "papers": "", "note": ""}])
    loose = TX.unscoped_codes(add)
    assert loose.term.tolist() == ["KURV"]
