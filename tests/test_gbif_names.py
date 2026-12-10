import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import entities as E


def _g(q, name, rank="SPECIES", status="ACCEPTED", mt="EXACT", conf=99, kingdom="Animalia", phylum="Arthropoda",
       order="Ixodida", genus="", canonical=None):
    return {"query": q, "gbif_key": "123", "gbif_name": name, "canonical": canonical or q, "rank": rank.lower(),
            "status": status, "match_type": mt, "confidence": conf, "kingdom": kingdom, "phylum": phylum, "class": "",
            "order": order, "family": "", "genus": genus or name.split()[0]}


def test_facet_and_exact():
    assert E._facet_from_gbif(_g("Dermacentor tamokensis", "Dermacentor tamokensis")) == "tick_taxa"
    th = _g("Theileria lestoquardi", "Theileria lestoquardi", kingdom="Animalia", phylum="", order="")
    assert E._facet_from_gbif(th) == "pathogens"                     # homonym: forced to pathogens
    assert E._facet_from_gbif(_g("Capra hircus", "Capra hircus", phylum="Chordata", order="Artiodactyla")) == "hosts"
    amb = _g("Foo bar", "Foo bar", kingdom="", phylum="", order="")
    assert E._facet_from_gbif(amb) == "" and not E.gbif_exact(amb, "Foo bar")
    assert not E.gbif_exact(_g("Ixodes mashpiensis", "Ixodes", rank="GENUS", mt="HIGHERRANK", canonical="Ixodes"), "Ixodes mashpiensis")
    syn = _g("Boophilus microplus", "Rhipicephalus microplus", status="SYNONYM", canonical="Boophilus microplus")
    assert E.gbif_exact(syn, "Boophilus microplus")


def test_queue_and_llm_with_gbif():
    unres = pd.DataFrame({"facet": ["tick_taxa", "tick_taxa", "hosts"], "found_as": ["D. tamokensis x", "Ixodes mashpiensis", "goat"],
                          "cleaned": ["Dermacentor tamokensis", "Ixodes mashpiensis", "Capra hircus"], "need": "name", "known_as": ""})
    ncbi = pd.DataFrame({"query": unres.cleaned, "n_hits": 0, "taxid": "", "sci_name": "", "rank": "", "division": "",
                         "common": "", "alternatives": ""})
    gb = pd.DataFrame([_g("Dermacentor tamokensis", "Dermacentor tamokensis"),
                       _g("Ixodes mashpiensis", "Ixodes", rank="GENUS", mt="HIGHERRANK", canonical="Ixodes"),
                       _g("Capra hircus", "Capra hircus", phylum="Chordata", order="Artiodactyla")])
    q = E.curation_queue(unres, ncbi, gb).set_index("cleaned")
    assert q.loc["Dermacentor tamokensis", "auto_accept"] and q.loc["Dermacentor tamokensis", "source"] == "gbif"
    assert not q.loc["Ixodes mashpiensis", "auto_accept"] and q.loc["Ixodes mashpiensis", "source"] == "none"
    assert q.loc["Capra hircus", "gbif_key"] == "123"
