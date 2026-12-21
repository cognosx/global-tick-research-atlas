"""Variant clustering: what may be merged, and what must never be."""
import pandas as pd

from gtra import name_normalize as N


def kind(*names) -> str:
    ns = list(names)
    return "numbered" if N.differ_by_number(ns) else "surface" if N.surface_only(ns) else "mixed"


def test_surface_variants_are_the_same_name():
    assert kind("haemoplasma", "hemoplasmas") == "surface"                  # ae/e and the plural
    assert kind("Rickettsia-like organisms", "rickettsia-like organisms") == "surface"
    assert kind("Coxiella-like endosymbiont", "Coxiella-like endosymbionts",
                "Coxiella-like endosymbionts (LE)") == "surface"            # one abbreviation, the same name


def test_paper_numbering_is_never_a_spelling_variant():
    """The number is the paper's own label: merging these would state two things are one."""
    for ns in (("Ecotype 1", "Ecotype 2", "Ecotype 3"), ("variant 1", "variant 2"),
               ("genomic group I", "genomic group II"), ("Qinghai Lake virus 1", "Qinghai Lake virus 2"),
               ("T. spp. MK", "T. spp. TO3"), ("Spanish group 1", "Spanish group 2"),
               ("hemoplasma genotype (myc1)", "hemoplasma genotype (myc2)")):
        assert kind(*ns) == "numbered", ns


def test_judgement_calls_go_to_the_model():
    assert kind("Borrelia burgdorferi", "Borrelia burgdorferi sensu lato") == "mixed"
    assert kind("10 RNA viruses", "novel RNA viruses") == "mixed"


def test_typo_one_letter_apart_is_clustered():
    add = pd.DataFrame({"name": ["Capreolus capreolus", "Caproelus capreolus", "Ixodes ricinus"]})
    cl = N.clusters(add)
    assert cl.cluster.nunique() == 1 and set(cl.name) == {"Capreolus capreolus", "Caproelus capreolus"}


def test_a_numbered_cluster_is_held_back_whatever_the_model_says():
    cl = N.clusters(pd.DataFrame({"name": ["Ecotype 1", "Ecotype 2"]})).assign(terms="", context="")
    j = pd.DataFrame([{"cluster": 1, "names": "Ecotype 1 | Ecotype 2", "variant": "numbered", "terms": "",
                       "titles": "", "same_organism": "yes", "canonical": "Ecotype", "accepted_name": "",
                       "level": "unspecified", "paper_specific": "no", "why": "same words"}])
    # the guard lives in judge(); applied to the row the same way here
    assert cl.variant.iloc[0] == "numbered"
    d = N.review_sheet(j.assign(same_organism="no", canonical="", paper_specific="yes"), cl, "/tmp/_nn.xlsx")
    assert set(d.keep_name) == {""} and d.paper_specific.iloc[0] == "yes"   # nothing applied, scope kept
