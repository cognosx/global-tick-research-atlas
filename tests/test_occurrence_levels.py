"""A written name must never be reported at a finer level than it supports."""
import pandas as pd

from gtra import fulltext_occurrence as O
from gtra.taxa_lexicon import level_from_name, too_specific


def test_level_from_name():
    assert level_from_name("Hyalomma spp.") == "genus"
    assert level_from_name("Ixodes ricinus") == "species"
    assert level_from_name("Ixodidae") == "family"
    assert level_from_name("ticks") == "unspecified"
    assert level_from_name("Rhipicephalus sanguineus sensu lato") == "complex"
    assert level_from_name("Coxiella-like endosymbiont") == "unspecified"
    assert level_from_name("Awat tick nairovirus") == "species"
    assert level_from_name("tick-borne viruses") == "unspecified"
    assert too_specific("Hyalomma spp.", "species") and not too_specific("Ixodes ricinus", "species")


def test_level_audit_and_fix():
    d = pd.DataFrame({"oa_id": ["W1", "W2", "W3"], "scientificName": ["Hyalomma spp.", "Ixodes ricinus", "Ixodidae"],
                      "species": ["Hyalomma spp.", "Ixodes ricinus", "Ixodidae"],
                      "level": ["species", "species", "species"], "name_method": ["llm", "ncbi", "llm"]})
    out, rep = O.level_audit(d, fix=True)
    assert out.level.tolist() == ["genus", "species", "family"]
    assert out.name_method.tolist() == ["llm:level_lowered", "ncbi", "llm:level_lowered"]
    assert rep.records.sum() == 2


def test_family_endings_only_on_the_first_word():
    """"-inae" / "-idae" are ordinary species epithets: Amblyomma argentinae is a species, Ixodidae is a family."""
    for n in ("Amblyomma argentinae", "Ixodes martinae", "Haemaphysalis collinae"):
        assert level_from_name(n) == "species", n
    for n in ("Ixodidae", "Ixodidae ticks", "Argasidae", "Acari", "Ixodida"):
        assert level_from_name(n) == "family", n
