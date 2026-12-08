import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import fulltext_facts as X
from gtra import metadata_profile as M


def test_journal_kind_and_regional():
    assert M.journal_kind("Ticks and Tick-borne Diseases") == "parasitology_entomology"
    assert M.journal_kind("Veterinary Parasitology") == "veterinary"
    assert M.journal_kind("PLOS ONE") == "multidisciplinary"
    assert M.regional_journal("African Journal of Microbiology Research") and M.regional_journal("Revista Brasileira de Parasitologia")
    assert not M.regional_journal("Parasites & Vectors")


def test_profile_access_citations():
    w = pd.DataFrame({"oa_id": ["W1", "W2", "W3"], "oa_year": [2020, 2021, 2022],
                      "oa_oa_status": ["gold", "gold", None], "oa_source_in_doaj": [True, True, False],
                      "oa_apc_list_usd": [None, 2000, None], "oa_journal": ["Revista X", "Parasites & Vectors", "Y"],
                      "oa_language": ["pt", "en", "en"], "oa_cited_by_count": [1, 30, 0],
                      "oa_referenced_works": [[], ["https://openalex.org/W1"], ["W1", "W2", "W9"]]})
    p = M.profile(w)
    assert list(p.oa_route) == ["diamond", "gold", "closed"] and p.non_english[0]
    c = M.internal_citations(w, {"W1": "BRA", "W2": "USA", "W3": "USA"})
    assert c.citations.sum() == 3 and set(c.citing) == {"USA"}


def test_tested_absent_and_rules():
    prev = pd.DataFrame({"oa_id": ["W1", "W1"], "pathogen": ["CCHFV", "Rickettsia"], "tested_organism": ["H. marginatum"] * 2,
                         "country": ["ESP", "ESP"], "n_tested": [120, 120], "n_positive": [0, 4], "setting": ["field", "field"]})
    a = M.tested_absent(prev)
    assert len(a) == 1 and a.pathogen[0] == "CCHFV"
    assert X.permits("Ticks were collected under research permit No. 123; samples were exported under the Nagoya Protocol.") == \
        ["export_import", "field_permit"]
    assert X.data_links("Code is at https://github.com/x/y and data on Zenodo.") == ["github", "zenodo"]
    assert X.figure_kinds(["Map of the study area", "Maximum likelihood tree of gltA sequences"]) == ["map", "phylogeny"]
