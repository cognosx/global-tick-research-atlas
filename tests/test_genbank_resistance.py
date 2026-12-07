import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import genbank as GB
from gtra import resistance as RS


def test_ranges_and_roles():
    r = GB.find("Sequences obtained in this study were deposited in GenBank under accession numbers MN123456-MN123459 "
                "and OP244856–61.", "results")
    assert [x["accession"] for x in r] == ["MN123456", "MN123457", "MN123458", "MN123459",
                                           "OP244856", "OP244857", "OP244858", "OP244859", "OP244860", "OP244861"]
    assert {x["role"] for x in r} == {"own"}
    r = GB.find("Reference sequences were retrieved from GenBank: A. ovis (KJ410285) and A. marginale (AF304139).", "methods")
    assert {x["role"] for x in r} == {"cited"} and len(r) == 2


def test_no_cue_no_funding_no_grants():
    assert GB.find("The sample AB123456 was stored at -20 C.", "methods") == []
    assert GB.find("Supported by NIMH grant R01MH121148 and GenBank MH121148.", "funding") == []
    assert GB.find("Funded by R01AI123456 (accession of the grant).", "methods") == []


def test_data_availability_and_projects():
    r = GB.find("All raw read files are available from the NCBI SRA (BioProject PRJNA494526).", "data_availability")
    assert r[0]["kind"] == "bioproject" and r[0]["role"] == "own"


def test_table_rows():
    tsv = "Species\tLocality\tAccession\tReference\nI. ricinus\tFrance\tMN100001\tThis study\n" \
          "I. ricinus\tSpain\tKY000001\tSmith et al. (2015)"
    r = {x["accession"]: x["role"] for x in GB.find_in_table("Sequences used in the phylogeny", tsv)}
    assert r == {"MN100001": "own", "KY000001": "cited"}


def test_ncbi_and_annotate(tmp_path):
    def fetch(url, params):
        if "esummary" in url:
            return {"result": {"uids": ["1"], "1": {"caption": "MN123456", "organism": "Ixodes ricinus", "taxid": 34613,
                                                     "createdate": "2019/07/07", "subtype": "country|host",
                                                     "subname": "France: Lyon|Capreolus capreolus"}}}
        return ("<TaxaSet><Taxon><TaxId>34613</TaxId><ScientificName>Ixodes ricinus</ScientificName>"
                "<Lineage>cellular organisms; Eukaryota; Metazoa; Arthropoda; Arachnida; Acari; Parasitiformes; "
                "Ixodida; Ixodidae; Ixodes</Lineage><LineageEx><Taxon><TaxId>1</TaxId></Taxon></LineageEx>"
                "<Rank>species</Rank></Taxon></TaxaSet>")
    n = GB.Ncbi(tmp_path / "c.json", fetch)
    n.nucleotides(["MN123456", "XX000001"])
    n.taxa(["34613"])
    rows = pd.DataFrame([{"oa_id": "W1", "accession": "MN123456", "kind": "nucleotide", "role": "unclear",
                          "section": "results", "cue": "", "range": ""}])
    a = GB.settle_roles(GB.annotate(rows, n), {"W1": 2020})
    assert a.group[0] == "tick" and a.genbank_country[0] == "FRA" and a.role_final[0] == "own_likely"
    assert n.data["nuc"]["XX000001"] == {}
    pp = GB.per_paper(a, {"W1": "FRA"})
    assert pp.country_check[0] == "match" and pp.n_own[0] == 1


def test_resistance():
    assert RS.acaricide_classes("Amitraz+clorpirifós") == ["organophosphate", "formamidine"]
    assert RS.tick_name("R.(B.)microplus") == "Rhipicephalus microplus"
    assert RS.status("resistance_ratio", 10.3) == "moderate" and RS.status("resistance_ratio", 1.2) == "susceptible"
    assert RS.status("efficacy_pct", 49, "acaricide_bioassay", "", ["formamidine"]) == "reduced_efficacy"
    assert RS.status("efficacy_pct", 49, "botanical", "", []) == ""
    c = pd.DataFrame([{"oa_id": "W1", "kind": "acaricide_bioassay", "agent": "cypermethrin", "tick": "B. microplus",
                       "place": "Atibaia, Brazil", "metric": "resistance_ratio", "value": 28.8, "mutation": ""}])
    m = RS.resistance_map(RS.results(c, pd.DataFrame({"oa_id": ["W1"], "year": [2020], "study_countries": ["BRA"]})))
    assert m.loc[0, "country"] == "BRA" and m.loc[0, "tick"] == "Rhipicephalus microplus" and m.loc[0, "max_rr"] == 28.8


def test_georgia_usa():
    assert RS.countries_in("Boehringer Ingelheim Animal Health Inc., Athens, Georgia, USA") == "USA"
    assert RS.countries_in("Tbilisi, Georgia") == "GEO"


def test_not_nucleotide_ids_and_refseq():
    r = GB.find("Reads are in GenBank BioSample SAMN12345678; RefSeq NC_002971 and NC002974; UniProt P01971.", "methods")
    k = {x["accession"]: x["kind"] for x in r}
    assert k.get("NC_002971") == "refseq" and k.get("NC_002974") == "refseq"
    assert "SAMN12345678" not in k or k["SAMN12345678"] == "biosample"
    assert "P01971" not in k


def test_deposited_by_others_and_blast_tables():
    r = GB.find("The sequence JN211118 deposited by Barta et al. clusters here.", "discussion")
    assert r[0]["role"] == "cited"
    tsv = "Strain (accession no.)\tHost\tSimilarity (%)\nMN100001\tRat\t99"
    assert GB.find_in_table("Novel genogroups based on a BLAST analysis", tsv)[0]["role"] == "cited"


def test_settle_blocks_and_late_deposits():
    rows = pd.DataFrame([
        {"oa_id": "W1", "accession": "MN100001", "kind": "nucleotide", "role": "own", "section": "methods", "create_year": 2019, "genbank_country": "FRA"},
        {"oa_id": "W1", "accession": "MN100050", "kind": "nucleotide", "role": "unclear", "section": "table", "create_year": 2019, "genbank_country": "FRA"},
        {"oa_id": "W1", "accession": "KX900000", "kind": "nucleotide", "role": "unclear", "section": "table", "create_year": 2019, "genbank_country": "CHN"},
        {"oa_id": "W2", "accession": "JX441089", "kind": "nucleotide", "role": "own", "section": "methods", "create_year": 2012, "genbank_country": ""},
    ])
    t = GB.settle_roles(rows, {"W1": 2020, "W2": 2017}, {"W1": "FRA"}).set_index("accession").role_final
    assert t["MN100050"] == "own_likely" and t["KX900000"] == "unclear" and t["JX441089"] == "own"
