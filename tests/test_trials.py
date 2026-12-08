import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import trials as TR


def test_find_ids():
    t = ("Registered at ClinicalTrials.gov (NCT 01234567), ISRCTN12345678, EudraCT 2015-001234-56, PACTR201901234567890 "
         "and ChiCTR2000029308; CTRI/2019/03/018000; DRKS00012345; IRCT20190101042345N1. Ticks NCT were 12.")
    ids = dict((v, k) for k, v in TR.find_ids(t))
    assert ids["NCT01234567"] == "NCT" and ids["2015-001234-56"] == "EudraCT" and "PACTR201901234567890" in ids
    assert {"ISRCTN12345678", "CHICTR2000029308", "CTRI/2019/03/018000", "DRKS00012345"} <= set(ids)


def test_search_flatten_link():
    st = {"protocolSection": {"identificationModule": {"nctId": "NCT00000001", "briefTitle": "TBE vaccine in children"},
                              "statusModule": {"overallStatus": "COMPLETED", "startDateStruct": {"date": "2010-02"}},
                              "sponsorCollaboratorsModule": {"leadSponsor": {"name": "Pfizer", "class": "INDUSTRY"}},
                              "conditionsModule": {"conditions": ["Encephalitis, Tick-borne"]},
                              "designModule": {"studyType": "INTERVENTIONAL", "phases": ["PHASE3"]},
                              "contactsLocationsModule": {"locations": [{"country": "Germany"}, {"country": "Austria"}]},
                              "referencesModule": {"references": [{"pmid": "111", "type": "RESULT"}, {"pmid": "222", "type": "BACKGROUND"}]}},
          "hasResults": True}
    pages = iter([{"studies": [st], "nextPageToken": "x"}, {"studies": []}])
    found = TR.search(lambda u, p: next(pages), ["tick-borne encephalitis"])
    row = TR.flatten(found["NCT00000001"])
    assert row["site_countries"] == "AUT|DEU" and row["result_pmids"] == "111" and TR.disease_of(row) == "TBE"
    t = pd.DataFrame([row])
    L = TR.link(t, TR.ids_in_papers({"W5": "trial NCT00000001"}), {"111": "W1", "222": "W2"})
    assert set(zip(L.oa_id, L.how)) == {("W5", "paper_writes_id"), ("W1", "trial_cites_result"), ("W2", "trial_cites_reference")}


def test_by_ids_details():
    st = {"protocolSection": {"identificationModule": {"nctId": "NCT00000002", "briefTitle": "x"},
                              "statusModule": {"startDateStruct": {"date": "2005"}}}}
    got = TR.by_ids(lambda u, p: {"studies": [st]} if "NCT00000002" in p["filter.ids"] else {}, ["NCT00000002", "bad"])
    T = pd.DataFrame([TR.flatten(e) for e in got.values()]); T["disease"] = "other"; T["tick_borne"] = True
    PI = TR.ids_in_papers({"W1": "NCT00000002 and ISRCTN12345678"})
    L = TR.link(T, PI, {})
    D = TR.paper_details(L, T, pd.DataFrame({"oa_id": ["W1"], "oa_title": ["p"], "oa_year": [2010]}))
    assert D.iloc[0].trial_title == "x" and D.iloc[0].paper_minus_trial_start == 5
    S = TR.per_paper_summary(D, PI)
    assert S.iloc[0].nct_ids == "NCT00000002" and S.iloc[0].other_registry_ids == "ISRCTN12345678"
