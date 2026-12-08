"""
Clinical trials on ticks and tick-borne diseases: registry numbers in the papers, trials registered in
ClinicalTrials.gov (API v2, free, no key), and the links between the two. No LLM.

    find_ids(text)                 registry numbers written in a text: NCT, ISRCTN, EudraCT / EU CT, PACTR, ChiCTR,
                                   CTRI, IRCT, ACTRN, DRKS, UMIN, jRCT, CRIS (KCT), TCTR, NTR, SLCTR, RBR (Brazil), RPCEC
    ids_in_papers(texts)           one row per paper x registry number
    search(fetch, conditions)      ClinicalTrials.gov studies for each condition query (cached by the caller)
    flatten(study)                 one row per trial: title, status, type, phases, start / completion year,
                                   sponsor and its class (industry / NIH / other), sponsor country (when a location
                                   of the sponsor is known: not in the API, left empty), countries of the sites,
                                   enrolment, conditions, interventions, has results, PMIDs of references
    link(trials, ids_in_papers, pmid_to_oa)
                                   trial <-> corpus paper: the paper writes the NCT number, or the trial record cites
                                   the paper's PMID (results / background references)
Conditions queried (CONDITIONS) cover human tick-borne diseases and tick bites; veterinary trials are not in these
registries (they are in the control facts of notebook 13).
"""
from __future__ import annotations

import re

import pandas as pd

from . import screen_llm as G

REGISTRIES = {
    "NCT": r"\bNCT\s?\d{8}\b", "ISRCTN": r"\bISRCTN\s?\d{8}\b",
    "EudraCT": r"\b(?:EudraCT[\s:#No.]*)?(?:19|20)\d\d-\d{6}-\d{2}\b", "EU_CT": r"\b20\d\d-5\d{5}-\d{2}-\d{2}\b",
    "PACTR": r"\bPACTR\s?\d{15}\b", "ChiCTR": r"\bChiCTR[-\s]?(?:[A-Z]{2,4}-?)?\d{6,10}\b",
    "CTRI": r"\bCTRI/\d{4}/\d{2,3}/\d{6}\b", "IRCT": r"\bIRCT\s?\d{10,16}N?\d*\b",
    "ACTRN": r"\bACTRN\s?\d{14}\b", "DRKS": r"\bDRKS\s?\d{8}\b", "UMIN": r"\bUMIN\s?\d{9}\b",
    "jRCT": r"\bjRCT[a-z]?\d{9,10}\b", "CRIS": r"\bKCT\d{7}\b", "TCTR": r"\bTCTR\d{11}\b", "NTR": r"\bNTR\s?\d{3,5}\b(?=.{0,40}(?:trial|regist))",
    "SLCTR": r"\bSLCTR/\d{4}/\d{3}\b", "ReBEC": r"\bRBR-\w{6,8}\b", "RPCEC": r"\bRPCEC\d{8}\b",
}
_REG_RX = {k: re.compile(v, re.I if k not in ("jRCT", "ReBEC") else 0) for k, v in REGISTRIES.items()}

CONDITIONS = ["Lyme disease", "Borreliosis", "tick-borne encephalitis", "Crimean-Congo hemorrhagic fever",
              "Babesiosis", "Anaplasmosis", "Ehrlichiosis", "Rocky Mountain spotted fever", "spotted fever rickettsiosis",
              "African tick bite fever", "Mediterranean spotted fever", "severe fever with thrombocytopenia syndrome",
              "Powassan", "Kyasanur forest disease", "tick-borne relapsing fever", "Borrelia miyamotoi", "Q fever",
              "Tularemia", "alpha-gal syndrome", "tick bite", "tick paralysis", "Colorado tick fever", "Omsk hemorrhagic fever",
              "Alkhurma", "Heartland virus", "Bourbon virus"]
FIELDS = ("NCTId,BriefTitle,OfficialTitle,OverallStatus,StudyType,Phase,StartDate,CompletionDate,LeadSponsorName,"
          "LeadSponsorClass,CollaboratorName,LocationCountry,EnrollmentCount,Condition,InterventionName,InterventionType,"
          "HasResults,ReferencePMID,ReferenceType,SecondaryId")


def find_ids(text: str) -> list[tuple[str, str]]:
    t = G.S(text)
    out = []
    for k, rx in _REG_RX.items():
        for m in rx.finditer(t):
            v = re.sub(r"\s+", "", m.group(0))
            if k == "EudraCT":
                v = re.sub(r"(?i)^eudract[:#No.]*", "", v)
            out.append((k, v.upper() if k not in ("jRCT", "ReBEC") else v))
    return sorted(set(out))


def ids_in_papers(texts: dict) -> pd.DataFrame:
    rows = [{"oa_id": w, "registry": k, "trial_id": v} for w, t in texts.items() for k, v in find_ids(t)]
    return pd.DataFrame(rows, columns=["oa_id", "registry", "trial_id"]).drop_duplicates()


def search(fetch, conditions=CONDITIONS, page_size: int = 1000) -> dict[str, dict]:
    """fetch(url, params) -> dict. Returns nctId -> study (raw JSON) with the conditions that found it."""
    out: dict[str, dict] = {}
    for q in conditions:
        token = None
        while True:
            p = {"query.cond": q, "pageSize": page_size, "fields": FIELDS, "format": "json"}
            if token:
                p["pageToken"] = token
            r = fetch("https://clinicaltrials.gov/api/v2/studies", p) or {}
            for s in r.get("studies", []):
                nid = ((s.get("protocolSection") or {}).get("identificationModule") or {}).get("nctId")
                if nid:
                    out.setdefault(nid, {"study": s, "queries": []})["queries"].append(q)
            token = r.get("nextPageToken")
            if not token:
                break
    return out


def _year(d) -> int | None:
    m = re.match(r"(\d{4})", G.S(d))
    return int(m.group(1)) if m else None


def flatten(entry: dict) -> dict:
    from . import equity as Q
    s = entry.get("study", entry)
    ps = s.get("protocolSection") or {}
    idm, st, sp = ps.get("identificationModule") or {}, ps.get("statusModule") or {}, ps.get("sponsorCollaboratorsModule") or {}
    dm, cm = ps.get("designModule") or {}, ps.get("conditionsModule") or {}
    am, lm, rm = ps.get("armsInterventionsModule") or {}, ps.get("contactsLocationsModule") or {}, ps.get("referencesModule") or {}
    def iso(c):
        c = re.sub(r"\s*\(.*?\)", "", G.S(c)).strip()           # "Turkey (Türkiye)" -> "Turkey"
        return Q._names().get(c.lower()) or Q.to_iso3(c) or ""
    countries = sorted({iso(l.get("country")) for l in lm.get("locations") or [] if l.get("country")} - {""})
    refs = rm.get("references") or []
    return {"nct_id": idm.get("nctId"), "title": G.S(idm.get("briefTitle")), "status": G.S(st.get("overallStatus")).lower(),
            "study_type": G.S(dm.get("studyType")).lower(), "phases": "; ".join(dm.get("phases") or []),
            "start_year": _year((st.get("startDateStruct") or {}).get("date")),
            "completion_year": _year((st.get("completionDateStruct") or {}).get("date")),
            "sponsor": G.S((sp.get("leadSponsor") or {}).get("name")),
            "sponsor_class": G.S((sp.get("leadSponsor") or {}).get("class")).lower(),
            "collaborators": "; ".join(G.S(c.get("name")) for c in sp.get("collaborators") or []),
            "site_countries": "|".join(countries), "n_site_countries": len(countries),
            "enrollment": (dm.get("enrollmentInfo") or {}).get("count"),
            "conditions": "; ".join(cm.get("conditions") or []),
            "interventions": "; ".join(G.S(i.get("name")) for i in am.get("interventions") or []),
            "intervention_types": "; ".join(sorted({G.S(i.get("type")).lower() for i in am.get("interventions") or []} - {""})),
            "has_results": bool(s.get("hasResults")),
            "ref_pmids": " ".join(G.S(r.get("pmid")) for r in refs if r.get("pmid")),
            "result_pmids": " ".join(G.S(r.get("pmid")) for r in refs if r.get("pmid") and G.S(r.get("type")).upper() == "RESULT"),
            "secondary_ids": "; ".join(G.S(x.get("id")) for x in (idm.get("secondaryIdInfos") or [])),
            "queries": "; ".join(entry.get("queries", []))}


PARTLY_TICK_BORNE = {"Q fever", "Tularemia"}          # mostly not transmitted by ticks: report apart


def disease_of(row) -> str:
    """One label per trial from its conditions and the query that found it."""
    t = (G.S(row.get("conditions")) + " " + G.S(row.get("queries")) + " " + G.S(row.get("title"))).lower()
    for k, rx in (("TBE", r"tick[- ]borne encephalitis|\btbe\b|fsme|encepur"), ("Lyme", r"lyme|borrelios|burgdorferi|erythema migrans"),
                  ("CCHF", r"crimean|cchf"), ("SFTS", r"sfts|severe fever with thrombocytopenia|dabie"),
                  ("Babesiosis", r"babesi"), ("Anaplasmosis / ehrlichiosis", r"anaplasm|ehrlich"),
                  ("Rickettsioses", r"rickett|spotted fever|tick bite fever|typhus"), ("Q fever", r"q fever|coxiella"),
                  ("Tularemia", r"tularem"), ("Alpha-gal", r"alpha-gal|galactose-alpha|α-gal|red meat allergy"),
                  ("Tick bite", r"tick bite|tick paralysis"), ("Other tick-borne viruses", r"powassan|kyasanur|omsk|alkhurma|heartland|bourbon|colorado tick")):
        if re.search(rx, t):
            return k
    return "other"


def link(trials: pd.DataFrame, paper_ids: pd.DataFrame, pmid_to_oa: dict) -> pd.DataFrame:
    """Rows (nct_id, oa_id, how): 'paper_writes_id' (the paper names the NCT number), 'trial_cites_result' /
    'trial_cites_reference' (the registry record lists the paper's PMID)."""
    rows = []
    known = set(trials.nct_id)
    for r in paper_ids[paper_ids.registry.eq("NCT")].itertuples(index=False):
        rows.append({"nct_id": r.trial_id, "oa_id": r.oa_id, "how": "paper_writes_id", "in_search": r.trial_id in known})
    for r in trials.itertuples(index=False):
        res = set(G.S(r.result_pmids).split())
        for p in G.S(r.ref_pmids).split():
            w = pmid_to_oa.get(p)
            if w:
                rows.append({"nct_id": r.nct_id, "oa_id": w, "how": "trial_cites_result" if p in res else "trial_cites_reference",
                             "in_search": True})
    return pd.DataFrame(rows, columns=["nct_id", "oa_id", "how", "in_search"]).drop_duplicates(["nct_id", "oa_id", "how"])


def by_ids(fetch, ids, chunk: int = 100) -> dict[str, dict]:
    """ClinicalTrials.gov records for NCT numbers (e.g. those written in papers but not found by the condition search)."""
    out: dict[str, dict] = {}
    ids = sorted({i for i in ids if re.fullmatch(r"NCT\d{8}", G.S(i))})
    for k in range(0, len(ids), chunk):
        part = ids[k:k + chunk]
        r = fetch("https://clinicaltrials.gov/api/v2/studies",
                  {"filter.ids": ",".join(part), "pageSize": chunk, "fields": FIELDS, "format": "json"}) or {}
        for s in r.get("studies", []):
            nid = ((s.get("protocolSection") or {}).get("identificationModule") or {}).get("nctId")
            if nid:
                out[nid] = {"study": s, "queries": ["cited_in_paper"]}
    return out


DETAIL_COLS = ["nct_id", "title", "status", "study_type", "phases", "start_year", "completion_year", "sponsor",
               "sponsor_class", "site_countries", "enrollment", "conditions", "interventions", "has_results", "disease",
               "tick_borne"]


def paper_details(links: pd.DataFrame, trials: pd.DataFrame, papers: pd.DataFrame) -> pd.DataFrame:
    """One row per paper x trial with the trial's details and the paper's title / year / DOI. Registry numbers
    other than NCT (no open API) keep the number only."""
    t = trials[[c for c in DETAIL_COLS if c in trials]].rename(columns={"title": "trial_title"})
    d = links.merge(t, on="nct_id", how="left").merge(papers, on="oa_id", how="left")
    if "start_year" in d and "oa_year" in d:
        d["paper_minus_trial_start"] = d.oa_year - d.start_year
    return d


def per_paper_summary(details: pd.DataFrame, other_ids: pd.DataFrame) -> pd.DataFrame:
    """One row per paper: NCT trials linked (ids, how), and other registry numbers written in the paper."""
    a = details.groupby("oa_id").agg(n_trials=("nct_id", "nunique"), nct_ids=("nct_id", lambda s: " ".join(sorted(set(s)))),
                                     how=("how", lambda s: "; ".join(sorted(set(s)))))
    o = other_ids[other_ids.registry.ne("NCT")].groupby("oa_id").trial_id.agg(lambda s: " ".join(sorted(set(s)))).rename("other_registry_ids")
    return a.join(o, how="outer").reset_index()
