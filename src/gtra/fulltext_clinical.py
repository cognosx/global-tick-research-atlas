"""
Clinical case reports and case series of tick-borne diseases (people and animals): who, where, which tick, which
pathogen, how it was diagnosed, how it was treated and how it ended. One record per patient (or per group of
patients when a series reports them together).

    is_case_report(title, abstract, sections)   selection: a case_report section, or "case report", "a case of",
                                                "case series", "a NN-year-old" in the title or abstract
    clinical_text(sections)                     case_report + methods + results + discussion, trimmed
    CLIN_PROMPT, message_clinical, validate_clinical, CLIN_VERSION
    table(answers, sample)                      one row per case
    public(t)                                   aggregate-friendly: no evidence text, age as a 10-year band, no
                                                place below the region
    summary(t)
Privacy: case reports describe real patients. Public files keep species, age band, sex, country, tick, pathogen,
diagnosis, treatment class and outcome only.
"""
from __future__ import annotations

import re

import pandas as pd

from . import screen_llm as G
from . import fulltext_facts as X
from . import fulltext_claims as C

CLIN_VERSION = "gtra-clinical-ft-pilot-v4"   # v4: n_died per record, home_country (imported cases) instead of travel_from
# v3: not a case = tick specimen notes, non-tick diseases, lab isolates
# v2: condition (infection, tick attachment, paralysis, alpha-gal...), design
PATIENTS = ["human", "dog", "cat", "horse", "cattle", "sheep_goat", "pig", "camel", "wildlife", "other_animal"]
OUTCOMES = ["recovered", "recovered_with_sequelae", "chronic_or_relapse", "died", "euthanised", "unknown"]
DIAGNOSIS = ["pcr", "sequencing", "serology", "blood_smear", "culture", "histology", "antigen_test",
             "clinical_only", "tick_identification", "other"]
TREATMENT = ["doxycycline", "other_tetracycline", "beta_lactam", "macrolide", "chloramphenicol_rifampicin",
             "antiprotozoal", "antiviral", "supportive_only", "tick_removal_only", "surgery", "none", "other"]
CONDITIONS = ["infection", "tick_attachment_or_bite_reaction", "tick_paralysis", "alpha_gal_allergy", "other_allergy",
              "ectoparasite_infestation", "other"]
DESIGNS = ["single_case", "case_series", "clinical_survey"]
EXPOSURE = ["travel", "occupation", "outdoor_leisure", "residence_rural", "animal_contact", "other", "not_stated"]

_CASE_RX = re.compile(r"\bcase reports?\b|\b(?:a|an|the first|two|three|four|five) (?:fatal |unusual |rare |"
                      r"imported |autochthonous |human |canine |feline |equine )?cases? of\b|\bcase series\b|"
                      r"\b\d{1,3}[- ](?:year|month|week)s?[- ]old\b|\breport of (?:a|two|three) (?:patients?|cases?)\b",
                      re.I)
TEXT_SECTIONS = ("case_report", "methods", "results", "results_discussion", "discussion")
MAX_CHARS = 14_000


def is_case_report(title: str, abstract: str = "", canonicals=()) -> bool:
    return "case_report" in set(canonicals or ()) or bool(_CASE_RX.search(f"{G.S(title)} {G.S(abstract)[:1500]}"))


def clinical_text(sections: pd.DataFrame) -> pd.Series:
    """work_id -> '## case_report\\n...' text of the sections a clinical answer needs, case report first, trimmed."""
    s = sections[sections.canonical.isin(TEXT_SECTIONS)].copy()
    s["_p"] = s.canonical.map({k: i for i, k in enumerate(TEXT_SECTIONS)})
    s = s.sort_values(["work_id", "_p", "order"])
    return s.groupby("work_id").apply(
        lambda d: "\n\n".join(f"## {c}\n{G.S(t)}" for c, t in zip(d.canonical, d.text))[:MAX_CHARS], include_groups=False)


CLIN_PROMPT = f"""You read clinical case reports and case series about ticks and tick-borne diseases (people and
animals) and extract one record per patient, or per group when a series reports patients together without
individual details. It feeds a global atlas of tick-borne disease cases. Each paper has TITLE, ABSTRACT and TEXT
(case report, methods, results, discussion). Report only cases described by THIS paper, never cases cited from the
literature (in the discussion or a literature table).

Not a case: a description of a tick specimen (an anomaly, a new record) without a patient; a disease not caused
by ticks or tick-borne agents (warts, worms, mange...) even when ticks are mentioned; isolates grown in the lab.

Return ONLY a JSON array, one object per paper, same order: {{"i": paper number, "cases": [...]}}; cases = [] when
the paper describes no clinical case (e.g. a survey, an experiment). Each case:
- "condition": one of {CONDITIONS} (infection = a tick-borne pathogen; tick_attachment_or_bite_reaction = a tick
  found attached (skin, ear, eye) or a local bite reaction without a named pathogen; ectoparasite_infestation = mites,
  lice, fleas or heavy tick burden without a pathogen);
- "design": one of {DESIGNS} (clinical_survey = many sick animals or patients sampled for diagnosis, e.g. "70 calves
  with clinical signs", rather than individual cases);
- "patient": one of {PATIENTS}; "n_patients": integer (1 for a single case, the group size for a group record);
- "age_years": number or null (months / 12; for a group: median or mean as given); "sex": "female", "male",
  "mixed" or "";
- "place": the place of infection or residence AS WRITTEN, or ""; "country": ISO 3166 alpha-3 of where the
  infection was most likely acquired (not of the hospital, when the paper says the patient travelled), or "";
- "exposure": list from {EXPOSURE};
- "home_country": ISO alpha-3 of where the patient lives when it differs from "country" (an imported or travel
  case: a German tourist infected in South Africa -> country ZAF, home_country DEU), else "";
- "tick_bite": "reported", "not_noticed" or "not_stated"; "tick": tick species found on or named for the patient
  AS WRITTEN, or ""; "days_bite_to_onset": number or null;
- "pathogen": the confirmed or most likely tick-borne agent AS WRITTEN (genus species, virus name), or "" (also
  "" for mites, lice or other ectoparasites and for allergies);
- "co_pathogens": list of other agents found at the same time, or [];
- "diagnosis": list from {DIAGNOSIS}; "symptoms": list of the main signs, short, lower case, <= 8;
- "treatment": list from {TREATMENT}; "outcome": one of {OUTCOMES} (for a group: the outcome of most patients);
- "n_died": integer, patients of this record who died or were euthanised (0 when all survived, null if not stated);
- "year": year of illness onset or diagnosis as written, or null;
- "evidence": <= 30 words copied from the text that best supports pathogen and outcome."""


def message_clinical(batch: list[dict]) -> str:
    parts = []
    for i, r in enumerate(batch, 1):
        parts.append(f"{i}. TITLE: {G.S(r.get('oa_title'))}\nABSTRACT: {G.S(r.get('abstract'))[:2500]}\n"
                     f"TEXT:\n{G.S(r.get('full_text'))[:MAX_CHARS] or '(none)'}")
    return "Extract the clinical cases of each paper:\n\n" + "\n\n".join(parts)


def _num(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def validate_clinical(o: dict) -> dict | None:
    if not isinstance(o, dict):
        return None
    out = []
    for c in X._list(o.get("cases")):
        if not isinstance(c, dict):
            continue
        age = _num(c.get("age_years"))
        out.append({"condition": X._enum(c.get("condition"), CONDITIONS,
                                         "infection" if G.S(c.get("pathogen")).strip() else "other"),
                    "design": X._enum(c.get("design"), DESIGNS, "single_case"),
                    "patient": X._enum(c.get("patient"), PATIENTS, "other_animal"),
                    "n_patients": max(1, int(_num(c.get("n_patients")) or 1)),
                    "age_years": age if age is not None and 0 <= age < 120 else None,
                    "sex": G.S(c.get("sex")).strip().lower() if G.S(c.get("sex")).strip().lower() in
                    ("female", "male", "mixed") else "",
                    "place": G.S(c.get("place")).strip(), "country": C._country(c.get("country")),
                    "exposure": sorted({X._enum(e, EXPOSURE, "other") for e in X._list(c.get("exposure"))}),
                    "home_country": C._country(c.get("home_country") or c.get("travel_from")),
                    "tick_bite": G.S(c.get("tick_bite")).strip().lower() if G.S(c.get("tick_bite")).strip().lower()
                    in ("reported", "not_noticed") else "not_stated",
                    "tick": G.S(c.get("tick")).strip(), "days_bite_to_onset": _num(c.get("days_bite_to_onset")),
                    "pathogen": G.S(c.get("pathogen")).strip(),
                    "co_pathogens": [G.S(x).strip() for x in X._list(c.get("co_pathogens")) if G.S(x).strip()],
                    "diagnosis": sorted({X._enum(e, DIAGNOSIS, "other") for e in X._list(c.get("diagnosis"))}),
                    "symptoms": [G.S(x).strip().lower() for x in X._list(c.get("symptoms")) if G.S(x).strip()][:8],
                    "treatment": sorted({X._enum(e, TREATMENT, "other") for e in X._list(c.get("treatment"))}),
                    "outcome": X._enum(c.get("outcome"), OUTCOMES, "unknown"),
                    "n_died": int(_num(c.get("n_died"))) if _num(c.get("n_died")) is not None else None,
                    "year": int(_num(c.get("year"))) if _num(c.get("year")) and 1900 < _num(c.get("year")) < 2100 else None,
                    "evidence": G.S(c.get("evidence")).strip()})
    return {"cases": out[:30]}


def table(answers: dict, sample: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    for w, o in answers.items():
        for i, c in enumerate((o or {}).get("cases") or []):
            rows.append({"oa_id": w, "n": i + 1, **{k: ("; ".join(v) if isinstance(v, list) else v) for k, v in c.items()}})
    t = pd.DataFrame(rows)
    if sample is not None and len(t) and "oa_year" in sample:
        t = t.merge(sample[["oa_id", "oa_year"]].drop_duplicates("oa_id"), on="oa_id", how="left")
    return t


def checks(t: pd.DataFrame, texts: dict) -> pd.DataFrame:
    """evidence_in_text (>= 80 % of its words in the paper); pathogen_in_text (the agent named in the paper)."""
    t = t.copy()
    def _in(w, ev):
        words = re.findall(r"[a-z0-9]{3,}", G.S(ev).lower())
        txt = G.S(texts.get(w)).lower()
        return bool(words) and sum(x in txt for x in words) / len(words) >= 0.8
    t["evidence_in_text"] = [_in(w, e) for w, e in zip(t.oa_id, t.evidence)]
    t["pathogen_in_text"] = [bool(p) and G.S(p).split()[0].lower().strip(".,") in G.S(texts.get(w)).lower()
                             for w, p in zip(t.oa_id, t.pathogen)]
    if "condition" in t:                               # pathogen check only where an infection is reported
        t["pathogen_in_text"] = t.pathogen_in_text.astype(object).where(t.condition.eq("infection"), None)
    if "n_died" in t and "n_patients" in t:            # deaths cannot exceed the patients of the record
        nd, npat = pd.to_numeric(t.n_died, errors="coerce"), pd.to_numeric(t.n_patients, errors="coerce")
        t["died_le_patients"] = (nd <= npat).astype(object).where(nd.notna(), None)
    return t


def public(t: pd.DataFrame) -> pd.DataFrame:
    d = t.drop(columns=["evidence", "place", "symptoms"], errors="ignore").copy()
    if "age_years" in d:
        d["age_band"] = (pd.to_numeric(d.age_years, errors="coerce") // 10 * 10).astype("Int64").astype(str) \
            .replace("<NA>", "") + "s"
        d.loc[d.age_band.eq("s"), "age_band"] = ""
        d = d.drop(columns="age_years")
    return d


def summary(t: pd.DataFrame, surveys: bool = False) -> pd.DataFrame:
    """Cases by condition, patient and pathogen; clinical surveys (many sick animals sampled) are left out unless
    surveys=True, since they are prevalence studies of sick animals rather than case descriptions."""
    if "design" in t and not surveys:
        t = t[t.design.ne("clinical_survey")]
    keys = ["condition", "patient", "pathogen"] if "condition" in t else ["patient", "pathogen"]
    return t.groupby(keys).agg(cases=("n_patients", "sum"), papers=("oa_id", "nunique"),
                                                  died=("n_died", lambda s: int(pd.to_numeric(s, errors="coerce").fillna(0).sum()))) \
        .reset_index().sort_values("cases", ascending=False)
