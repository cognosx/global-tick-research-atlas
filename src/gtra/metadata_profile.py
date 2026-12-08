"""
Publication profile of the tick papers from OpenAlex metadata (no LLM, no cost): open access and fees, journals,
language, citations and reach, retractions, open data and code links, tested-absent records.

    access(works)                 oa_route (diamond / gold / hybrid / bronze / green / closed), apc_list_usd,
                                  apc_paid_usd, in_doaj, license
    journal_kind(name, field, subfield)
                                  veterinary / medical / parasitology_entomology / microbiology_virology /
                                  ecology_zoology / agriculture / multidisciplinary / other, from the journal title
                                  first, the OpenAlex field second
    regional_journal(name)        a journal named after a country or region ("African Journal of ...",
                                  "Revista Brasileira ...", "Indian Veterinary Journal")
    profile(works)                one row per paper: the above + language, citations (count, FWCI, percentile),
                                  references count, retracted, SDGs, open-access route
    internal_citations(works, country_of)
                                  citations between papers of the corpus: who cites whom by study country /
                                  income group (from oa_referenced_works)
    tested_absent(prevalence, occurrences)
                                  pathogen x tick x country tested with no positive; tick species searched and
                                  not found at a place - the absence data that global reviews rarely keep
"""
from __future__ import annotations

import json
import re

import pandas as pd

from . import screen_llm as G

_JK = [("veterinary", r"veterin|vet\.|animal health|livestock|tropical animal|small animal|equine|bovine|"
                      r"\bcanine\b|\bfeline\b|zoonos|one health"),
       ("parasitology_entomology", r"parasit|acarolog|acari|entomolog|vector|ticks? and tick|medical entomology|insect"),
       ("microbiology_virology", r"microbio|virolog|virus|bacteri|infect(?:ion|ious)|pathogen|emerging"),
       ("medical", r"medic|clinic|patholog|derm|pediatr|paediatr|public health|epidemiol|hospital|tropical medicine|"
                   r"\bJAMA\b|lancet|BMJ|surgery|neurolog|internal"),
       ("ecology_zoology", r"ecolog|zoolog|wildlife|mammal|ornitholog|biodivers|conservation|herpetolog|"
                           r"evolution|biogeograph|systematic|taxonom|zootaxa"),
       ("agriculture", r"agric|agron|crop|farm|food|dairy|animal science|animal production|rural"),
       ("multidisciplinary", r"plos one|scientific reports|\bpeerj\b|heliyon|\bplos\b|nature communications|"
                             r"proceedings of the national academy|\bpnas\b|frontiers in|\belife\b|science advances")]
_JK_RX = [(k, re.compile(v, re.I)) for k, v in _JK]
_FIELD_KIND = {"Veterinary": "veterinary", "Medicine": "medical", "Immunology and Microbiology": "microbiology_virology",
               "Agricultural and Biological Sciences": "ecology_zoology", "Environmental Science": "ecology_zoology"}
_REGIONAL = re.compile(r"(?i)\b(?:africa\w*|nigeria\w*|kenya\w*|ethiopia\w*|egypt\w*|south african|ghana\w*|"
                       r"tanzania\w*|uganda\w*|sudan\w*|tunisia\w*|alger\w*|morocc\w*|maroc|indian?|pakistan\w*|"
                       r"bangladesh\w*|nepal\w*|sri lanka\w*|iran\w*|iraq\w*|turk\w*|china|chinese|japan\w*|korea\w*|"
                       r"thai\w*|malaysia\w*|indonesia\w*|philippin\w*|vietnam\w*|brazil\w*|brasil\w*|argentin\w*|"
                       r"mexic\w*|colombia\w*|venezuela\w*|chile\w*|peru\w*|cuba\w*|latinoameric\w*|"
                       r"russia\w*|ukrain\w*|polish|polska|czech\w*|slovak\w*|hungar\w*|roman\w*|bulgar\w*|serbia\w*|"
                       r"croat\w*|ital\w*|spanish|españ\w*|french|français\w*|german\w*|deutsch\w*|nordic|scandinav\w*|"
                       r"australia\w*|new zealand|canadian|asian|arab\w*|mediterr\w*|balkan\w*|baltic|"
                       r"iberoameric\w*|caribbean|pacific|middle east)\b|\brevista\b|\bzhongguo\b")


def journal_kind(name: str, field: str = "", subfield: str = "") -> str:
    n = G.S(name)
    for k, rx in _JK_RX:
        if rx.search(n):
            return k
    return _FIELD_KIND.get(G.S(field), "other") if n or field else "other"


def regional_journal(name: str) -> bool:
    return bool(_REGIONAL.search(G.S(name)))


def _num(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def access(works: pd.DataFrame) -> pd.DataFrame:
    """OpenAlex oa_status (gold, diamond, hybrid, bronze, green, closed) kept, plus a diamond test of our own: a gold
    article in a DOAJ journal with no listed APC (OpenAlex marks diamond only for some sources)."""
    w = works
    st = w.get("oa_oa_status", w.get("oa_status", pd.Series("", index=w.index))).fillna("").astype(str).str.lower()
    apc = pd.to_numeric(w.get("oa_apc_list_usd", pd.Series(index=w.index, dtype=float)), errors="coerce")
    paid = pd.to_numeric(w.get("oa_apc_paid_usd", pd.Series(index=w.index, dtype=float)), errors="coerce")
    doaj = w.get("oa_source_in_doaj", pd.Series(False, index=w.index)).map(lambda x: x is True or str(x).lower() in ("true", "1"))
    route = st.replace("", "closed")
    route = route.where(~(route.eq("gold") & doaj & (apc.isna() | apc.eq(0))), "diamond")
    return pd.DataFrame({"oa_id": w.oa_id.values, "oa_route": route.values, "apc_list_usd": apc.values,
                         "apc_paid_usd": paid.values, "in_doaj": doaj.values,
                         "license": w.get("oa_license", pd.Series("", index=w.index)).fillna("").values})


def profile(works: pd.DataFrame) -> pd.DataFrame:
    w = works.copy()
    a = access(w)
    j = w.get("oa_journal", pd.Series("", index=w.index)).fillna("")
    f = w.get("oa_field", pd.Series("", index=w.index)).fillna("")
    out = a.assign(
        year=w.get("oa_year").values if "oa_year" in w else None,
        journal=j.values, publisher=w.get("oa_publisher", pd.Series("", index=w.index)).fillna("").values,
        source_type=w.get("oa_source_type", pd.Series("", index=w.index)).fillna("").values,
        journal_kind=[journal_kind(n, fl) for n, fl in zip(j, f)],
        regional_journal=[regional_journal(n) for n in j],
        language=w.get("oa_language", pd.Series("", index=w.index)).fillna("").str.lower().values,
        cited_by=pd.to_numeric(w.get("oa_cited_by_count"), errors="coerce").values if "oa_cited_by_count" in w else None,
        fwci=pd.to_numeric(w.get("oa_fwci"), errors="coerce").values if "oa_fwci" in w else None,
        citation_pct=pd.to_numeric(w.get("oa_citation_pct"), errors="coerce").values if "oa_citation_pct" in w else None,
        n_references=pd.to_numeric(w.get("oa_referenced_works_count"), errors="coerce").values
        if "oa_referenced_works_count" in w else None,
        retracted=w.get("oa_is_retracted", pd.Series(False, index=w.index)).fillna(False).astype(bool).values,
        sdgs=w.get("oa_sdgs", pd.Series("", index=w.index)).fillna("").astype(str).values)
    out["non_english"] = out.language.ne("") & out.language.ne("en")
    return out


def _ids(v) -> list[str]:
    if v is None or (isinstance(v, float) and v != v):
        return []
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            v = re.split(r"[;|,\s]+", v)
    return [G.short_id(x) for x in list(v) if G.S(x).strip()]


def internal_citations(works: pd.DataFrame, group_of: dict) -> pd.DataFrame:
    """Citations inside the corpus: one row per citing group x cited group (group_of: oa_id -> a label such as the
    study country, its income group or the first-author country). Self-group shares show how inward-looking
    each group's citing is."""
    ids = set(works.oa_id)
    rows = []
    for w, refs in zip(works.oa_id, works.get("oa_referenced_works", pd.Series([None] * len(works)))):
        g = group_of.get(w)
        if not g:
            continue
        for r in _ids(refs):
            if r in ids and group_of.get(r):
                rows.append((g, group_of[r]))
    d = pd.DataFrame(rows, columns=["citing", "cited"])
    if not len(d):
        return pd.DataFrame(columns=["citing", "cited", "citations", "share_of_citing"])
    m = d.value_counts().rename("citations").reset_index()
    m["share_of_citing"] = (m.citations / m.groupby("citing").citations.transform("sum")).round(3)
    return m.sort_values(["citing", "citations"], ascending=[True, False]).reset_index(drop=True)


def tested_absent(prevalence: pd.DataFrame, occurrences: pd.DataFrame | None = None) -> pd.DataFrame:
    """Absence data. From prevalence: pathogen x tested organism x country with n_tested > 0 and n_positive == 0
    (field studies). From occurrences: absence records (a tick searched and not found at a place)."""
    out = []
    p = prevalence.copy()
    if len(p):
        npos = pd.to_numeric(p.get("n_positive"), errors="coerce")
        ntest = pd.to_numeric(p.get("n_tested"), errors="coerce")
        k = p[npos.eq(0) & ntest.gt(0)]
        if "setting" in k:
            k = k[k.setting.fillna("field").isin(["field", ""])]
        for r in k.to_dict("records"):
            out.append({"source": "prevalence", "oa_id": r["oa_id"], "pathogen": G.S(r.get("pathogen")),
                        "organism": G.S(r.get("tested_organism") or r.get("tick") or r.get("host")),
                        "country": G.S(r.get("country")), "place": G.S(r.get("place")), "n_tested": r.get("n_tested")})
    if occurrences is not None and len(occurrences):
        o = occurrences
        col = "occurrenceStatus" if "occurrenceStatus" in o else "status" if "status" in o else None
        if col:
            for r in o[o[col].astype(str).str.lower().eq("absent")].to_dict("records"):
                out.append({"source": "occurrence", "oa_id": r.get("oa_id"), "pathogen": "",
                            "organism": G.S(r.get("scientificName") or r.get("tick")),
                            "country": G.S(r.get("countryCode") or r.get("country")),
                            "place": G.S(r.get("locality") or r.get("place")), "n_tested": None})
    return pd.DataFrame(out, columns=["source", "oa_id", "pathogen", "organism", "country", "place", "n_tested"])
