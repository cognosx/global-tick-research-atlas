"""
Acaricide resistance map from the full-text facts ("control" items of facts v5). No LLM.

    acaricide_classes(agent)        "Amitraz+clorpirifós" -> ["formamidine", "organophosphate"] (multilingual names,
                                    trade names kept as written when unknown)
    tick_name(written)              "R.(B.)microplus" / "Boophilus microplus" -> "Rhipicephalus microplus"
    status(row)                     resistance evidence of one result:
                                      resistance_ratio  susceptible (< 1.4), low (1.4-5), moderate (5-25), high (> 25)
                                      efficacy_pct      reduced_efficacy (< 95 %, a synthetic acaricide), effective
                                      mutation          resistance_allele (a mutation named)
                                      other metrics     "" (reported, not classified: mortality at one dose,
                                                        LC50 without a reference strain)
    results(control, papers)        one row per result: paper, year, country, tick, class, agent, metric, value, status
    resistance_map(results)         country x tick x class: papers, results, resistant results, max RR, mutations,
                                    first / last year

Thresholds are conventions, not laws: RR50 >= 1.4 is the usual cut-off in larval packet tests (Castro-Janer et al.)
and 95 % is the efficacy registration threshold in several countries (Brazil, Argentina). They are constants here,
so an analysis can change them and say so.
"""
from __future__ import annotations

import re

import pandas as pd

from . import screen_llm as G

RR_SUSCEPTIBLE, RR_MODERATE, RR_HIGH = 1.4, 5.0, 25.0
EFFICACY_OK = 95.0

CLASSES = {
    "pyrethroid": r"cyperm|cipermetr|deltamet|deltamét|flumethr|flumetr|permethr|permetr|cyhalothr|cialotr|cyfluthr|"
                  r"fenvaler|fenvalér|etofenprox|bifenthr|alpha-?cyp|alfa-?cip|pyrethr|piretr",
    "organophosphate": r"chlorpyr|clorpir|diazin|coumaph|cumaf|ethion|etion|chlorfenvin|clorfenvin|dichlorv|diclorv|"
                       r"malathi|trichlorf|triclorf|phoxim|foxim|fenthion|fention|propetamph|dimpylat|"
                       r"organophosph|organofosf",
    "formamidine": r"amitra|amidin",
    "macrocyclic_lactone": r"ivermect|doramect|moxidect|eprinomect|abamect|selamect|avermect|milbemy",
    "phenylpyrazole": r"fipron|pyriprol",
    "growth_regulator": r"fluazur|novalur|lufenur",
    "isoxazoline": r"fluralan|afoxolan|sarolan|lotilan|isoxazol",
    "carbamate": r"carbaryl|carbaril|propoxur|carbamat",
    "organochlorine": r"\bddt\b|lindan|toxaphen|dieldrin|\bbhc\b|hexachlorocyclo|organochlor",
    "spinosyn": r"spinosad|spinetor",
}
_CLASS_RX = {k: re.compile(v, re.I) for k, v in CLASSES.items()}

_EPITHET = {
    "Rhipicephalus": "microplus annulatus decoloratus australis geigyi sanguineus appendiculatus evertsi pulchellus "
                     "turanicus bursa linnaei haemaphysaloides simus zambeziensis muhsamae",
    "Amblyomma": "cajennense americanum variegatum hebraeum mixtum sculptum maculatum ovale triste tigrinum "
                 "dubitatum aureolatum lepidum gemma",
    "Hyalomma": "anatolicum dromedarii marginatum asiaticum excavatum scupense rufipes truncatum lusitanicum "
                "aegyptium impeltatum",
    "Haemaphysalis": "longicornis bispinosa qinghaiensis concinna punctata leachi flava hystricis",
    "Ixodes": "ricinus scapularis holocyclus persulcatus pacificus hexagonus",
    "Dermacentor": "variabilis andersoni reticulatus marginatus nitens nuttalli silvarum albipictus",
    "Argas": "persicus reflexus walkerae",
    "Ornithodoros": "moubata savignyi erraticus",
}
EPITHET = {e: g for g, s in _EPITHET.items() for e in s.split()}


def acaricide_classes(agent: str) -> list[str]:
    a = G.S(agent)
    return [k for k, rx in _CLASS_RX.items() if rx.search(a)]


def tick_name(written: str) -> str:
    """Full binomial when the epithet is a known tick species; '' for 'ticks'; as written otherwise."""
    t = re.sub(r"\((?:Boophilus|B\.)\)|\(?\bs\.\s*[lsx]\.?\)?|\bsensu (?:lato|stricto)\b", " ", G.S(written))
    t = re.sub(r"\bBoophilus\b", "Rhipicephalus", t)
    t = re.sub(r"\s+", " ", t).strip(" .,;")
    if not t or re.fullmatch(r"(?i)(?:hard |soft |cattle |dog )?ticks?|ixodids?", t):
        return ""
    m = re.search(r"([a-z]{4,})\s*$", t)
    if m and m.group(1) in EPITHET:
        return f"{EPITHET[m.group(1)]} {m.group(1)}"
    return t


_CRX = None


def countries_in(text: str) -> str:
    """Every country named in a place string ("Germany, Hungary and Portugal" -> DEU|HUN|PRT), '|'-joined."""
    global _CRX
    from . import equity as Q
    if _CRX is None:
        names = sorted((n for n in Q._names() if len(n) >= 4 or n in ("usa", "uk", "uae", "drc")), key=len, reverse=True)
        _CRX = re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b", re.I)
    found = {Q._names()[m.group(1).lower()] for m in _CRX.finditer(G.S(text))}
    if "GEO" in found and re.search(r"\b(?:USA|U\.S\.A?\.?|United States)\b|\bGA\b", G.S(text)):
        found.discard("GEO")                                          # Athens, Georgia, USA
    return "|".join(sorted(found))


def status(metric: str, value, kind: str = "", mutation: str = "", classes=()) -> str:
    if G.S(mutation).strip():
        return "resistance_allele"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    if v != v:
        return ""
    if metric == "resistance_ratio":
        return "susceptible" if v < RR_SUSCEPTIBLE else "low" if v < RR_MODERATE else \
            "moderate" if v < RR_HIGH else "high"
    if metric == "efficacy_pct" and classes and kind in ("acaricide_bioassay", "field_intervention", "other"):
        return "reduced_efficacy" if v < EFFICACY_OK else "effective"
    return ""


RESISTANT = {"low", "moderate", "high", "reduced_efficacy", "resistance_allele"}


def results(control: pd.DataFrame, papers: pd.DataFrame | None = None) -> pd.DataFrame:
    """control: facts_control rows (oa_id, kind, agent, tick, place, metric, value, unit, comparison, mutation).
    papers: oa_id, year, study_countries ('|' ISO3). One row per result and acaricide class (a combination product
    gives one row per class, flagged combination); botanical, biocontrol and vaccine items are kept with class ''."""
    pap = papers.set_index("oa_id") if papers is not None and len(papers) else pd.DataFrame()
    out = []
    for r in control.to_dict("records"):
        cl = acaricide_classes(r.get("agent"))
        w = r["oa_id"]
        sc = G.S(pap.study_countries.get(w)) if "study_countries" in pap else ""
        place_c = countries_in(r.get("place"))
        country = place_c or (sc if sc and "|" not in sc else "")
        for c in cl or [""]:
            out.append({"oa_id": w, "year": pap.year.get(w) if "year" in pap else None, "country": country,
                        "country_basis": "place" if place_c else "study_country" if country else "",
                        "tick": tick_name(r.get("tick")), "tick_written": G.S(r.get("tick")), "class": c,
                        "combination": len(cl) > 1, "agent": G.S(r.get("agent")), "kind": G.S(r.get("kind")),
                        "metric": G.S(r.get("metric")), "value": r.get("value"), "unit": G.S(r.get("unit")),
                        "comparison": G.S(r.get("comparison")), "mutation": G.S(r.get("mutation")),
                        "status": status(G.S(r.get("metric")), r.get("value"), G.S(r.get("kind")),
                                         r.get("mutation"), cl)})
    return pd.DataFrame(out)


def resistance_map(res: pd.DataFrame) -> pd.DataFrame:
    """Synthetic acaricides only (class != ''). One row per country x tick x class."""
    r = res[res["class"].ne("")].copy()
    if not len(r):
        return pd.DataFrame(columns=["country", "tick", "class", "papers", "results", "resistant_results",
                                     "resistant_papers", "max_rr", "mutations", "first_year", "last_year"])
    r["resistant"] = r.status.isin(RESISTANT)
    r["rr"] = pd.to_numeric(r.value.where(r.metric.eq("resistance_ratio")), errors="coerce")
    g = r.groupby(["country", "tick", "class"])
    m = g.agg(papers=("oa_id", "nunique"), results=("oa_id", "size"), resistant_results=("resistant", "sum"),
              max_rr=("rr", "max"), first_year=("year", "min"), last_year=("year", "max")).reset_index()
    m["resistant_papers"] = g.apply(lambda d: d.loc[d.resistant, "oa_id"].nunique(), include_groups=False).values
    m["mutations"] = g.mutation.agg(lambda s: "; ".join(sorted(set(x for x in s if x)))).values
    m["statuses"] = g.status.agg(lambda s: "; ".join(f"{k} {v}" for k, v in s[s.ne("")].value_counts().items())).values
    return m.sort_values(["resistant_papers", "papers"], ascending=False).reset_index(drop=True)
