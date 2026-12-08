"""
Who did the science where ("parachute science"), per paper and per study country, without an LLM.

Joins three things we already have:
    authors        OpenAlex authorships of the harvest (byline order, first / last, corresponding, countries)
    study places   countries where the study was done: abstract layer of notebook 07 (all included papers) and,
                   for full texts, the field countries of the facts tables (sampling, field prevalence)
    lab steps      countries where lab steps were done (facts lab_work, via fulltext_facts.lab_vs_field)
and rule-based statements in the full text: collection / export permits, Nagoya Protocol and benefit-sharing,
material transfer agreements, samples sent abroad, local people thanked in the acknowledgements.

    to_iso3(code), country_in_text(raw)       ISO2 / affiliation string -> ISO3
    authors(auth)                             one row per author: ISO3 countries + where they came from
    paper_authors(a)                          one row per paper: author countries, first / last / corresponding
    study_countries(abstract_places, field)   {oa_id: set of ISO3} + source per paper
    per_paper(pa, sc, lab, flags, income, years)
                                              local author present / first / last / corresponding, share of
                                              local authors, parachute (no local author), lead from a
                                              high-income country in a lower-income study country, lab abroad
    per_country(pa, sc, income)               one row per paper x study country (multi-country studies)
    statement_flags(texts)                    permits, export, Nagoya / ABS, MTA, samples sent, local thanks
    statement_text_from_store(path, ids)      {work_id: methods + ethics + acknowledgements + funding text}
    summary(pp, by)                           shares by income group / continent / decade
"""
from __future__ import annotations

import re

import pandas as pd

from . import screen_llm as G

_ISO2_EXTRA = {"UK": "GBR", "EL": "GRC", "XK": "XKX", "KV": "XKX"}
_OLD3 = {"CSK": "CZE", "YUG": "SRB", "SCG": "SRB", "ANT": "CUW", "ZAR": "COD", "TMP": "TLS", "ROM": "ROU"}   # retired codes


def to_iso3(code: str) -> str:
    c = G.S(code).strip().upper()
    if not c:
        return ""
    if len(c) == 3:
        return _OLD3.get(c, c)
    if c in _ISO2_EXTRA:
        return _ISO2_EXTRA[c]
    try:
        import pycountry
        r = pycountry.countries.get(alpha_2=c)
        return r.alpha_3 if r else ""
    except Exception:
        return ""


_ALIASES = {"usa": "USA", "u.s.a": "USA", "united states": "USA", "uk": "GBR", "u.k": "GBR", "england": "GBR",
            "scotland": "GBR", "wales": "GBR", "northern ireland": "GBR", "p.r. china": "CHN", "pr china": "CHN",
            "people's republic of china": "CHN", "china": "CHN", "korea": "KOR", "republic of korea": "KOR",
            "south korea": "KOR", "russia": "RUS", "russian federation": "RUS", "iran": "IRN", "vietnam": "VNM",
            "viet nam": "VNM", "taiwan": "TWN", "czech republic": "CZE", "czechia": "CZE", "turkey": "TUR",
            "türkiye": "TUR", "turkiye": "TUR", "tanzania": "TZA", "bolivia": "BOL", "venezuela": "VEN",
            "laos": "LAO", "lao pdr": "LAO", "syria": "SYR", "brasil": "BRA", "méxico": "MEX", "españa": "ESP",
            "deutschland": "DEU", "côte d'ivoire": "CIV", "cote d'ivoire": "CIV", "ivory coast": "CIV",
            "dr congo": "COD", "democratic republic of the congo": "COD", "drc": "COD", "the netherlands": "NLD",
            "holland": "NLD", "slovak republic": "SVK", "moldova": "MDA", "macedonia": "MKD",
            "north macedonia": "MKD", "palestine": "PSE", "the gambia": "GMB", "gambia": "GMB"}
_NAMES: dict | None = None


def _names() -> dict:
    global _NAMES
    if _NAMES is None:
        _NAMES = dict(_ALIASES)
        try:
            import pycountry
            for c in pycountry.countries:
                for n in (c.name, getattr(c, "common_name", None), getattr(c, "official_name", None)):
                    if n:
                        _NAMES.setdefault(n.lower(), c.alpha_3)
        except Exception:
            pass
    return _NAMES


def country_in_text(raw: str) -> str:
    """ISO3 of the country named at the END of an affiliation string ("..., Nairobi, Kenya"), else ""."""
    for seg in reversed([x.strip(" .;") for x in re.split(r"[,;]", G.S(raw)) if x.strip(" .;")][-3:]):
        seg = re.sub(r"\b\d{3,}[\w-]*\b|\b[A-Z]{1,2}\d[\w ]*$", "", seg).strip(" .-").lower()
        if seg in _names():
            return _names()[seg]
    return ""


def authors(auth: pd.DataFrame) -> pd.DataFrame:
    """One row per author with ISO3 countries. Source: OpenAlex author countries, else institution countries, else
    the country named at the end of the raw affiliation ('affiliation_text'), else none."""
    a = auth.copy()
    a["oa_id"] = a.oa_id.map(G.short_id)
    out, src = [], []
    for c, ic, raw in zip(a.get("countries", ""), a.get("institution_countries", ""), a.get("raw_affiliations", "")):
        cs = {to_iso3(x) for x in G.S(c).split("|") if x} - {""}
        s = "openalex" if cs else ""
        if not cs:
            cs = {to_iso3(x) for x in G.S(ic).split("|") if x} - {""}
            s = "institution" if cs else ""
        if not cs:
            cs = {country_in_text(r) for r in G.S(raw).split(" || ")} - {""}
            s = "affiliation_text" if cs else "none"
        out.append("|".join(sorted(cs)))
        src.append(s)
    a["iso3"], a["country_source"] = out, src
    return a


def iso2_by_paper(a: pd.DataFrame) -> dict:
    """{oa_id: set of ISO2 author countries} (funder countries are ISO2)."""
    import pycountry
    m = {}
    for c in {x for v in a.iso3 for x in G.S(v).split("|") if x}:
        r = pycountry.countries.get(alpha_3=c)
        m[c] = r.alpha_2 if r else ""
    out = {}
    for w, v in zip(a.oa_id, a.iso3):
        out.setdefault(w, set()).update(m.get(x, "") for x in G.S(v).split("|") if x)
    return {w: s - {""} for w, s in out.items()}


def paper_authors(a: pd.DataFrame) -> pd.DataFrame:
    """One row per paper: n_authors, n_with_country, author / first / last / corresponding countries (ISO3, '|')."""
    a = a.sort_values(["oa_id", "author_order"])
    rows = []
    for w, g in a.groupby("oa_id", sort=False):
        sets = [set(x.split("|")) - {""} for x in g.iso3]
        pos = g.author_position.fillna("").tolist()
        first = sets[0] if sets else set()
        last = sets[-1] if len(sets) > 1 else set()
        corr = set().union(*[s for s, c in zip(sets, g.is_corresponding.fillna(False)) if c]) if len(sets) else set()
        rows.append({"oa_id": w, "n_authors": len(sets), "n_with_country": sum(bool(s) for s in sets),
                     "author_countries": "|".join(sorted(set().union(*sets))) if sets else "",
                     "first_countries": "|".join(sorted(first)), "last_countries": "|".join(sorted(last)),
                     "corresponding_countries": "|".join(sorted(corr)),
                     "author_sets": sets, "single_author": len(sets) == 1, "positions": pos})
    return pd.DataFrame(rows)


def study_countries(abstract_places: pd.DataFrame | None = None, field: pd.DataFrame | None = None) -> pd.DataFrame:
    """Countries where the study was done. abstract_places: release paper_places of notebook 07 (rec_oa_id,
    geo_level, geo_iso3); field: fulltext_facts.lab_vs_field (oa_id, field_countries '; '). Full-text countries
    are preferred when present (they come from the Methods); the abstract layer covers the other papers."""
    ab, ft = {}, {}
    if abstract_places is not None and len(abstract_places):
        p = abstract_places[abstract_places.geo_iso3.fillna("").ne("")]
        for w, c in zip(p.rec_oa_id, p.geo_iso3):
            ab.setdefault(G.short_id(w), set()).add(c)
    if field is not None and len(field):
        for w, cs in zip(field.oa_id, field.field_countries):
            s = {x.strip() for x in G.S(cs).split(";") if x.strip()}
            if s:
                ft[w] = s
    rows = [{"oa_id": w, "study_countries": "|".join(sorted(ft.get(w) or ab.get(w))),
             "study_source": "fulltext" if w in ft else "abstract"} for w in sorted(set(ab) | set(ft))]
    return pd.DataFrame(rows, columns=["oa_id", "study_countries", "study_source"])


# dependent territories: their institutions are often given the country of the sovereign state in OpenAlex, so
# "no local author" can mean "author coded as France / USA". Flagged, and left out of country rankings.
TERRITORIES = {"NCL": "FRA", "PYF": "FRA", "REU": "FRA", "GUF": "FRA", "GLP": "FRA", "MTQ": "FRA", "MYT": "FRA",
               "SPM": "FRA", "WLF": "FRA", "BLM": "FRA", "MAF": "FRA", "PRI": "USA", "GUM": "USA", "VIR": "USA",
               "ASM": "USA", "MNP": "USA", "GRL": "DNK", "FRO": "DNK", "BMU": "GBR", "CYM": "GBR", "FLK": "GBR",
               "GIB": "GBR", "MSR": "GBR", "TCA": "GBR", "VGB": "GBR", "SHN": "GBR", "AIA": "GBR", "IMN": "GBR",
               "JEY": "GBR", "GGY": "GBR", "ABW": "NLD", "CUW": "NLD", "SXM": "NLD", "BES": "NLD", "HKG": "CHN",
               "MAC": "CHN", "NFK": "AUS", "CXR": "AUS", "CCK": "AUS", "COK": "NZL", "NIU": "NZL", "TKL": "NZL",
               "SJM": "NOR", "ALA": "FIN", "ATA": ""}

_RANK = {"low": 0, "lower_middle": 1, "upper_middle": 2, "high": 3}


def per_paper(pa: pd.DataFrame, sc: pd.DataFrame, lab: pd.DataFrame | None = None, flags: pd.DataFrame | None = None,
              income: dict | None = None, years: dict | None = None) -> pd.DataFrame:
    """One row per paper with study countries and authors.
    local_*        an author with a country among the study countries (any / first / last / corresponding)
    local_share    local authors / authors with a known country
    parachute      no local author, among papers whose authors all have a country (parachute_unknown when some
                   authors have none and none of the known ones is local)
    hic_lead_lmic  first or last author only from high-income countries, study in a low / middle-income country
                   and no local first or last author
    research_abroad / outsourced_abroad   lab steps done in another country (full texts, facts lab_work)
    plus the statement flags (permits, Nagoya / ABS ...) when given."""
    income = income or {}
    d = pa.merge(sc, on="oa_id", how="inner")
    d = d[d.study_countries.ne("")]
    out = []
    for r in d.itertuples(index=False):
        S = set(r.study_countries.split("|"))
        sets = r.author_sets
        loc = [bool(s & S) for s in sets]
        known = [bool(s) for s in sets]
        first = set(r.first_countries.split("|")) - {""}
        last = set(r.last_countries.split("|")) - {""}
        corr = set(r.corresponding_countries.split("|")) - {""}
        lead = (first | last)
        s_inc = [income.get(c, "") for c in S]
        lmic = any(x in ("low", "lower_middle", "upper_middle") for x in s_inc)
        lead_inc = {income.get(c, "") for c in lead}
        out.append({
            "oa_id": r.oa_id, "study_countries": r.study_countries, "study_source": r.study_source,
            "n_study_countries": len(S), "territory": bool(S & set(TERRITORIES)), "n_authors": r.n_authors, "n_with_country": r.n_with_country,
            "author_countries": r.author_countries,
            "local_any": any(loc), "local_first": bool(first & S), "local_last": bool(last & S) if last else None,
            "local_corresponding": bool(corr & S) if corr else None,
            "local_share": round(sum(loc) / max(sum(known), 1), 3) if any(known) else None,
            "parachute": (not any(loc)) if all(known) and sets else None,
            "parachute_unknown": (not any(loc)) and not all(known) and any(known),
            "study_income": min((x for x in s_inc if x), key=lambda x: _RANK[x], default=""),
            "lead_income": max((x for x in lead_inc if x), key=lambda x: _RANK[x], default=""),
            "hic_lead_lmic": bool(lmic and lead and lead_inc <= {"high"} and not (lead & S)),
            "oa_year": (years or {}).get(r.oa_id),
        })
    t = pd.DataFrame(out)
    if lab is not None and len(lab) and len(t):
        t = t.merge(lab[["oa_id", "lab_countries", "research_abroad", "research_abroad_countries",
                         "outsourced_abroad"]], on="oa_id", how="left")
    if flags is not None and len(flags) and len(t):
        t = t.merge(flags, on="oa_id", how="left")
        if "local_thanked" in t:
            t["local_thanked_not_author"] = t.local_thanked.astype("boolean").fillna(False).astype(bool) & t.local_any.eq(False)
    return t


def per_country(pa: pd.DataFrame, sc: pd.DataFrame, income: dict | None = None) -> pd.DataFrame:
    """One row per paper x study country: is an author from THIS country present / first / last."""
    income = income or {}
    d = pa.merge(sc, on="oa_id")
    rows = []
    for r in d.itertuples(index=False):
        first = set(r.first_countries.split("|")) - {""}
        last = set(r.last_countries.split("|")) - {""}
        for c in [x for x in r.study_countries.split("|") if x]:
            rows.append({"oa_id": r.oa_id, "country": c, "income": income.get(c, ""), "territory": c in TERRITORIES,
                         "n_study_countries": len(r.study_countries.split("|")),
                         "local_any": any(c in s for s in r.author_sets), "local_first": c in first,
                         "local_last": c in last if last else None,
                         "all_authors_known": all(bool(s) for s in r.author_sets)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- statements in the full text
STATEMENT_SECTIONS = ("methods", "ethics", "consent", "acknowledgements", "funding", "data_availability",
                      "results_discussion", "case_report")
FLAGS = {
    "collection_permit": r"\b(?:collect\w*|captur\w*|research|field ?work|sampling|scientific|trapping|hunting|"
                         r"wildlife)\s+(?:permits?|licen[cs]es?|authori[sz]ations?)\b|\bpermits?\s+(?:no\.?|number|"
                         r"#)|\bpermits?\s+(?:to|for)\s+(?:collect|captur|sampl|conduct)|\bunder (?:the )?permits?\b|"
                         r"\bpermits? (?:were|was) (?:obtained|granted|issued|provided)\b|\blicen[cs]ia\b|\bautoriza",
    "export_permit": r"\b(?:export|import|transport|shipment|movement)\s+(?:permits?|licen[cs]es?|authori[sz]ations?)"
                     r"\b|\bCITES\b|\bpermits? to (?:export|import|ship)\b|\bveterinary (?:import|export)\b",
    "nagoya_abs": r"\bNagoya\b|\baccess and benefit[- ]?sharing\b|\bbenefit[- ]sharing\b|\bABS (?:permit|"
                  r"clearing|agreement|regulation)|\bprior informed consent\b.{0,60}\bgenetic\b|\bSISGEN\b|"
                  r"\binternationally recognized certificate of compliance\b",
    "mta": r"\bmaterial transfer agreements?\b|\bMTAs?\b(?! ?\()",
    "samples_sent": r"\b(?:samples?|ticks?|specimens?|DNA|RNA|extracts?|aliquots?|sera|blood|isolates?|tissues?)\s+"
                    r"(?:\w+\s+){0,3}(?:were|was)\s+(?:then\s+|later\s+|subsequently\s+)?(?:shipped|exported|"
                    r"couriered|air[- ]?freighted|sent (?:abroad|overseas))\b|\b(?:shipped|exported|sent) (?:abroad|"
                    r"overseas)\b|\bshipment of (?:the )?(?:samples?|ticks?|specimens?)\b",
    "ethics_approval": r"\b(?:ethic\w*|animal (?:care|welfare|use)|IACUC|institutional review board|IRB)\b.{0,80}"
                       r"\b(?:approv\w*|clearance|permission|reviewed)",
    "local_thanked": r"\b(?:thank|grateful|gratitude|acknowledge|indebted)\w*\b.{0,200}\b(?:farmers?|herders?|"
                     r"pastoralists?|villagers?|communit(?:y|ies)|local (?:veterinar\w+|authorit\w+|guides?|staff|"
                     r"people|population|hunters?|assistants?|partners?)|livestock (?:owners?|keepers?)|animal owners?"
                     r"|rangers?|game wardens?|field (?:assistants?|staff|guides?)|chiefs?|elders?)",
}
_FLAGS = {k: re.compile(v, re.I) for k, v in FLAGS.items()}


_HEADINGS = re.compile(r"(?i)ethics approval and consent to participate|consent for publication|"
                       r"ethic\w* (?:approval|statement)\W{0,5}(?:not applicable|n/?a)\b")
_NEG = re.compile(r"(?i)\bnot (?:applicable|required|needed|necessary)\b|\bdo(?:es)? not (?:require|need)\b|"
                  r"\bno (?:\w+ ){0,2}(?:permits?|approvals?|licen[cs]es?) (?:was|were|is|are) (?:required|needed|"
                  r"necessary)\b|\bexempt\w*\b|\bwaived\b|\bwithout (?:a |any )?(?:permits?|approval)\b")


def _flag(rx, text: str) -> bool:
    """True when a match is not negated in its sentence ("approval was not required", "exempt")."""
    for m in rx.finditer(text):
        a = max(text.rfind(". ", 0, m.start()), text.rfind("\n", 0, m.start()), m.start() - 200) + 1
        ends = [i for i in (text.find(". ", m.end()), text.find("\n", m.end())) if i >= 0]
        b = min(ends + [m.end() + 200])
        if not _NEG.search(text[a:b]):
            return True
    return False


def statement_flags(texts: dict) -> pd.DataFrame:
    """One row per paper, True when the text states it (rules, no LLM). Standard headings ("Ethics approval and
    consent to participate", "... Not applicable") are removed first; negated statements ("formal ethical approval
    was not required", "exempt") do not count."""
    rows = [{"oa_id": w, **{k: _flag(rx, _HEADINGS.sub(" ", G.S(t))) for k, rx in _FLAGS.items()}}
            for w, t in texts.items()]
    return pd.DataFrame(rows, columns=["oa_id", *FLAGS])


def statement_text_from_store(path, ids, kinds=STATEMENT_SECTIONS) -> dict[str, str]:
    import pyarrow.dataset as ds
    d = ds.dataset(str(path))
    flt = ds.field("canonical").isin(list(kinds)) & ds.field("work_id").isin(list(set(ids)))
    out: dict[str, list] = {}
    for b in d.to_batches(columns=["work_id", "order", "text"], filter=flt):
        for w, o, x in b.to_pandas().itertuples(index=False):
            out.setdefault(w, []).append((o, G.S(x)))
    return {w: "\n".join(x for o, x in sorted(v)) for w, v in out.items()}


def summary(t: pd.DataFrame, by: str | list = "study_income") -> pd.DataFrame:
    cols = [c for c in ["local_any", "local_first", "local_last", "parachute", "hic_lead_lmic", "research_abroad",
                        "outsourced_abroad", "collection_permit", "export_permit", "nagoya_abs", "samples_sent",
                        "local_thanked_not_author"] if c in t]
    g = t.groupby(by)
    s = pd.DataFrame({"papers": g.size()})
    for c in cols:
        x = t[c].map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else bool(v))
        s[c] = x.groupby([t[b] for b in ([by] if isinstance(by, str) else by)]).mean().round(3)
    return s
