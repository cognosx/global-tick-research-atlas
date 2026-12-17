"""
Tick occurrence records from the full text: species x place x date x life stage x count, as the paper reports them
(one record per table row or cell, explicit absences too), then a Darwin Core table (basisOfRecord =
MaterialCitation) for species distribution models, seasonality and GBIF.

    OCC_VERSION, OCC_PROMPT, message_occ        prompt (reads title, abstract, keywords, Methods + Results + tables)
    validate_occ(o)                              typed, ranges checked, nothing invented
    table(answers, sample)                       one row per record
    checks(occ, texts, pub_years)                grounding against the text: species named, count written, coordinates
                                                 also found by the rule-based extractor, year written / not after
                                                 publication, hemisphere vs country
    summary(occ)                                 coverage per field
    to_dwc(occ, sample, public=True)             Darwin Core occurrence table
    review_sheet(...)                            Excel sheet for a human check (30 papers)
"""
from __future__ import annotations

import re

import pandas as pd

from . import screen_llm as G
from . import taxa_lexicon as TX
from . import fulltext_facts as X
from . import fulltext_extract as F

OCC_VERSION = "gtra-occurrence-ft-pilot-v1"
STAGES = ["larva", "nymph", "adult", "female", "male", "mixed", "egg", "not_stated"]
PROTOCOLS = ["dragging", "flagging", "co2_trap", "from_hosts", "from_humans", "walking_or_visual", "burrow_nest",
             "environment_other", "not_stated", "other"]
PRECISION = ["day", "month", "season", "year", "range", "not_stated"]

OCC_PROMPT = f"""You extract tick OCCURRENCE records from tick research papers for a global atlas used for species
distribution models, seasonality studies and the Global Biodiversity Information Facility (GBIF). Each record has
TITLE, ABSTRACT, KEYWORDS and the full METHODS AND RESULTS (with tables as tab-separated text when available).

An occurrence = ticks of one species (or genus, if not identified further) COLLECTED BY THIS STUDY at one place in
one time unit, at one life stage, as the paper reports it. Give one record per table row or cell when the paper
breaks results down by site, month, year, host or life stage (e.g. a table of sites x species -> one record per
non-empty cell). If the paper only gives study-wide numbers, give one record per species for the whole study.
Report explicit absences too: when the paper says a species was looked for and NOT found at a site or period
(a 0 in a table of counts, "no H. marginatum was found at site B"), give a record with "status": "absent".

Do NOT give: species cited from other studies or the literature, laboratory colonies, reared or experimentally
infected ticks, museum specimens re-examined without collection data from this study, species only in a key or
a phylogenetic tree. Do NOT invent anything: no coordinates from a place name (only those written in the text),
no day or month not written, no total that the paper does not state (never add up counts), no country you guess.

Return ONLY a JSON array, one object per record of the input (same order), each {{"i": record number,
"occurrences": [ ... ]}}, every occurrence with keys:
- "species": tick name as written (e.g. "I. ricinus", "Hyalomma spp."); "level": "species", "genus" or "complex".
- "status": "present" or "absent".
- "life_stage": one of {STAGES}.
- "count": integer number of ticks as written for this record, or null; "count_as_written": the count phrase (<= 8 words).
- "place": the most precise place name as written (site, village, park, farm, district), or "";
  "admin": the province / state / county as written, or ""; "country": ISO 3166 alpha-3 of where it was collected,
  or "" if the text does not make it clear.
- "lat", "lon": decimal degrees ONLY if the text gives coordinates for this place (convert degrees-minutes-seconds;
  south and west are negative), else null; "coords_as_written": the coordinates as written, or "".
- "elevation_m": number as written for this place, or null.
- "date_from", "date_to": the collection date or period as "YYYY", "YYYY-MM" or "YYYY-MM-DD", only as precise as the
  text; same value twice for a single date; "date_precision": one of {PRECISION}; "date_as_written": as written.
- "protocol": one of {PROTOCOLS}; "host": host species or group as written when collected from hosts, else "".
- "habitat": habitat as written for this place (e.g. "mixed forest", "pasture"), or "".
- "evidence": "Table n" or the shortest exact text (<= 25 words) that gives this record.
Empty list when the paper reports no field collection of ticks. Before answering, check: every name, number,
coordinate and date you return is written in the text; otherwise use null or "".
"""


def message_occ(batch: list[dict]) -> str:
    return X.message_facts(batch)


def _date(x) -> str:
    v = G.S(x).strip()
    m = re.fullmatch(r"((?:18|19|20)\d\d)(?:-(0[1-9]|1[0-2])(?:-(0[1-9]|[12]\d|3[01]))?)?", v)
    return v if m else ""


def _coord(x, lim: float):
    v = X._float(x)
    return round(v, 5) if v is not None and abs(v) <= lim else None


def validate_occ(o: dict) -> dict | None:
    if not isinstance(o, dict):
        return None
    out = []
    for r in X._list(o.get("occurrences")):
        if not isinstance(r, dict) or not G.S(r.get("species")).strip():
            continue
        lat, lon = _coord(r.get("lat"), 90), _coord(r.get("lon"), 180)
        if lat is None or lon is None or (lat == 0 and lon == 0):
            lat = lon = None
        d1, d2 = _date(r.get("date_from")), _date(r.get("date_to"))
        d2 = d2 or d1
        if d1 and d2 and d2 < d1:
            d1, d2 = d2, d1
        cnt = X._int(r.get("count"))
        out.append({
            "species": G.S(r.get("species")).strip(),
            # no level from the model: take what the written name can support, never "species" by default
            "level": X._enum(r.get("level"), ["species", "genus", "complex"],
                             TX.level_from_name(G.S(r.get("species")), default="genus")),
            "status": "absent" if G.S(r.get("status")).strip().lower() == "absent" else "present",
            "life_stage": X._enum(r.get("life_stage"), STAGES, "not_stated"),
            "count": cnt if cnt is None or cnt >= 0 else None,
            "count_as_written": G.S(r.get("count_as_written")).strip(),
            "place": G.S(r.get("place")).strip(), "admin": G.S(r.get("admin")).strip(),
            "country": X._iso3(r.get("country")),
            "lat": lat, "lon": lon, "coords_as_written": G.S(r.get("coords_as_written")).strip() if lat is not None else "",
            "elevation_m": X._float(r.get("elevation_m")) if (X._float(r.get("elevation_m")) or -1) >= 0 and
            (X._float(r.get("elevation_m")) or 0) <= 6500 else None,
            "date_from": d1, "date_to": d2,
            "date_precision": X._enum(r.get("date_precision"), PRECISION, "not_stated") if d1 else "not_stated",
            "date_as_written": G.S(r.get("date_as_written")).strip(),
            "protocol": X._enum(r.get("protocol"), PROTOCOLS, "not_stated"),
            "host": G.S(r.get("host")).strip(), "habitat": G.S(r.get("habitat")).strip(),
            "evidence": G.S(r.get("evidence")).strip()})
        if out[-1]["status"] == "absent":
            out[-1]["count"] = 0 if out[-1]["count"] in (None, 0) else out[-1]["count"]
    return {"occurrences": out}


def table(answers: dict, sample: pd.DataFrame | None = None) -> pd.DataFrame:
    par = sample.set_index("oa_id")["parser"].to_dict() if sample is not None and "parser" in sample else {}
    rows = [{"oa_id": w, "parser": par.get(w, ""), "n": i + 1, **r}
            for w, o in answers.items() for i, r in enumerate((o or {}).get("occurrences") or [])]
    cols = ["oa_id", "parser", "n", "species", "level", "status", "life_stage", "count", "count_as_written", "place",
            "admin", "country", "lat", "lon", "coords_as_written", "elevation_m", "date_from", "date_to",
            "date_precision", "date_as_written", "protocol", "host", "habitat", "evidence"]
    d = pd.DataFrame(rows, columns=cols)        # identical records are kept: two dogs with 9 ticks each are 2 records
    d["taxon_group"] = d.species.map(taxon_group)
    return d.reset_index(drop=True)


TICK_GENERA = ["ixodes", "amblyomma", "dermacentor", "rhipicephalus", "boophilus", "hyalomma", "haemaphysalis", "argas",
               "ornithodoros", "otobius", "carios", "alectorobius", "antricola", "nothoaspis", "bothriocroton", "nosomma",
               "margaropus", "rhipicentor", "cosmiomma", "anomalohimalaya", "nuttalliella", "anocentor", "aponomma",
               "persicargas", "ogadenus", "chiropterargas", "alveonasus", "pavlovskyella", "compluriscutula",
               "cornupalpatum", "deinocroton", "khimaira", "robertsalia", "ixodiphagus_no"]
_GENERIC = re.compile(r"^(unknown|unidentified|un-?identified|ticks?|ixodid(ae|s)?|argasid(ae|s)?|hard ticks?|soft ticks?|"
                      r"blacklegged|immature|larvae|nymphs|adults|spp?\.?)\b", re.I)


def taxon_group(name: str) -> str:
    """'tick' (a tick genus, its abbreviation, or a misspelling of one: 'Ambylomma', 'Riphicephalus'), 'unidentified'
    ('tick', 'Unknown larvae', 'blacklegged') or 'non_tick' (fleas, lice, mites: Pulex, Ctenocephalides...)."""
    import difflib
    n = G.S(name).strip()
    if not n or _GENERIC.match(n):
        return "unidentified"
    first = re.split(r"[\s(/]", n)[0].strip(".").lower()
    if re.fullmatch(r"[a-z]{1,3}", first) and re.match(r"^[A-Z][a-z]{0,2}\.|^[A-Z]\s?\(", n):
        return "tick"                             # abbreviation: I. / Hy. / Hae. / R (B). -- the paper is about ticks
    if first in TICK_GENERA or difflib.get_close_matches(first, TICK_GENERA, n=1, cutoff=0.8):
        return "tick"
    return "non_tick"


# rough latitude / longitude signs of countries that lie entirely in one hemisphere (for a sign check)
_SOUTH = {"ARG", "AUS", "BWA", "CHL", "LSO", "MDG", "MOZ", "NAM", "NZL", "PRY", "SWZ", "URY", "ZAF", "ZMB", "ZWE", "MWI",
          "AGO", "BOL", "PER", "TZA", "BDI", "RWA"}
_NORTH = {"USA", "CAN", "MEX", "RUS", "CHN", "JPN", "KOR", "IRN", "TUR", "PAK", "IND", "EGY", "DZA", "MAR", "TUN", "NGA",
          "ETH", "SDN", "SEN", "MLI", "NER", "BFA", "GHA", "CIV", "BEN", "TGO", "IRQ", "SAU", "YEM", "THA", "VNM", "MNG",
          "KAZ", "KGZ", "UZB", "AFG"} | {"AUT", "BEL", "BGR", "CHE", "CZE", "DEU", "DNK", "ESP", "EST", "FIN", "FRA", "GBR",
          "GRC", "HRV", "HUN", "IRL", "ISL", "ITA", "LTU", "LVA", "NLD", "NOR", "POL", "PRT", "ROU", "SRB", "SVK", "SVN",
          "SWE", "UKR", "BLR", "MDA", "BIH", "MKD", "ALB", "MNE", "LUX"}
_WEST = {"USA", "CAN", "MEX", "BRA", "ARG", "CHL", "COL", "PER", "BOL", "URY", "PRY", "VEN", "ECU", "CUB", "PAN", "CRI",
         "GTM", "HND", "NIC", "SLV"}
_EAST = {"RUS", "CHN", "JPN", "KOR", "IND", "PAK", "IRN", "AUS", "NZL", "THA", "VNM", "KEN", "TZA", "UGA", "ETH", "ZAF",
         "EGY", "TUR", "POL", "DEU", "ITA", "CZE", "SVK", "HUN", "ROU", "BGR", "GRC", "MNG", "KAZ", "MOZ", "ZWE", "ZMB"}


def checks(occ: pd.DataFrame, texts: dict[str, str], pub_years: dict | None = None,
           rule_coords: dict | None = None) -> pd.DataFrame:
    """Adds per record: species_in_text, count_in_text (count written; absences and nulls pass), coords_in_rules
    (within 0.02 deg of a coordinate the rule-based extractor found in the same paper), coords_sign_ok
    (hemisphere consistent with the country), year_in_text, year_ok (not after the publication year)."""
    T = {w: F._gnorm(t) for w, t in texts.items()}
    N = {w: X._numbers(t) for w, t in texts.items()}
    rc = rule_coords if rule_coords is not None else {w: X._coords(t) for w, t in texts.items()}
    d = occ.copy()
    def named(w, s):
        t, g = T.get(w, ""), F._gnorm(s).split()
        return bool(F._name_in(s, t) or (g and g[0] in t.split()))
    d["species_in_text"] = [named(w, s) for w, s in zip(d.oa_id, d.species)]
    d["count_in_text"] = [c is None or pd.isna(c) or int(c) == 0 or int(c) in N.get(w, set())
                          for w, c in zip(d.oa_id, d["count"])]

    def near(w, la, lo):
        if la is None or pd.isna(la):
            return None
        return any(abs(c["lat"] - la) < .02 and abs(c["lon"] - lo) < .02 for c in rc.get(w, []))
    d["coords_in_rules"] = [near(w, la, lo) for w, la, lo in zip(d.oa_id, d.lat, d.lon)]

    def sign(c, la, lo):
        if la is None or pd.isna(la) or not c:
            return None
        return not ((c in _SOUTH and la > 0) or (c in _NORTH and la < 0) or (c in _WEST and lo > 0) or (c in _EAST and lo < 0))
    d["coords_sign_ok"] = [sign(c, la, lo) for c, la, lo in zip(d.country, d.lat, d.lon)]
    yr = lambda x: int(x[:4]) if G.S(x)[:4].isdigit() else None
    d["year_in_text"] = [None if yr(a) is None else str(yr(a)) in G.S(texts.get(w, "")) for w, a in zip(d.oa_id, d.date_from)]
    py = pub_years or {}
    d["year_ok"] = [None if yr(b) is None or not py.get(w) else yr(b) <= int(py[w]) for w, b in zip(d.oa_id, d.date_to)]
    return d


def summary(d: pd.DataFrame) -> pd.DataFrame:
    grp = d.taxon_group.value_counts().to_dict() if "taxon_group" in d else {}
    if "taxon_group" in d:
        d = d[d.taxon_group.eq("tick")]
    p = d[d.status.eq("present")]
    share = lambda s: round(float(s.mean()), 3) if len(s) else None
    rows = {"records (ticks)": len(d), "set aside: unidentified": grp.get("unidentified", 0),
            "set aside: not ticks": grp.get("non_tick", 0), "papers": d.oa_id.nunique(),
            "absences": int(d.status.eq("absent").sum()),
            "with species level": share(p.level.eq("species")), "with count": share(p["count"].notna()),
            "with place": share(p.place.ne("")), "with country": share(p.country.ne("")),
            "with coordinates": share(p.lat.notna()), "with date": share(p.date_from.ne("")),
            "date at month or day": share(p.date_precision.isin(["month", "day"])),
            "with life stage": share(p.life_stage.ne("not_stated")), "with host": share(p.host.ne(""))}
    if "species_in_text" in d:
        rows.update({"species written in text": share(d.species_in_text.astype(bool)),
                     "count written in text": share(d.count_in_text.astype(bool)),
                     "coords also found by rules": share(d.coords_in_rules.dropna().astype(bool)),
                     "coords hemisphere ok": share(d.coords_sign_ok.dropna().astype(bool)),
                     "year written in text": share(d.year_in_text.dropna().astype(bool)),
                     "year not after publication": share(d.year_ok.dropna().astype(bool))})
    return pd.Series(rows, name="value").to_frame()


def _iso2(c: str) -> str:
    try:
        import pycountry
        return pycountry.countries.get(alpha_3=c).alpha_2 if c else ""
    except Exception:
        return ""


def to_dwc(d: pd.DataFrame, sample: pd.DataFrame | None = None, public: bool = True) -> pd.DataFrame:
    """Darwin Core occurrence table. basisOfRecord = MaterialCitation (material cited in a publication); eventDate
    as ISO 8601 (a range 'from/to' when the dates differ); references = DOI of the paper. Public: no evidence quote."""
    doi = sample.set_index("oa_id")["oa_doi"].to_dict() if sample is not None and "oa_doi" in sample else {}
    if "taxon_group" in d:
        d = d[d.taxon_group.eq("tick")]
    d = d.copy()
    remark = pd.Series("", index=d.index)
    if "coords_sign_ok" in d:                    # coordinates as published fall in the wrong hemisphere for the country
        bad = d.coords_sign_ok.eq(False)
        remark[bad] = "coordinates as published do not fall in the stated country; kept as verbatimCoordinates only"
        miss = bad & d.coords_as_written.fillna("").eq("")
        d.loc[miss, "coords_as_written"] = [f"{a}, {b}" for a, b in zip(d.loc[miss, "lat"], d.loc[miss, "lon"])]
        d.loc[bad, ["lat", "lon"]] = None
    ev = [a if a == b else f"{a}/{b}" if a else "" for a, b in zip(d.date_from, d.date_to)]
    stage = d.life_stage.map(lambda s: {"female": "adult", "male": "adult", "not_stated": ""}.get(s, s))
    sex = d.life_stage.map(lambda s: s if s in ("female", "male") else "")
    out = pd.DataFrame({
        "occurrenceID": "gtra:" + d.oa_id + ":" + d["n"].astype(str), "basisOfRecord": "MaterialCitation",
        "scientificName": d["scientificName"] if "scientificName" in d else d.species.map(full_name),
        "taxonID": d["taxonID"] if "taxonID" in d else "",
        "verbatimIdentification": d.species,
        "identificationQualifier": d["identificationQualifier"] if "identificationQualifier" in d else "",
        "taxonRank": d.level.where(d.get("identificationQualifier", pd.Series("", index=d.index)).eq("")
                                   & ~d.get("name_method", pd.Series("", index=d.index)).isin(["genus_fallback", "reviewed_genus"]), "genus"),
        "identificationRemarks": d["identificationRemarks"] if "identificationRemarks" in d else "", "occurrenceStatus": d.status,
        "lifeStage": stage, "sex": sex, "individualCount": d["count"].astype("Int64"),
        "locality": d.place, "stateProvince": d.admin, "countryCode": d.country.map(_iso2),
        "decimalLatitude": d.lat, "decimalLongitude": d.lon, "verbatimCoordinates": d.coords_as_written,
        "georeferenceRemarks": remark,
        "minimumElevationInMeters": d.elevation_m, "maximumElevationInMeters": d.elevation_m,
        "eventDate": ev, "verbatimEventDate": d.date_as_written, "samplingProtocol": d.protocol.replace("not_stated", ""),
        "associatedTaxa": d.host.map(lambda h: f"host: {h}" if h else ""), "habitat": d.habitat,
        "references": d.oa_id.map(lambda w: f"https://doi.org/{doi[w]}" if doi.get(w) else f"https://openalex.org/{w}")})
    if not public:
        out["gtra_evidence"] = d.evidence.values
    return out


def review_sheet(d: pd.DataFrame, sample: pd.DataFrame, path, n_papers: int = 30, seed: int = 17) -> pd.DataFrame:
    ids = pd.Series(sorted(d.oa_id.unique()))
    ids = set(ids.sample(min(n_papers, len(ids)), random_state=seed)) if len(ids) else set()
    t = sample.set_index("oa_id")
    x = d[d.oa_id.isin(ids)].copy()
    x.insert(1, "title", x.oa_id.map(lambda w: G.S(t.loc[w, "oa_title"]) if w in t.index else ""))
    x["correct"], x["fix"] = "", ""
    try:
        old = pd.read_excel(path, sheet_name="review", dtype=str).fillna("")
        key = lambda z: list(zip(z.oa_id.astype(str), z.species.astype(str), z.place.astype(str), z.date_from.astype(str),
                                 z.life_stage.astype(str)))
        typed = {k: r for k, r in zip(key(old), old.to_dict("records")) if r.get("correct", "").strip()}
        for i, k in zip(x.index, key(x.astype({"date_from": str}))):
            if k in typed:
                x.loc[i, "correct"], x.loc[i, "fix"] = typed[k].get("correct", ""), typed[k].get("fix", "")
    except Exception:
        pass
    with pd.ExcelWriter(path) as xw:
        x.to_excel(xw, sheet_name="review", index=False)
        pd.DataFrame({"how to fill": [
            "One row per occurrence record. correct: yes = species, place, date, stage and count are as the paper "
            "reports them for ticks collected by this study; no = wrong or not a field record of this study (say what "
            "in 'fix'); unsure. Also note in 'fix' records the paper reports but that are missing for that paper."]}
        ).to_excel(xw, sheet_name="instructions", index=False)
    return x


def full_name(species: str, text: str = "") -> str:
    """'I. ricinus' -> 'Ixodes ricinus', 'Hy. dromeddari' -> 'Hyalomma dromeddari', 'R (B). microplus' ->
    'Rhipicephalus microplus', 'Ambylomma americanum' -> 'Amblyomma americanum'. An abbreviation is expanded with the
    tick genus of the same paper that starts with those letters and is written in full in the text (or, if the text
    names none, the only tick genus starting with them). Other names are returned unchanged."""
    import difflib
    n = re.sub(r"\s+", " ", G.S(species)).strip()
    n = re.sub(r"\s*\((?:Boophilus|B\.?)\)\.?\s*", " ", n).strip()           # subgenus: R. (B.) microplus -> R. microplus
    n = re.sub(r"^([A-Z][a-z]{0,3})(?<!\.)\s(?=[a-z])", r"\1. ", n) if re.match(r"^[A-Z][a-z]{0,1}\s[a-z]", n) else n
    n = re.sub(r"^(\S+\.?\s)([A-Z])([a-z]+)", lambda m: m.group(1) + m.group(2).lower() + m.group(3), n)  # Rh. Sanguineus
    m = re.match(r"^([A-Z][a-z]{0,3})\.\s*([a-z].*)$", n)
    if m:
        pre, rest = m.group(1).lower(), m.group(2)
        cands = [g for g in TICK_GENERA if g.startswith(pre)]
        if pre == "b" and "boophilus" in cands:
            cands = ["rhipicephalus"]                    # Boophilus is a subgenus of Rhipicephalus
            rest = rest
        written = [g for g in cands if re.search(rf"\b{g}\b", G.S(text), re.I)]
        ep = rest.split()[-1] if re.match(r"^[a-z]\.\s", rest) else rest.split()[0]     # H. m. marginatum
        pick = written if len(written) == 1 else cands if len(cands) == 1 else \
            [g for g in written if re.search(rf"\b{g}\s+(?:\w+\s+)?{re.escape(ep)}", G.S(text), re.I)]
        return f"{pick[0].capitalize()} {rest}" if len(pick) == 1 else n
    w = n.split(" ", 1)
    if len(w) == 2 and w[0].lower() == "boophilus":
        return f"Rhipicephalus {w[1]}"
    if len(w) == 2 and w[0].lower() not in TICK_GENERA:
        close = difflib.get_close_matches(w[0].lower(), TICK_GENERA, n=1, cutoff=0.8)
        if close:
            return f"{close[0].capitalize()} {w[1]}"
    return n


def _from_known(name: str, known: list[str]) -> str:
    m = re.match(r"^([A-Z][a-z]{0,3})\.\s*(?:[a-z]\.\s*)?([a-z-]+)", name)
    if not m:
        return name
    hit = {k.strip().lower() for k in known
           if re.match(rf"^{m.group(1)}[a-z]+\s+(?:\w+\s+)?{re.escape(m.group(2))}\b", k.strip(), re.I)}
    return (lambda k: k[0].upper() + k[1:])(hit.pop()) if len(hit) == 1 else name


def scientific_names(d: pd.DataFrame, texts: dict[str, str], resolver=None, known: dict | None = None,
                     gbif=None) -> pd.DataFrame:
    """Adds scientificName (abbreviation expanded, genus spelling fixed; an abbreviation still ambiguous is matched
    to a full name of the same paper from `known` = {oa_id: [tick names of the entity answer]}; with a
    taxa_lexicon.Resolver: the accepted name and taxonID) to an occurrence table."""
    d = d.copy()
    known = known or {}
    d["scientificName"] = [_from_known(full_name(s, texts.get(w, "")), known.get(w, []))
                           for w, s in zip(d.oa_id, d.species)]
    # corpus-wide fallback: an epithet written in full with only one genus of that initial anywhere in the corpus
    full = [n for n in list(d.scientificName) + [k for v in known.values() for k in v]
            if re.match(r"^[A-Za-z]{4,}\s+[a-z-]{3,}", G.S(n).strip())]
    gen_of = {}
    for n in full:
        g_, ep = G.S(n).strip().lower().split()[:2]
        if g_ in TICK_GENERA:
            gen_of.setdefault((g_[0], ep), set()).add(g_)
    def corpus(n):
        m = re.match(r"^([A-Z])[a-z]{0,3}\.\s*(?:[a-z]\.\s*)?([a-z-]+)(.*)$", n)
        if not m:
            return n
        gs = gen_of.get((m.group(1).lower(), m.group(2)), set())
        return f"{gs.pop().capitalize()} {m.group(2)}{m.group(3)}" if len(gs) == 1 else n
    d["scientificName"] = d.scientificName.map(corpus)
    d["identificationQualifier"] = [qualifier(f) for f in d.scientificName] if len(d) else []
    d["taxonID"] = ""
    if resolver is not None and len(d):
        pool = _pool(d, known)
        tick = d.taxon_group.eq("tick") if "taxon_group" in d else pd.Series(True, index=d.index)
        res = {n: resolve(n, resolver, pool, gbif) for n in d.scientificName[tick].unique()}   # fleas etc.: not looked up
        orig = list(d.scientificName[tick])
        d.loc[tick, "scientificName"] = [res[n][0] for n in orig]
        d.loc[tick, "taxonID"] = [res[n][1] for n in orig]
    d["name_method"] = d.taxonID.map(_method)
    return d


def _method(t: str) -> str:
    return "ncbi" if G.S(t).startswith("NCBI") else "gbif" if G.S(t).startswith("GBIF") else "unmatched"


_QUAL = re.compile(r"\b(?:sp\.?|spp\.?)?\s*(?:near|nr\.?|cf\.?|aff\.?)\s+[a-z]+.*$|\s+sp\.?\s+(?:nov\.?|[A-Z0-9][\w-]*).*$")


def qualifier(name: str) -> str:
    """'sp. near warburtoni', 'cf. ricinus', 'sp. nov.', 'sp. A' -> the identificationQualifier; '' otherwise."""
    n = G.S(name).strip()
    m = _QUAL.search(n) if " " in n else None
    return m.group(0).strip() if m else ""


_NOT_EPITHET = {"sp", "spp", "spec", "species", "group", "complex", "near", "cf", "aff", "larvae", "nymphs", "s", "l", "sl",
                "sensu", "lato", "stricto"}


def _epithets(n: str) -> list[str]:
    rest = G.S(n).strip().split(" ", 1)[1].lower() if " " in G.S(n).strip() else ""
    return [x for x in re.findall(r"[a-z]+", rest) if x not in _NOT_EPITHET and len(x) >= 3]


def _wants_species(n: str) -> bool:
    return bool(_epithets(n))


def _pool(d: pd.DataFrame, known: dict) -> list[str]:
    return sorted({G.S(n) for n in d.scientificName} | {G.S(k) for v in (known or {}).values() for k in v})


_RES_CACHE: dict = {}


def _species_hit(name: str, resolver):
    key = (id(resolver), name)
    if key not in _RES_CACHE:
        hits = [h for h in resolver.resolve_name(name) if h.get("facet") in ("tick_taxa", "ticks", "tick")]
        _RES_CACHE[key] = hits[0] if hits else None
    return _RES_CACHE[key]


def _is_species_level(h) -> bool:
    return bool(h) and (G.S(h.get("level")) in ("species", "subspecies", "complex") or
                        G.S(h.get("rank")) in ("species", "subspecies", "species group", "species subgroup"))


def resolve(name: str, resolver, pool: list[str] | None = None, gbif=None) -> tuple[str, str]:
    """Accepted name and NCBI taxonID for one occurrence name. A species name is never resolved to its genus: an
    ambiguous abbreviation ('H. sulcata') is tried with every tick genus of that initial and kept only if exactly
    one is a known species (Haemaphysalis sulcata); a misspelt epithet ('Hyalomma dromeddari', 'Rh. decolaratus') is
    matched to the closest known species of the same genus (similarity >= 0.85) among `pool` (names of the corpus).
    A species name NCBI does not know is then looked up in the GBIF Backbone (`gbif`, a GbifNames): accepted only
    for an exact / very close match among ticks (Ixodida), taxonID "GBIF:<key>". Otherwise the name stays as
    written with no taxonID, to be checked by hand."""
    import difflib
    n = G.S(name).strip()
    fmt = lambda h, fallback: (h.get("name") or fallback, f"NCBI:txid{h['taxid']}" if h.get("taxid") else "")
    if re.fullmatch(r"(?i)boophilus(\s+spp?\.?)?", n):
        n = "Rhipicephalus"
    if qualifier(n):                                         # "Rhipicephalus sp. near warburtoni": the genus
        h = _species_hit(n.split()[0], resolver)
        return fmt(h, n.split()[0]) if h else (n, "")
    m = re.match(r"^([A-Z][a-z]{0,3})\.\s*(.+)$", n)
    if m:                                                    # still abbreviated: try each genus of that initial
        tries = [f"{g.capitalize()} {m.group(2)}" for g in TICK_GENERA if g.startswith(m.group(1).lower())]
        ok = {r for r in (resolve(t, resolver, pool, gbif) for t in tries) if r[1]}
        return ok.pop() if len(ok) == 1 else (n, "")
    sub = re.match(r"^([A-Z][a-z]+)\s+[a-z]\.\s*([a-z]{3,})$", n)          # Hyalomma m. marginatum
    if sub:
        for t in (f"{sub.group(1)} {sub.group(2)} {sub.group(2)}", f"{sub.group(1)} {sub.group(2)}"):
            h = _species_hit(t, resolver)
            if _is_species_level(h):
                return fmt(h, t)
    h = _species_hit(n, resolver)
    if not _wants_species(n):
        return fmt(h, n) if h else (n, "")
    if _is_species_level(h):
        return fmt(h, n)
    g, ep = n.split()[0].lower(), _epithets(n)[0]
    cands = {}
    for p in pool or []:
        w = G.S(p).strip().split()
        if len(w) >= 2 and w[0].lower() == g and w[1].lower() != ep and re.fullmatch(r"[a-z]+", w[1].lower()):
            cands[w[1].lower()] = f"{w[0].capitalize()} {w[1].lower()}"
    close = difflib.get_close_matches(ep, list(cands), n=1, cutoff=0.85)
    if close:
        h2 = _species_hit(cands[close[0]], resolver)
        if _is_species_level(h2):
            return fmt(h2, cands[close[0]])
    if gbif is not None:
        g2 = gbif(n)
        if g2:
            return g2["name"], f"GBIF:{g2['key']}"
    return n, ""


# --- LLM help for names the code cannot settle (accepted only when NCBI / the lexicon confirms the suggestion) ---
OCC_NAMES_VERSION = "gtra-occurrence-names-v2"     # v2: choose among the closest valid names (NCBI + GBIF)
OCC_NAMES_PROMPT = """You help identify tick species names written in tick research papers. Each item has the NAME as
written in one paper (often abbreviated, e.g. "H. sulcata", or misspelt, e.g. "Hyalomma dromeddari"), the paper's
TITLE and COUNTRY, the FULL TICK NAMES that paper writes elsewhere, the TEXT around the name, and CANDIDATES: the
valid tick species (from NCBI and GBIF) whose names are closest to it.

For each item decide which taxon the authors mean, using the paper's own full names, its region and the hosts.
- If one CANDIDATE is clearly the taxon meant, give it in "choice", copied exactly as listed.
- If none fits but you are sure of the accepted name, give it in "name" (genus in full, current spelling).
- Otherwise leave both empty. Never choose a candidate only because its spelling is close: it must fit the context
  (region, host, the paper's other names). Keep the authors' level: a subspecies stays a subspecies, "sp." the genus.

Return ONLY a JSON array, one object per item, in order: {"i": item number, "choice": a candidate or "",
"name": "" or the accepted name, "confidence": "high" | "medium" | "low", "reason": <= 20 words}."""


def occ_names_message(batch: list[dict]) -> str:
    return "Items:\n\n" + "\n\n".join(
        f"{i}. NAME: {G.S(r.get('name'))}\nTITLE: {G.S(r.get('title'))[:250]}\nCOUNTRY: {G.S(r.get('country'))}\n"
        f"FULL TICK NAMES IN THIS PAPER: {G.S(r.get('known'))[:400]}\nTEXT: {G.S(r.get('context'))[:700]}\n"
        f"CANDIDATES: {G.S(r.get('candidates')) or '(none)'}"
        for i, r in enumerate(batch, 1))


def occ_names_validate(o: dict) -> dict | None:
    if not isinstance(o, dict):
        return None
    c = G.S(o.get("confidence")).strip().lower()
    return {"choice": re.sub(r"\s+", " ", G.S(o.get("choice"))).strip()[:120],
            "name": re.sub(r"\s+", " ", G.S(o.get("name"))).strip()[:120],
            "confidence": c if c in ("high", "medium", "low") else "low", "reason": G.S(o.get("reason"))[:200]}


def _context(name: str, text: str, width: int = 300) -> str:
    t = G.S(text)
    ep = (_epithets(name) or [G.S(name).split()[-1] if G.S(name).split() else ""])[-1]
    m = re.search(re.escape(ep[:6]), t, re.I) if ep else None
    return t[max(0, m.start() - width):m.end() + width].replace("\n", " ") if m else ""


def name_queue(d: pd.DataFrame, texts: dict[str, str], sample: pd.DataFrame | None = None,
               known: dict | None = None, resolver=None, gbif=None) -> pd.DataFrame:
    """One row per (paper, tick name) still without a taxonID after scientific_names(): what the LLM is asked."""
    import hashlib
    x = d[d.taxon_group.eq("tick") & d.taxonID.eq("")][["oa_id", "scientificName", "country"]].drop_duplicates(["oa_id", "scientificName"])
    tt = sample.set_index("oa_id")["oa_title"].to_dict() if sample is not None else {}
    rows = [{"oa_id": "OCCNAME-" + hashlib.sha1(f"{w}|{n}".encode()).hexdigest()[:12], "paper": w, "name": n,
             "title": tt.get(w, G.S(texts.get(w, "")).split("\n", 1)[0]), "country": c,
             "known": "; ".join(sorted({G.S(k) for k in (known or {}).get(w, []) if len(G.S(k).split()) >= 2})[:25]),
             "context": _context(n, texts.get(w, "")),
             "candidates": " | ".join(candidates(n, resolver, gbif))} for w, n, c in x.itertuples(index=False)]
    return pd.DataFrame(rows, columns=["oa_id", "paper", "name", "title", "country", "known", "context", "candidates"])


def apply_llm_names(d: pd.DataFrame, queue: pd.DataFrame, answers: dict, resolver,
                    pool: list[str] | None = None, gbif=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Takes an LLM suggestion only if the resolver confirms it as a tick taxon at the level asked (a species for a
    species name): scientificName / taxonID set, name_method = 'llm+ncbi'. Returns the table and the decisions
    (one row per queued name: suggestion, confidence, reason, accepted, resolved name)."""
    d = d.copy()
    if "name_method" not in d:
        d["name_method"] = d.taxonID.map(_method)
    rows = []
    for q in queue.itertuples(index=False):
        a = answers.get(q.oa_id) or {}
        cands = [c.strip() for c in G.S(getattr(q, "candidates", "")).split("|") if c.strip()]
        choice = G.S(a.get("choice")).strip()
        sug = choice if choice in cands else G.S(a.get("name"))          # a choice outside the list is ignored
        name, tid = resolve(sug, resolver, pool, gbif) if sug and a.get("confidence") in ("high", "medium") else ("", "")
        if sug and choice in cands and not tid and gbif is not None:     # a GBIF / COL name NCBI lacks
            g2 = gbif(sug) or gbif.listed(sug)
            name, tid = (g2["name"], f"GBIF:{g2['key']}") if g2 else (name, tid)
        ok = bool(tid) and (not _wants_species(q.name) or _wants_species(name))
        # the LLM is sure it is not a tick (flea, louse, mite, ked...): set the records aside (listed for you to confirm)
        aside = (not ok and bool(sug) and a.get("confidence") == "high" and taxon_group(sug) == "non_tick"
                 and taxon_group(q.name) != "unidentified")
        rows.append({"paper": q.paper, "name": q.name, "candidates": " | ".join(cands), "suggested": sug,
                     "from_candidates": bool(sug) and sug == choice and choice in cands, "confidence": a.get("confidence", ""),
                     "reason": a.get("reason", ""), "accepted": ok, "resolved": name if ok else "", "taxonID": tid if ok else "",
                     "set_aside": aside})
        if aside:
            m = d.oa_id.eq(q.paper) & d.scientificName.eq(q.name)
            d.loc[m, ["taxon_group", "name_method"]] = ["non_tick", "llm_not_tick"]
        if ok:
            m = d.oa_id.eq(q.paper) & d.scientificName.eq(q.name)
            d.loc[m, ["scientificName", "taxonID", "name_method"]] = [name, tid, "llm+" + _method(tid)]
    return d, pd.DataFrame(rows)



class GbifNames:
    """Name check against the GBIF Backbone Taxonomy (includes Catalogue of Life; free, no key), cached in a JSON
    file. A hit is kept only for an exact or very close match (confidence >= 90) at species / subspecies rank among
    ticks (order Ixodida); synonyms give their accepted species. Calling with a name returns {"name", "key", "rank"}
    or None."""
    URL = "https://api.gbif.org/v1/species/match"

    def __init__(self, cache_path=None, fetch=None, fetch_list=None):
        import json
        from pathlib import Path
        self.path = Path(cache_path) if cache_path else None
        self.cache = json.loads(self.path.read_text()) if self.path and self.path.exists() else {}
        self.fetch = fetch or self._get
        self.fetch_list = fetch_list

    def _get(self, name: str) -> dict:
        import requests
        r = requests.get(self.URL, params={"name": name, "class": "Arachnida", "strict": "false"}, timeout=30)
        return r.json() if r.ok else {}

    BACKBONE = "d7dddbf4-2cf0-4f39-9b2a-bb099caae36c"           # GBIF Backbone Taxonomy
    COL = "7ddf754f-d193-4cc9-b351-99906754a03b"                # Catalogue of Life checklist
    OK_STATUS = ("ACCEPTED", "SYNONYM", "HETEROTYPIC_SYNONYM", "HOMOTYPIC_SYNONYM")

    def _list(self, genus: str) -> list[dict]:
        import requests
        out = []
        for ds in (self.BACKBONE, self.COL):
            off = 0
            while off < 3000:
                r = requests.get("https://api.gbif.org/v1/species/search", timeout=30,
                                 params={"q": genus, "rank": "SPECIES", "datasetKey": ds, "limit": 1000, "offset": off})
                j = r.json() if r.ok else {}
                out += [{"name": x.get("canonicalName"), "key": x.get("acceptedKey") or x.get("key"),
                         "accepted": x.get("accepted") or x.get("canonicalName"), "status": x.get("taxonomicStatus"),
                         "genus": x.get("genus"), "order": x.get("order"), "dataset": "backbone" if ds == self.BACKBONE else "col"}
                        for x in j.get("results", [])]
                if j.get("endOfRecords", True):
                    break
                off += 1000
        return out

    def genus_species(self, genus: str) -> list[str]:
        """Accepted and synonym species names of one tick genus in the GBIF Backbone and the Catalogue of Life
        (cached). Misapplied, doubtful and other checklists' names are left out."""
        return sorted(self._entries(genus))

    def _entries(self, genus: str) -> dict:
        k = f"__genus2__:{genus.capitalize()}"
        if k not in self.cache:
            self.cache[k] = (self.fetch_list or self._list)(genus.capitalize())
            if self.path:
                import json
                self.path.write_text(json.dumps(self.cache))
        out = {}
        for x in self.cache[k]:
            n = G.S(x.get("name"))
            w = n.split()
            if len(w) == 2 and w[0].lower() == genus.lower() and re.fullmatch(r"[a-z-]+", w[1]) \
                    and G.S(x.get("order")) in ("Ixodida", "") and G.S(x.get("status")) in self.OK_STATUS:
                out.setdefault(n, x)
        return out

    def listed(self, name: str) -> dict | None:
        """An exact name from the genus lists (Backbone or Catalogue of Life): {"name", "key"}; synonyms give the
        accepted name when the list carries it."""
        w = G.S(name).split()
        x = self._entries(w[0]).get(G.S(name).strip()) if len(w) == 2 else None
        if not x:
            return None
        acc = G.S(x.get("accepted")).split(" ")
        return {"name": " ".join(acc[:2]) if len(acc) >= 2 and x.get("status") != "ACCEPTED" else G.S(name).strip(),
                "key": x.get("key")}

    def __call__(self, name: str) -> dict | None:
        n = G.S(name).strip()
        if not n:
            return None
        if n not in self.cache:
            self.cache[n] = self.fetch(n) or {}
            if self.path:
                import json
                self.path.write_text(json.dumps(self.cache))
        j = self.cache[n]
        if G.S(j.get("order")) != "Ixodida" or j.get("matchType") not in ("EXACT", "FUZZY") or \
                int(j.get("confidence") or 0) < 90 or G.S(j.get("rank")) not in ("SPECIES", "SUBSPECIES"):
            return None
        if G.S(j.get("status")) == "ACCEPTED":
            return {"name": G.S(j.get("canonicalName") or j.get("scientificName")), "key": j.get("usageKey"),
                    "rank": j.get("rank")}
        return {"name": G.S(j.get("species") or j.get("canonicalName")), "key": j.get("acceptedUsageKey") or j.get("speciesKey")
                or j.get("usageKey"), "rank": j.get("rank")}


REVIEW_DECISIONS = ["use_suggested", "use_corrected_name", "genus_only", "keep_as_written"]


def names_review_sheet(d: pd.DataFrame, decisions: pd.DataFrame, queue: pd.DataFrame, path) -> pd.DataFrame:
    """Excel sheet of the names to check by hand: every tick name still without a taxon, and every LLM suggestion
    accepted with only medium confidence. Columns to fill: decision (use_suggested / use_corrected_name /
    genus_only / keep_as_written) and corrected_name. What you typed is kept when the sheet is rebuilt, and
    apply_names_review() applies it in every rerun."""
    dec = decisions if decisions is not None and len(decisions) else pd.DataFrame(
        columns=["paper", "name", "candidates", "suggested", "confidence", "reason", "accepted", "resolved", "taxonID"])
    still = d[d.taxon_group.eq("tick") & d.name_method.eq("unmatched")][["oa_id", "scientificName", "species"]]
    rows = []
    for w, n, sp in still.drop_duplicates(["oa_id", "scientificName"]).itertuples(index=False):
        r = dec[(dec.paper == w) & (dec.name == n)]
        rows.append({"paper": w, "name": n, "as_written": sp, "records": int(((d.oa_id == w) & (d.scientificName == n)).sum()),
                     "candidates": r.candidates.iloc[0] if len(r) and "candidates" in r else "",
                     "suggested": r.suggested.iloc[0] if len(r) else "", "confidence": r.confidence.iloc[0] if len(r) else "",
                     "reason": r.reason.iloc[0] if len(r) else "", "now": "unmatched"})
    if "set_aside" in dec:
        for r in dec[dec.set_aside.fillna(False).astype(bool)].itertuples(index=False):
            rows.append({"paper": r.paper, "name": r.name, "as_written": r.name,
                         "records": int(((d.oa_id == r.paper) & (d.scientificName == r.name)).sum()),
                         "candidates": getattr(r, "candidates", ""), "suggested": r.suggested, "confidence": r.confidence,
                         "reason": r.reason, "now": f"set aside: not a tick ({r.suggested})"})
    for r in dec[dec.accepted & dec.confidence.eq("medium")].itertuples(index=False):
        rows.append({"paper": r.paper, "name": r.name, "as_written": r.name,
                     "records": int(((d.oa_id == r.paper) & (d.scientificName == r.resolved)).sum()),
                     "candidates": getattr(r, "candidates", ""),
                     "suggested": r.suggested, "confidence": r.confidence, "reason": r.reason,
                     "now": f"accepted: {r.resolved}"})
    ctx = queue.set_index(["paper", "name"])["context"].to_dict() if len(queue) else {}
    out = pd.DataFrame(rows, columns=["paper", "name", "as_written", "records", "candidates", "suggested", "confidence",
                                      "reason", "now"])
    out["context"] = [ctx.get((p, n), "") for p, n in zip(out.paper, out.name)]
    out["ok"], out["decision"], out["corrected_name"], out["note"] = "", "", "", ""
    def _prop(sg, cf, rs, now):
        if not sg:
            return "no suggestion: genus_only / keep_as_written / corrected_name"
        if G.S(now).startswith("set aside"):
            return f"SET ASIDE automatically as not a tick ({sg}, {cf} confidence): {rs} -> ok = y confirms, n = keep it as a tick"
        if taxon_group(sg) == "non_tick":           # the LLM says it is a flea, louse, mite...: set the records aside
            return f"NOT A TICK ({sg}, {cf} confidence): {rs} -> ok = y removes these records from the tick data"
        if G.S(now).startswith("accepted:"):
            return f"already using {sg} ({cf} confidence; please confirm): {rs}"
        return f"use {sg} ({cf} confidence): {rs}"
    out["proposal"] = [_prop(sg, cf, rs, nw) for sg, cf, rs, nw in zip(out.suggested, out.confidence, out.reason, out.now)]
    out = out[["ok", "proposal"] + [c for c in out.columns if c not in ("ok", "proposal")]]
    try:
        old = pd.read_excel(path, sheet_name="review", dtype=str).fillna("")
        typed = {(a, b): r for a, b, r in zip(old.paper, old.name, old.to_dict("records"))
                 if r.get("decision", "").strip() or r.get("ok", "").strip()}
        for i, (a, b) in enumerate(zip(out.paper, out.name)):
            if (a, b) in typed:
                for c in ("ok", "decision", "corrected_name", "note"):
                    out.loc[i, c] = typed[(a, b)].get(c, "")
    except Exception:
        pass
    with pd.ExcelWriter(path) as xw:
        out.to_excel(xw, sheet_name="review", index=False)
        pd.DataFrame({"how to fill": [
            "ok = y: use the suggested name (the 'proposal' column); ok = n: keep it as written. Otherwise: "
            "candidates = the closest valid tick species in NCBI and GBIF. decision: not_a_tick (flea, louse, mite: "
            "set aside) / use_suggested (take the LLM "
            "suggestion) / use_corrected_name (type it, e.g. one of the candidates, in corrected_name) / "
            "genus_only (record at genus level) / keep_as_written. Rows left empty get the automatic rule: a name "
            "that is not a recognised species is recorded at genus level with a remark."]}).to_excel(
            xw, sheet_name="instructions", index=False)
    return out


def apply_names_review(d: pd.DataFrame, review: pd.DataFrame | None, resolver, pool=None, gbif=None) -> pd.DataFrame:
    """Applies your decisions, then the final rule: a tick name still not matched to a species is recorded at genus
    level (genus taxon) with identificationRemarks "published as '...', not matched to a recognised species"."""
    d = d.copy()
    if "identificationRemarks" not in d:
        d["identificationRemarks"] = ""
    for r in (review.fillna("").to_dict("records") if review is not None and len(review) else []):
        dec = G.S(r.get("decision")).strip()
        ok = G.S(r.get("ok")).strip().lower()
        if not dec and ok in ("y", "yes", "ok", "x", "oui", "o", "1", "true", "✓") and G.S(r.get("suggested")):
            dec = "not_a_tick" if taxon_group(r.get("suggested")) == "non_tick" else "use_suggested"   # ok = y: validated
        elif not dec and ok in ("n", "no", "non", "0", "false"):
            dec = "keep_as_written"
        if not dec:
            continue
        m = d.oa_id.eq(r["paper"]) & (d.scientificName.eq(r["name"]) | d.scientificName.eq(G.S(r.get("now"))[10:]))
        if dec in ("use_suggested", "use_corrected_name"):
            want = G.S(r.get("suggested") if dec == "use_suggested" else r.get("corrected_name")).strip()
            name, tid = resolve(want, resolver, pool, gbif) if want else ("", "")
            d.loc[m, ["scientificName", "taxonID", "name_method"]] = [name or want, tid, "reviewed"]
        elif dec == "genus_only":
            g = G.S(r["name"]).split()[0]
            h = _species_hit(g, resolver)
            d.loc[m, ["scientificName", "taxonID", "name_method", "identificationRemarks"]] = [
                g, f"NCBI:txid{h['taxid']}" if h and h.get("taxid") else "", "reviewed_genus",
                f"published as '{r.get('as_written') or r['name']}'; recorded at genus level after review"]
        elif dec == "keep_as_written":
            d.loc[m, "name_method"] = "reviewed_as_written"
            if G.S(r.get("now")).startswith("set aside"):
                d.loc[m, "taxon_group"] = "tick"        # you say it is a tick after all
        elif dec == "not_a_tick":                       # flea, louse, mite...: set aside with the other non-ticks
            d.loc[m, ["taxon_group", "name_method", "identificationRemarks"]] = [
                "non_tick", "reviewed_not_tick", f"not a tick: {G.S(r.get('suggested'))} (reviewed)"]
    left = d.taxon_group.eq("tick") & d.name_method.eq("unmatched") & d.scientificName.map(_wants_species) \
        & d.identificationQualifier.eq("")
    for i in d.index[left]:
        g = G.S(d.at[i, "scientificName"]).split()[0]
        h = _species_hit(g, resolver) if g.lower() in TICK_GENERA else None
        if h and h.get("taxid"):
            d.loc[i, ["identificationRemarks", "scientificName", "taxonID", "name_method"]] = [
                f"published as '{d.at[i, 'species']}', not matched to a recognised species", g,
                f"NCBI:txid{h['taxid']}", "genus_fallback"]
    return d



def ncbi_species(resolver, genus: str) -> list[str]:
    """Species names (accepted and synonyms) of one tick genus in the NCBI-based lexicon of the resolver."""
    lex = getattr(resolver, "lex", None)
    if lex is None or not len(lex):
        return []
    x = lex[(lex.facet == "tick_taxa") & (lex.level == "species") & (lex.genus.str.lower() == genus.lower())]
    if "cls" in x:
        x = x[x.cls.isin(["scientific name", "synonym"])]                 # not NCBI's recorded misspellings
    return sorted({n for n in x.name if len(G.S(n).split()) == 2 and G.S(n).split()[0].lower() == genus.lower()
                   and re.fullmatch(r"[a-z-]+", G.S(n).split()[1])})


def candidates(name: str, resolver=None, gbif=None, k: int = 6, cutoff: float = 0.6) -> list[str]:
    """The k valid tick species closest to a species-like name (NCBI lexicon + GBIF Backbone), within its genus,
    or within every tick genus of that initial for an abbreviation ("H. numidiana"); similarity on the epithet."""
    import difflib
    n = G.S(name).strip()
    m = re.match(r"^([A-Z][a-z]{0,3})\.\s*(?:[a-z]\.\s*)?([a-z-]{3,})", n) or re.match(r"^([A-Z][a-z]+)\s+(?:[a-z]\.\s*)?([a-z-]{3,})", n)
    if not m:
        return []
    pre, ep = m.group(1).lower(), m.group(2).lower()
    genera = [g for g in TICK_GENERA if g.startswith(pre)] if len(pre) <= 4 and pre not in TICK_GENERA else [pre]
    pool = set()
    for g in genera:
        pool |= set(ncbi_species(resolver, g)) if resolver is not None else set()
        pool |= set(gbif.genus_species(g)) if gbif is not None else set()
    scored = sorted(((difflib.SequenceMatcher(None, ep, p.split()[1].lower()).ratio(), p) for p in pool if len(p.split()) == 2),
                    reverse=True)
    return [p for r, p in scored if r >= cutoff][:k]


def level_audit(d: pd.DataFrame, fix: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Records whose `level` claims more than the written name supports ("Hyalomma spp." called a species).
    Returns (records, report); with fix=True the level is lowered to what the name supports and `name_method`
    gains ":level_lowered". Species-level counts must be read from the fixed table."""
    x = d.copy()
    written = x.get("scientificName", x.get("species", pd.Series("", index=x.index))).fillna("").astype(str)
    claimed = x.get("level", pd.Series("", index=x.index)).fillna("").astype(str)
    supports = written.map(lambda n: TX.level_from_name(n, default=""))
    over = pd.Series([TX.too_specific(w, c) for w, c in zip(written, claimed)], index=x.index)
    rep = (pd.DataFrame({"written": written[over], "claimed": claimed[over], "supports": supports[over]})
           .groupby(["claimed", "supports", "written"]).size().reset_index(name="records")
           .sort_values("records", ascending=False))
    if fix and over.any():
        x.loc[over, "level"] = supports[over]
        if "name_method" in x:
            x.loc[over, "name_method"] = x.loc[over, "name_method"].fillna("").astype(str) + ":level_lowered"
    return x, rep
