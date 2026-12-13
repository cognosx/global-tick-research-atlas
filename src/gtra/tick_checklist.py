"""
Tick names and ranges checked against the world list of hard ticks (Guglielmone, Nava & Robbins 2023, "Geographic
distribution of the hard ticks (Acari: Ixodida: Ixodidae) of the world by countries and territories", Zootaxa 5251,
https://doi.org/10.11646/zootaxa.5251.1.1), published on GBIF as a checklist dataset (https://doi.org/10.15468/2b9vbx;
datasetKey 43227427-a867-4744-9e4c-2b2302524890): 763 species with their countries.

NCBI and GBIF Backbone stay the resolvers (names -> taxa); this module adds the taxonomic reference for ticks:

    fetch_world_list(cache)        species of the checklist with their countries (ISO3), cached as parquet
    parse_distribution(text)       "Afrotropical: 1) Angola, 2) Benin ..." -> ISO3 codes + regions + unmatched names
    check_names(names, wl, gbif)   per name: wl_status (valid / synonym / not_listed / genus / soft_tick / not_species),
                                   wl_name (valid name in the world list)
    check_records(dwc, wl, names)  per tick record: wl_status, wl_name, in_known_range (True / False / None),
                                   taxon_complex (dated: names that covered several species when the paper was written)
    COMPLEXES                      starting list of dated complexes, to be checked by a tick taxonomist

Soft ticks (Argasidae) and Nuttalliella are not in this checklist (the 2010 world list on GBIF holds only the
families): they get wl_status "soft_tick" and keep the NCBI / GBIF result. A record outside the known range is a
flag to review, not an error: it is either a misidentification or a genuine new record (see first-report claims).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd

from . import screen_llm as G

DATASET_HARD = "43227427-a867-4744-9e4c-2b2302524890"
WL_DOI = "10.15468/2b9vbx"
API = "https://api.gbif.org/v1"
SOFT_GENERA = {"Argas", "Ornithodoros", "Otobius", "Carios", "Antricola", "Nothoaspis", "Alectorobius",
               "Alveonasus", "Ogadenus", "Pavlovskyella", "Chiropterargas", "Persicargas", "Microargas", "Navis",
               "Proknekalia", "Secretargas", "Argasidae", "Nuttalliella"}

# typing errors in the GBIF (Plazi) version of the checklist
GENUS_FIX = {"Amblyoma": "Amblyomma", "Demacentor": "Dermacentor"}


def fix_world_list(wl: pd.DataFrame) -> pd.DataFrame:
    """Corrects genus typos of the GBIF version of the checklist (Amblyoma, Demacentor)."""
    d = wl.copy()
    for bad, good in GENUS_FIX.items():
        m = d.name.str.startswith(bad + " ")
        d.loc[m, "name"] = d.loc[m, "name"].str.replace(bad + " ", good + " ", n=1)
        d.loc[d.genus.eq(bad), "genus"] = good
    d["genus"] = d.name.str.split().str[0]
    return d


# names written in a country list that country_converter does not read
_ALIAS = {"ivory coast": "CIV", "east timor": "TLS", "great britain": "GBR", "saba": "BES", "saint eustatius": "BES",
          "bonaire": "BES", "usa virgin islands": "VIR", "united kingdom virgin islands": "VGB", "british virgin islands": "VGB", "usa": "USA", "kosovo": "XKX",
          "são tomé and príncipe": "STP", "sao tome and principe": "STP", "saint martin": "MAF", "sint maarten": "SXM",
          "north korea": "PRK", "south korea": "KOR", "laos": "LAO", "russia": "RUS", "iran": "IRN", "syria": "SYR",
          "vietnam": "VNM", "taiwan": "TWN", "palestine": "PSE", "czechia": "CZE", "eswatini": "SWZ", "swaziland": "SWZ",
          "cape verde": "CPV", "micronesia": "FSM", "the gambia": "GMB", "gambia": "GMB", "congo": "COG",
          "democratic republic of the congo": "COD", "bolivia": "BOL", "venezuela": "VEN", "tanzania": "TZA",
          "moldova": "MDA", "brunei": "BRN", "hawaii": "USA", "canary islands": "ESP", "madeira": "PRT", "azores": "PRT",
          "galapagos islands": "ECU", "galápagos islands": "ECU", "corsica": "FRA", "sardinia": "ITA", "sicily": "ITA",
          "crete": "GRC", "balearic islands": "ESP", "zanzibar": "TZA", "socotra": "YEM", "hong kong": "HKG",
          "macao": "MAC", "new caledonia": "NCL", "french polynesia": "PYF", "puerto rico": "PRI", "guam": "GUM",
          "réunion": "REU", "reunion": "REU", "mayotte": "MYT", "martinique": "MTQ", "guadeloupe": "GLP",
          "french guiana": "GUF", "north macedonia": "MKD", "macedonia": "MKD", "turkey": "TUR", "türkiye": "TUR"}

# Dated complexes: when a paper older than `before` names `name` (in `countries`, if given), the record is kept at
# complex level. Starting list from the tick literature; to be confirmed or extended by a tick taxonomist.
COMPLEXES = [
    {"name": "Amblyomma cajennense", "before": 2015, "countries": None,
     "label": "Amblyomma cajennense s.l. (complex split into six species in 2014)"},
    {"name": "Rhipicephalus sanguineus", "before": 2022, "countries": None,
     "label": "Rhipicephalus sanguineus s.l. (temperate and tropical lineages; R. linnaei for the tropical lineage)"},
    {"name": "Rhipicephalus microplus", "before": 2013, "countries": {"AUS", "NCL", "PNG", "IDN", "TLS", "VUT", "FJI"},
     "label": "Rhipicephalus microplus s.l. (possibly R. australis, reinstated in 2012)"},
    {"name": "Ixodes ricinus", "before": 2015, "countries": {"DZA", "MAR", "TUN", "ESP", "PRT", "DEU", "NLD"},
     "label": "Ixodes ricinus s.l. (I. inopinatus described in 2014 from part of this range)"},
    {"name": "Dermacentor variabilis", "before": 2021, "countries": {"USA", "CAN"},
     "label": "Dermacentor variabilis s.l. (western populations described as D. similis in 2021)"},
]
# Names often used in a broad sense: a record outside the range of the species in its narrow sense (as the world list
# defines it) is kept as the group (s.l.), not flagged as an error. `countries` limits the rule when given.
RANGE_COMPLEXES = [
    {"name": "Rhipicephalus sanguineus", "countries": None,
     "label": "Rhipicephalus sanguineus s.l. (outside the range of R. sanguineus s.s.; tropical lineage = R. linnaei)"},
    {"name": "Rhipicephalus turanicus", "countries": None,
     "label": "Rhipicephalus turanicus s.l. (the world list restricts R. turanicus s.s. to Uzbekistan)"},
    {"name": "Amblyomma cajennense", "countries": None,
     "label": "Amblyomma cajennense s.l. (outside the Amazonian range of A. cajennense s.s.; e.g. A. mixtum, A. sculptum, "
              "A. patinoi)"},
    {"name": "Rhipicephalus microplus", "countries": {"AUS", "NCL"},
     "label": "Rhipicephalus microplus s.l. (in Australia and New Caledonia: R. australis)"},
    {"name": "Haemaphysalis leachi", "countries": {"ZAF", "NAM", "BWA", "LSO", "SWZ", "MOZ", "ZWE"},
     "label": "Haemaphysalis leachi s.l. (southern African records: probably H. elliptica, separated in 2007)"},
]

# trinomials and old combinations still common in papers -> valid species of the world list
OLD_NAMES = {"hyalomma marginatum rufipes": "Hyalomma rufipes", "hyalomma marginatum turanicum": "Hyalomma turanicum",
             "hyalomma marginatum isaaci": "Hyalomma isaaci", "hyalomma marginatum marginatum": "Hyalomma marginatum",
             "hyalomma anatolicum excavatum": "Hyalomma excavatum", "hyalomma anatolicum anatolicum": "Hyalomma anatolicum",
             "boophilus microplus": "Rhipicephalus microplus", "boophilus annulatus": "Rhipicephalus annulatus",
             "boophilus decoloratus": "Rhipicephalus decoloratus", "boophilus geigyi": "Rhipicephalus geigyi",
             "boophilus kohlsi": "Rhipicephalus kohlsi", "aponomma hydrosauri": "Bothriocroton hydrosauri",
             "rhipicephalus sanguineus sensu lato": "Rhipicephalus sanguineus", "rhipicephalus sanguineus s.l.": "Rhipicephalus sanguineus",
             "rhipicephalus sanguineus s.s.": "Rhipicephalus sanguineus",
             "hyalomma detritum": "Hyalomma scupense", "hyalomma scupense detritum": "Hyalomma scupense",
             "hyalomma plumbeum": "Hyalomma marginatum", "hyalomma marginatum plumbeum": "Hyalomma marginatum",
             "amblyomma transversale": "Africaniella transversale", "aponomma transversale": "Africaniella transversale"}


# ---------------------------------------------------------------- world list
def _cc():
    try:
        import country_converter as coco
        import logging
        logging.getLogger("country_converter").setLevel(logging.ERROR)
        return coco.CountryConverter()
    except Exception:                                   # pragma: no cover
        return None


_CONV = None


def to_iso3(name: str) -> str:
    global _CONV
    n = re.sub(r"\s+", " ", G.S(name)).strip(" .;:")
    n = re.sub(r"\b([A-Za-z]) ([a-zà-ÿ]) ([a-z])\b", r"\1\2\3", n)       # "S ã o Tomé" -> "São Tomé"
    low = n.lower()
    if not low:
        return ""
    if low in _ALIAS:
        return _ALIAS[low]
    if _CONV is None:
        _CONV = _cc()
    if _CONV is None:
        return ""
    r = _CONV.convert(n, src="regex", to="ISO3", not_found="")
    return r if isinstance(r, str) else ""


def parse_distribution(text: str) -> dict:
    """Country list of one species -> {"iso3": [...], "regions": [...], "unmatched": [...]}. Parts such as
    "(south)" or "(the Ryukyu Islands)" are dropped: the check is at country level."""
    t = G.S(text)
    t = re.sub(r"\s\((?:[^()]*\d{4}[^()]*)\)\.?\s*$", "", t)                 # trailing reference list
    iso, regions, miss = [], [], []
    for block in re.split(r";\s*", t):
        m = re.match(r"\s*([A-Za-z][A-Za-z \-]+?):\s*(.*)$", block)
        if m:
            regions.append(m.group(1).strip())
            block = m.group(2)
        for part in re.split(r"[,.]?\s*(?=\b\d+\))|,\s*(?=[A-Z])", block):
            name = re.sub(r"^\s*\d+\)\s*", "", part)
            name = re.sub(r"\([^)]*\)", "", name).strip(" .")
            if " in " in f" {name} ":                                 # "Pacific Ocean Islands in Samoa and Tonga"
                name = name.split(" in ", 1)[1]
                pieces = re.split(r"\s+and\s+(?=[A-Z])", name)
            else:
                pieces = [name]
            if not name or len(name) > 60:
                continue
            for piece in pieces:
                c = to_iso3(piece)
                if not c and re.search(r"\s(and|or)\s", piece):        # "Indonesia and Malaysia", "Israel or Syria"
                    sub = [to_iso3(x) for x in re.split(r"\s+(?:and|or)\s+", piece)]
                    if all(sub):
                        iso += sub
                        continue
                (iso.append(c) if c else miss.append(piece))
    return {"iso3": sorted(set(iso)), "regions": regions, "unmatched": miss}


def reparse(wl: pd.DataFrame) -> pd.DataFrame:
    """Countries parsed again from the stored distribution text (after a parser fix; no download)."""
    d = wl.copy()
    p = d.distribution_text.map(parse_distribution)
    d["countries_iso3"] = p.map(lambda x: "|".join(x["iso3"]))
    d["regions"] = p.map(lambda x: "|".join(x["regions"]))
    d["unmatched_places"] = p.map(lambda x: "|".join(x["unmatched"]))
    return d


def _get(url: str, params=None, tries: int = 4):
    import requests
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(1 + 2 * k)
    return None


def fetch_world_list(cache: str | Path | None = None, refresh: bool = False) -> pd.DataFrame:
    """Species of the hard-tick world list with their countries. Cached (one GBIF call per species, ~800 calls once)."""
    cache = Path(cache) if cache else None
    if cache is not None and cache.exists() and not refresh:
        return pd.read_parquet(cache)
    rows, off = [], 0
    while True:
        j = _get(f"{API}/species/search", {"datasetKey": DATASET_HARD, "limit": 1000, "offset": off})
        if not j:
            break
        rows += j.get("results", [])
        if j.get("endOfRecords", True):
            break
        off += 1000
    out = []
    for r in rows:
        if r.get("rank") != "SPECIES":
            continue
        desc = _get(f"{API}/species/{r['key']}/descriptions", {"limit": 50}) or {}
        dist = " ".join(x.get("description", "") for x in desc.get("results", []) if x.get("type") == "distribution")
        fossil = any("fossil" in G.S(x.get("description")).lower()[:40] for x in desc.get("results", []))
        p = parse_distribution(dist)
        out.append({"name": G.S(r.get("canonicalName")), "genus": G.S(r.get("genus")), "authorship": G.S(r.get("authorship")),
                    "gbif_key": str(r.get("key")), "backbone_key": str(r.get("nubKey") or ""), "fossil": fossil,
                    "countries_iso3": "|".join(p["iso3"]), "regions": "|".join(p["regions"]),
                    "unmatched_places": "|".join(p["unmatched"]), "distribution_text": dist[:4000]})
        time.sleep(0.05)
    wl = fix_world_list(pd.DataFrame(out))
    if cache is not None and len(wl):
        cache.parent.mkdir(parents=True, exist_ok=True)
        wl.to_parquet(cache, index=False)
    return wl


# ---------------------------------------------------------------- names
def _clean(name: str) -> str:
    n = re.sub(r"\s+", " ", G.S(name)).strip()
    n = re.sub(r"\s*\(([A-Z][a-z]+)\)\s*", " ", n)                    # subgenus in brackets
    n = re.sub(r"(?i)\s+(s\.\s?l\.|s\.\s?s\.|sensu (lato|stricto)|complex|group|cf\.|aff\.)\s*$", "", n)
    return n.strip()


def check_names(names, wl: pd.DataFrame, gbif: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per distinct name (the list's genus typos are corrected first). gbif = lookups.gbif_names() result (query, gbif_key, gbif_name, status...): a
    backbone synonym whose accepted name or key is in the world list becomes "synonym"."""
    wl = fix_world_list(wl)
    valid = {n.lower(): n for n in wl.name}
    by_key = {k: n for k, n in zip(wl.backbone_key.astype(str), wl.name) if k}
    genera = set(wl.genus)
    g = gbif.set_index("query") if gbif is not None and len(gbif) else None
    rows = []
    for raw in dict.fromkeys(G.S(x) for x in names):
        if not raw:
            continue
        n = _clean(raw)
        low = n.lower()
        words = n.split()
        st, wn, via = "not_listed", "", ""
        if re.search(r"\s(and|or|&)\s|,|/", n):
            st, via = "not_species", "several names"
        elif low in OLD_NAMES:
            st, wn, via = "synonym", OLD_NAMES[low], "old combination"
        elif low in valid:
            st, wn, via = "valid", valid[low], "world list"
        elif len(words) >= 3 and " ".join(words[:2]).lower() in valid:         # trinomial of a listed species
            st, wn, via = "synonym", valid[" ".join(words[:2]).lower()], "subspecies of a listed species"
        elif words and words[0] in SOFT_GENERA:
            st, via = "soft_tick", "not covered by the hard-tick list"
        elif len(words) == 1 or (len(words) == 2 and re.fullmatch(r"(?i)spp?\.?", words[1])):
            st, wn, via = ("genus", words[0], "genus of the world list") if words and words[0] in genera else ("not_species", "", "")
        if st == "not_listed" and g is not None and raw in g.index:
            r = g.loc[raw] if not isinstance(g.loc[raw], pd.DataFrame) else g.loc[raw].iloc[0]
            acc, key = G.S(r.get("gbif_name")), G.S(r.get("gbif_key"))
            if key in by_key:
                st, wn, via = "synonym" if acc.lower() != low else "valid", by_key[key], "GBIF backbone key"
            elif acc.lower() in valid:
                st, wn, via = "synonym", valid[acc.lower()], "GBIF backbone synonym"
            elif G.S(r.get("family")) == "Ixodidae" and G.S(r.get("status")) == "ACCEPTED" and G.S(r.get("rank")) == "species":
                via = "not in the world list but accepted by GBIF (recent, disputed, or a list gap): check"
        rows.append({"name": raw, "wl_status": st, "wl_name": wn, "wl_via": via})
    return pd.DataFrame(rows, columns=["name", "wl_status", "wl_name", "wl_via"])


def complex_label(name: str, iso3: str, year) -> str:
    n = _clean(name).lower()
    y = pd.to_numeric(year, errors="coerce")
    for c in COMPLEXES:
        if n == c["name"].lower() and pd.notna(y) and y < c["before"] and (not c["countries"] or iso3 in c["countries"]):
            return c["label"]
    return ""


def _iso2to3(code: str) -> str:
    c = G.S(code).upper()
    if len(c) == 3:
        return c
    try:
        import pycountry
        x = pycountry.countries.get(alpha_2=c)
        return x.alpha_3 if x else ("XKX" if c == "XK" else "")
    except Exception:                                   # pragma: no cover
        return ""


def check_records(dwc: pd.DataFrame, wl: pd.DataFrame, names: pd.DataFrame, year: pd.Series | None = None) -> pd.DataFrame:
    """Adds wl_status, wl_name, in_known_range, taxon_complex to Darwin Core tick records (scientificName,
    countryCode ISO2 or ISO3, eventDate; `year` = publication year per row when given, used for dated complexes)."""
    d = dwc.copy()
    wl = fix_world_list(wl)
    st = names.drop_duplicates("name").set_index("name")
    rng = {n: set(G.S(c).split("|")) - {""} for n, c in zip(wl.name, wl.countries_iso3)}
    nm = d.scientificName.fillna("").astype(str)
    d["wl_status"] = nm.map(lambda x: st.wl_status.get(x, "") if x else "")
    d["wl_name"] = nm.map(lambda x: st.wl_name.get(x, "") if x else "")
    iso3 = d.get("countryCode", pd.Series("", index=d.index)).fillna("").map(_iso2to3)
    def inr(w, c):
        if not w or not c or w not in rng or not rng[w]:
            return None
        return c in rng[w]
    d["in_known_range"] = pd.Series([inr(w, c) for w, c in zip(d.wl_name, iso3)], index=d.index, dtype=object)
    yr = year if year is not None else pd.to_numeric(d.get("eventDate", pd.Series("", index=d.index)).astype(str).str[:4],
                                                     errors="coerce")
    d["taxon_complex"] = [complex_label(w or n, c, y) for w, n, c, y in zip(d.wl_name, nm, iso3, yr)]
    for rc in RANGE_COMPLEXES:                         # broad-sense use outside the narrow range: group, not error
        m = d.wl_name.eq(rc["name"]) & d.in_known_range.eq(False)
        if rc["countries"]:
            m &= iso3.isin(rc["countries"])
        d.loc[m, "taxon_complex"] = rc["label"]
        d.loc[m, "in_known_range"] = None
    return d


def summary(d: pd.DataFrame) -> pd.DataFrame:
    """Counts by status, and records outside the known range by species x country (to review)."""
    rows = [{"what": f"wl_status = {k or '(none)'}", "records": int(v)} for k, v in d.wl_status.value_counts().items()]
    r = d.in_known_range
    rows += [{"what": "in known range", "records": int(r.eq(True).sum())},
             {"what": "outside known range (to review)", "records": int(r.eq(False).sum())},
             {"what": "range not checkable", "records": int(r.isna().sum())},
             {"what": "kept at complex level (dated)", "records": int(d.taxon_complex.ne("").sum())}]
    return pd.DataFrame(rows)


def outside_range(d: pd.DataFrame) -> pd.DataFrame:
    x = d[d.in_known_range.eq(False)]
    if x.empty:
        return pd.DataFrame(columns=["wl_name", "countryCode", "records", "papers"])
    pap = x.references if "references" in x else x.get("occurrenceID", pd.Series("", index=x.index)).str.split(":").str[1]
    g = x.assign(_p=pap).groupby(["wl_name", "countryCode"])
    return pd.DataFrame({"records": g.size(), "papers": g._p.nunique()}).reset_index().sort_values("records", ascending=False)
