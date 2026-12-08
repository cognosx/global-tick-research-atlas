"""
Identification keys used to name ticks (facts: sampling.identification_key, as written), standardised and dated.

    parse(written)        "Walker et al. (2003); Barros‑Battesti et al., 2006" -> [{"key": "Walker 2003", ...}, ...]
                          generic words ("standard taxonomic keys") -> one "unnamed" entry
    KNOWN                 the common tick keys and textbooks: region covered, kind (regional key, genus revision,
                          textbook, other); first author + year -> one name, so spellings and co-author lists merge
    table(sampling, years, regions)
                          one row per paper x key: key, year, kind, key_region, paper year, key age (paper year minus
                          key year), study region
    per_paper(keys)       newest and oldest key per paper, age of the newest key, unnamed only, regional key used
    by_region(per_paper)  median age of the newest key, share of papers naming a key, share using a key made for
                          their own region, by study region
Ages: a key from 1956 used in 2020 is 64 years old. Old keys are not wrong by themselves (Hoogstraal is still
the reference for many African species); a region where most papers rely on old or foreign keys signals few
recent taxonomic resources.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

from . import screen_llm as G

# first author (normalised) + year -> (display name, region covered, kind)
KNOWN = {
    ("walker", 2003): ("Walker et al. 2003 (Ticks of domestic animals in Africa)", "Africa", "regional_key"),
    ("walker", 2000): ("Walker et al. 2000 (The genus Rhipicephalus)", "Africa", "genus_revision"),
    ("hoogstraal", 1956): ("Hoogstraal 1956 (African Ixodoidea)", "Africa", "regional_key"),
    ("theiler", 1961): ("Theiler 1961", "Africa", "regional_key"),
    ("matthysse", 1987): ("Matthysse & Colbo 1987 (Ixodid ticks of Uganda)", "Africa", "regional_key"),
    ("estrada-pena", 2004): ("Estrada-Peña et al. 2004 (Ticks of domestic animals in the Mediterranean region)",
                             "Europe / Mediterranean", "regional_key"),
    ("estrada-pena", 2017): ("Estrada-Peña et al. 2017 (Ticks of Europe and North Africa)", "Europe / Mediterranean", "regional_key"),
    ("estrada-pena", 2018): ("Estrada-Peña et al. 2017 (Ticks of Europe and North Africa)", "Europe / Mediterranean", "regional_key"),
    ("hillyard", 1996): ("Hillyard 1996 (Ticks of north-west Europe)", "Europe / Mediterranean", "regional_key"),
    ("nowak-chmura", 2013): ("Nowak-Chmura 2013 (Ticks of Poland)", "Europe / Mediterranean", "regional_key"),
    ("siuda", 1993): ("Siuda 1993 (Ticks of Poland)", "Europe / Mediterranean", "regional_key"),
    ("gil-collado", 1979): ("Gil Collado et al. 1979 (Ticks of Spain)", "Europe / Mediterranean", "regional_key"),
    ("filippova", 1977): ("Filippova 1977 (Ixodid ticks, Fauna of the USSR)", "Europe / Asia (former USSR)", "regional_key"),
    ("filippova", 1997): ("Filippova 1997 (Ixodid ticks, Fauna of Russia)", "Europe / Asia (former USSR)", "regional_key"),
    ("pomerantzev", 1950): ("Pomerantzev 1950 (Ixodid ticks of the USSR)", "Europe / Asia (former USSR)", "regional_key"),
    ("keirans", 1989): ("Keirans & Litwak 1989 (Pictorial key, eastern USA)", "North America", "regional_key"),
    ("keirans", 1978): ("Keirans & Clifford 1978 (Immature Ixodes, USA)", "North America", "regional_key"),
    ("keirans", 1998): ("Keirans & Durden 1998 (Nymphs of Ixodes, USA)", "North America", "regional_key"),
    ("durden", 1996): ("Durden & Keirans 1996 (Nymphs of Ixodes, USA)", "North America", "regional_key"),
    ("clifford", 1961): ("Clifford et al. 1961 (Larvae of Ixodes, USA)", "North America", "regional_key"),
    ("cooley", 1938): ("Cooley 1938 (Dermacentor of North America)", "North America", "genus_revision"),
    ("sonenshine", 1979): ("Sonenshine 1979 (Ticks of Virginia)", "North America", "regional_key"),
    ("egizi", 2019): ("Egizi et al. 2019 (Key incl. Haemaphysalis longicornis, USA)", "North America", "regional_key"),
    ("barros-battesti", 2006): ("Barros-Battesti et al. 2006 (Ticks of Brazil)", "South America", "regional_key"),
    ("aragao", 1961): ("Aragão & Fonseca 1961 (Amblyomma of Brazil)", "South America", "regional_key"),
    ("guglielmone", 1994): ("Guglielmone & Viñabal 1994 (Ticks of Argentina)", "South America", "regional_key"),
    ("boero", 1957): ("Boero 1957 (Ixodidae of Argentina)", "South America", "regional_key"),
    ("nava", 2017): ("Nava et al. 2017 (Ticks of the Southern Cone of America)", "South America", "regional_key"),
    ("martins", 2010): ("Martins et al. 2010 (Nymphs of Amblyomma, Brazil)", "South America", "regional_key"),
    ("onofrio", 2006): ("Onofrio et al. 2006 (Amblyomma of Brazil)", "South America", "regional_key"),
    ("roberts", 1970): ("Roberts 1970 (Australian ticks)", "Oceania", "regional_key"),
    ("barker", 2014): ("Barker & Walker 2014 (Ticks of Australia)", "Oceania", "regional_key"),
    ("yamaguti", 1971): ("Yamaguti et al. 1971 (Ticks of Japan, Korea and Ryukyu)", "Asia", "regional_key"),
    ("teng", 1991): ("Teng & Jiang 1991 (Economic insect fauna of China: Ixodidae)", "Asia", "regional_key"),
    ("voltzit", 2003): ("Voltzit & Keirans 2003 (Amblyomma of Asia)", "Asia", "genus_revision"),
    ("geevarghese", 2011): ("Geevarghese & Mishra 2011 (Haemaphysalis of India)", "Asia", "genus_revision"),
    ("sharif", 1928): ("Sharif 1928 (Ticks of India)", "Asia", "regional_key"),
    ("trapido", 1964): ("Trapido et al. 1964 (Haemaphysalis of India)", "Asia", "genus_revision"),
    ("kaiser", 1964): ("Kaiser & Hoogstraal 1964", "Asia", "regional_key"),
    ("apanaskevich", 2003): ("Apanaskevich 2003 (Hyalomma)", "Global", "genus_revision"),
    ("apanaskevich", 2005): ("Apanaskevich & Horak 2005 (Hyalomma)", "Global", "genus_revision"),
    ("apanaskevich", 2007): ("Apanaskevich et al. 2007 (Hyalomma)", "Global", "genus_revision"),
    ("guglielmone", 2014): ("Guglielmone et al. 2014 (Hard ticks of the world)", "Global", "genus_revision"),
    ("guglielmone", 2006): ("Guglielmone & Nava 2006 (Ticks of Argentina)", "South America", "regional_key"),
    ("taylor", 2001): ("Taylor (veterinary parasitology textbook)", "Global", "textbook"),
    ("soulsby", 1982): ("Soulsby 1982 (veterinary textbook)", "Global", "textbook"),
    ("taylor", 2007): ("Taylor et al. (veterinary parasitology textbook)", "Global", "textbook"),
    ("taylor", 2016): ("Taylor et al. (veterinary parasitology textbook)", "Global", "textbook"),
    ("taylor", 2017): ("Taylor et al. (veterinary parasitology textbook)", "Global", "textbook"),
    ("urquhart", 1996): ("Urquhart et al. 1996 (veterinary parasitology textbook)", "Global", "textbook"),
    ("wall", 2001): ("Wall & Shearer 2001 (veterinary ectoparasites textbook)", "Global", "textbook"),
}
# authors named without a year: the usual reference
DEFAULT_YEAR = {"walker": 2003, "hoogstraal": 1956, "hillyard": 1996, "nowak-chmura": 2013, "barros-battesti": 2006,
                "estrada-pena": 2004, "keirans": 1989, "soulsby": 1982, "yamaguti": 1971, "roberts": 1970,
                "apanaskevich": 2005, "aragao": 1961, "guglielmone": 1994}
ALIASES = {"battesti": "barros-battesti", "estrada": "estrada-pena", "gil": "gil-collado", "ilri": "ilri"}
_GENERIC = re.compile(r"(?i)\b(?:standard|taxonomic|morphological|identification|pictorial|published|appropriate|"
                      r"available|relevant|dichotomous)?\s*(?:keys?|guides?|literature|descriptions)\b")
_CIT = re.compile(r"([A-ZÀ-Ý][\w'’\-À-ÿ]+(?:[\s-][A-ZÀ-Ý][\w'’\-À-ÿ]+)?)"            # first author (1-2 words)
                  r"(?:\s+et\s+al\.?|\s*(?:and|&|y|e)\s+[A-ZÀ-Ý][\w'’\-À-ÿ]+)?"
                  r"[\s,]*(?:\(\s*)?((?:18|19|20)\d\d)?")
_STOP = {"The", "International", "Livestock", "Research", "Institute", "Tick", "Ticks", "Manual", "Training", "Key",
         "Keys", "Identification", "Guide", "Chinese", "Standard", "Morphological", "Atlas", "Fauna", "In", "And", "Of"}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", G.S(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[‐‑‒–—\s]+", "-", s.replace(" ", "-")).strip("-")
    s = ALIASES.get(s.split("-")[0], s) if s.split("-")[0] in ALIASES else s
    return s


def parse(written: str) -> list[dict]:
    t = G.S(written).replace("‑", "-")
    out, seen = [], set()
    for part in re.split(r"\s*;\s*|\s*,\s*(?=[A-ZÀ-Ý][\w\-À-ÿ]+(?:\s+et\s+al|\s*(?:and|&)\s|\s*\(?\d{4}))|\band\s+(?=[A-ZÀ-Ý][\w\-]+\s+et\s+al)", t):
        m = _CIT.search(part)
        if not m or m.group(1).split()[0] in _STOP:
            if "ILRI" in part:
                k = ("ilri", 2004)
                if k not in seen:
                    seen.add(k); out.append({"key": "ILRI 2004 (tick identification manual)", "author": "ilri",
                                             "year": 2004, "key_region": "Africa", "kind": "regional_key"})
            continue
        a = _norm(m.group(1))
        y = int(m.group(2)) if m.group(2) else DEFAULT_YEAR.get(a)
        if (a, y) in seen:
            continue
        seen.add((a, y))
        name, region, kind = KNOWN.get((a, y), (f"{m.group(1).strip()} {y or '(no year)'}", "", "other"))
        out.append({"key": name, "author": a, "year": y, "key_region": region, "kind": kind})
    if not out and _GENERIC.search(t):
        out.append({"key": "unnamed key", "author": "", "year": None, "key_region": "", "kind": "unnamed"})
    return out


def table(sampling: pd.DataFrame, years: dict, regions: dict | None = None) -> pd.DataFrame:
    regions = regions or {}
    rows = []
    for w, k in zip(sampling.oa_id, sampling.get("identification_key", pd.Series("", index=sampling.index)).fillna("")):
        for e in parse(k):
            py = years.get(w)
            rows.append({"oa_id": w, **e, "paper_year": py, "study_region": G.S(regions.get(w)),
                         "key_age": (py - e["year"]) if py and e["year"] else None})
    return pd.DataFrame(rows, columns=["oa_id", "key", "author", "year", "key_region", "kind", "paper_year",
                                       "study_region", "key_age"])


def _region_match(key_region: str, study_region: str) -> bool:
    k, s = G.S(key_region).lower(), G.S(study_region).lower()
    if not k or not s:
        return False
    return k == "global" or any(x.strip() and x.strip() in s for x in re.split(r"[/(),]", k)) or \
        any(x.strip() and x.strip() in k for x in re.split(r"[/(),|]", s))


def per_paper(keys: pd.DataFrame) -> pd.DataFrame:
    if not len(keys):
        return pd.DataFrame(columns=["oa_id", "n_keys", "unnamed_only", "newest_key_year", "oldest_key_year",
                                     "newest_key_age", "own_region_key", "textbook_only"])
    k = keys.copy()
    k["match"] = [_region_match(a, b) for a, b in zip(k.key_region, k.study_region)]
    g = k.groupby("oa_id")
    out = pd.DataFrame({"n_keys": g.size(), "unnamed_only": g.kind.agg(lambda s: set(s) == {"unnamed"}),
                        "newest_key_year": g.year.max(), "oldest_key_year": g.year.min(),
                        "own_region_key": g.match.any(),
                        "textbook_only": g.kind.agg(lambda s: set(s) <= {"textbook", "unnamed"} and "textbook" in set(s)),
                        "paper_year": g.paper_year.first(), "study_region": g.study_region.first()}).reset_index()
    out["newest_key_age"] = out.paper_year - out.newest_key_year
    return out


def by_region(pp: pd.DataFrame, all_papers: pd.DataFrame | None = None) -> pd.DataFrame:
    """all_papers: oa_id, study_region of every paper that identified ticks (to get the share naming a key)."""
    d = pp[pp.study_region.ne("")]
    r = d.groupby("study_region").agg(papers_with_key=("oa_id", "size"),
                                       median_age_newest_key=("newest_key_age", "median"),
                                       share_old_key_over_30y=("newest_key_age", lambda s: round((s > 30).mean(), 3)),
                                       own_region_key=("own_region_key", "mean"),
                                       unnamed_only=("unnamed_only", "mean"), textbook_only=("textbook_only", "mean"))
    if all_papers is not None and len(all_papers):
        n = all_papers[all_papers.study_region.ne("")].groupby("study_region").size()
        r["papers_identifying_ticks"] = n.reindex(r.index)
        r["share_naming_a_key"] = (r.papers_with_key / r.papers_identifying_ticks).round(3)
    return r.round(3).sort_values("papers_with_key", ascending=False)
