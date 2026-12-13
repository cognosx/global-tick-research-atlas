"""
Language recall probe: what the Block A search (Latin tick names + tick words in six Western European languages) may
miss in other languages.

Block A already catches any paper, in any language, that names a tick genus or family in Latin (Ixodes, Hyalomma,
Ixodidae...). The probe searches OpenAlex (title + abstract + keywords) for the common word for "tick" in 24 more
languages and keeps only records that do NOT contain any Block A term: those are the papers the harvest could not
see. They are screened with the same prompt as the corpus (notebook 31); the share that is tick research is the
language recall gap.

    TERMS                     language -> words (some also mean "mite": screening sorts them out)
    block_a_hit(text)         True when the text has a Block A term (so the harvest would have found it)
    counts(h)                 OpenAlex counts per language (all records, 2000-2025, research types)
    harvest(h, terms)         flat records with the language and the word that found them
    new_records(df)           records without any Block A term (candidates for screening)
"""
from __future__ import annotations

import re
import time

import pandas as pd

from . import openalex_harvester as OH

# Block A of notebook 01 (harvest 2026-11-26)
GENERA = ["ixodes", "amblyomma", "rhipicephalus", "boophilus", "dermacentor", "haemaphysalis", "hyalomma", "ornithodoros",
          "argas", "otobius", "carios", "nuttalliella", "rhipicentor", "margaropus", "anomalohimalaya", "cosmiomma", "nosomma",
          "bothriocroton", "antricola", "nothoaspis", "aponomma"]
FAMILIES = ["ixodidae", "argasidae", "ixodida", "nuttalliellidae", "ixodid", "argasid"]
WORDS = ["tick", "ticks", "tick-borne", "tick borne", "tick bite", "tick-bite", "hard tick", "soft tick", "tique", "tiques",
         "carrapato", "carrapatos", "garrapata", "garrapatas", "zecca", "zecche", "zecke", "zecken"]
CONTROL = ["acaricide", "acaricides", "acaricidal"]
BLOCK_A = GENERA + FAMILIES + WORDS + CONTROL
_A_RX = re.compile(r"(?i)(?<![a-z])(" + "|".join(re.escape(t) for t in sorted(BLOCK_A, key=len, reverse=True)) + r")(?![a-z])")

# the word for "tick" (Ixodida) in other languages; forms that OpenAlex search does not stem are listed. OpenAlex
# ignores accents, so words that become common words without them are left out (Swedish "fästing" = "fasting",
# Norwegian / Danish "flåt" = "flat"); Vietnamese "ve" is too common to search.
TERMS = {
    "ru": ["клещ", "клещи", "клещей", "иксодовые", "иксодовых"],
    "uk": ["кліщ", "кліщі", "кліщів", "іксодові"],
    "bg": ["кърлеж", "кърлежи"],
    "sr_hr_bs": ["krpelj", "krpelji", "krpelja", "крпељ"],
    "pl": ["kleszcz", "kleszcze", "kleszczy"],
    "cs": ["klíště", "klíšťata", "klíšťat"],
    "sk": ["kliešť", "kliešte", "kliešťov"],
    "hu": ["kullancs", "kullancsok"],
    "ro": ["căpușă", "căpușe", "capuse"],
    "lt_lv_et": ["erkė", "erkės", "ērce", "ērces", "puuk", "puugid"],
    "fi": ["punkki", "punkit"],
    "sv_no_da": ["fästingar", "fästingburen", "flått"],   # "fästing", "flåt": accents are ignored (= fasting, flat)
    "nl": ["teek", "teken-overdraagbare"],
    "el": ["τσιμπούρι", "τσιμπούρια", "κρότωνες"],
    "tr": ["kene", "keneler"],
    "fa": ["کنه", "کنه‌ها"],
    "ar": ["القراد", "قراد"],
    "he": ["קרציה", "קרציות"],
    "zh": ["蜱", "硬蜱", "软蜱", "蜱虫"],
    "ja": ["マダニ", "ヒメダニ", "ダニ媒介"],
    "ko": ["참진드기", "진드기매개"],
    "th": ["เห็บ"],
    "id_ms": ["caplak", "sengkenit"],
}
FILTERS = {"publication_year": "2000-2025", "type": ["article", "review", "letter", "preprint"]}


def block_a_hit(text: str) -> bool:
    return bool(_A_RX.search(text or ""))


def counts(h: "OH.OpenAlexHarvester", terms: dict | None = None, filters: dict | None = None) -> pd.DataFrame:
    rows = []
    for lang, words in (terms or TERMS).items():
        for w in words:
            rows.append({"language": lang, "term": w, "records": h.count(filters or FILTERS, w, "title_abstract_keywords")})
            time.sleep(0.12)
    return pd.DataFrame(rows)


def _pages(h: "OH.OpenAlexHarvester", filters: dict, term: str):
    """Cursor paging with an API key; page numbers (up to 10,000 records per term) without one."""
    if h.api_key:
        for res, _ in h.iter_pages(filters, term, "title_abstract_keywords"):
            yield res
        return
    base = h._params(filters, term, "title_abstract_keywords", per_page=h.per_page)
    for page in range(1, 51):
        res = h._get(dict(base, page=page)).get("results") or []
        if not res:
            return
        yield res
        time.sleep(h.pause)


def harvest(h: "OH.OpenAlexHarvester", terms: dict | None = None, filters: dict | None = None,
            max_per_term: int = 20_000) -> pd.DataFrame:
    rows = []
    for lang, words in (terms or TERMS).items():
        for w in words:
            n = 0
            for res in _pages(h, filters or FILTERS, w):
                for r in res:
                    f = h.flatten_work(r)
                    rows.append({**{k: f.get(k) for k in ("oa_id", "oa_doi", "oa_title", "oa_abstract", "oa_language",
                                                         "oa_type", "oa_year", "oa_keywords", "oa_journal")},
                                 "probe_language": lang, "probe_term": w})
                n += len(res)
                if n >= max_per_term:
                    break
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    agg = d.groupby("oa_id").agg(probe_language=("probe_language", lambda s: "|".join(sorted(set(s)))),
                                 probe_term=("probe_term", lambda s: "|".join(sorted(set(s)))))
    return d.drop(columns=["probe_language", "probe_term"]).drop_duplicates("oa_id").merge(agg, on="oa_id")


def new_records(d: pd.DataFrame) -> pd.DataFrame:
    """Records the Block A search could not have found (no Block A term in title, abstract or keywords)."""
    txt = (d.oa_title.fillna("").astype(str) + " " + d.oa_abstract.fillna("").astype(str) + " "
           + d.oa_keywords.fillna("").astype(str))
    return d.assign(block_a_hit=txt.map(block_a_hit))


def summary(d: pd.DataFrame, in_corpus: set | None = None) -> pd.DataFrame:
    """Per probe language: records, with a Block A term, without (candidates), already in the harvest."""
    x = d.assign(lang=d.probe_language.str.split("|")).explode("lang")
    g = x.groupby("lang")
    s = pd.DataFrame({"records": g.oa_id.nunique(), "with_block_a_term": g.block_a_hit.sum(),
                      "candidates": g.apply(lambda t: int((~t.block_a_hit).sum()), include_groups=False)})
    if in_corpus is not None:
        s["already_harvested"] = g.oa_id.agg(lambda ids: sum(i in in_corpus for i in ids))
    return s.sort_values("records", ascending=False).reset_index()
