"""
Who did what (author contribution statements) and women as first / last authors. PRIVATE analyses: names,
initials and inferred gender never leave the private folder; only aggregates are released.

    initials_variants(name)        "Maxime Descartes Mbogning Fonkou" -> {"MDMF", "MF", "MDM", "MMF", ...}
    parse_contributions(text, authors)
                                   one row per (author order, role). Handles CRediT lists ("Conceptualization:
                                   A.B., C.D."; "A.B.: Conceptualization, Writing - review"), sentences ("AB and CD
                                   designed the study; EF collected the ticks") and full names. "All authors ..."
                                   gives the role to every author.
    roles_per_paper(contrib, authors_iso3, study_countries)
                                   per paper and role: local (an author from a study country) / foreign / both
    hands_and_minds(roles)         per paper: fieldwork or lab done by local authors while conception, analysis or
                                   writing were done only by foreign authors ("local hands, foreign minds")
    load_gender(cache_path)        the dual-LLM consensus cache of notebook 05 (key "Full Name||CC"); only
                                   consensus answers with prob >= 0.9 are used, the rest is unknown
    gender_positions(auth, gender) per paper: first / last author gender (F, M, unknown), share of women authors
Inferred gender is a probabilistic label from names, weaker for African and East Asian names: always report
coverage (share unknown) by region next to any share of women.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

from . import screen_llm as G

ROLES = {
    "conceptualization": r"conceptuali[sz]|conceiv|designed?\b|design(?:ed)? (?:of )?the (?:study|experiment|research|work)|idea|planned",
    "methodology": r"methodolog|developed the method|protocol",
    "fieldwork_sampling": r"field ?work|collect(?:ed|ion)|sampl(?:ed|ing)|trapp|captur|flagg|dragg|survey(?:ed)?|"
                          r"field (?:work|data|investigation)|caught|obtained (?:the )?(?:ticks|samples|specimens)",
    "lab_work": r"laborator|lab work|performed (?:the )?(?:experiments?|pcr|assays|analyses|lab)|\bpcr\b|sequenc|"
                r"dna extraction|molecular (?:work|analys|detection)|identified (?:the )?(?:ticks|specimens)|"
                r"identification|morpholog|investigation|took the photos|imaging|micro-?ct|scanning",
    "data_curation": r"data curation|curated|database|data management|entered",
    "formal_analysis": r"formal analysis|analy[sz]|statistic|phylogen|bioinformatic|interpret",
    "software": r"\bsoftware\b|\bcode\b|programm|\bscripts?\b",
    "resources": r"\bresources\b|provided (?:the )?(?:samples|materials|reagents|strains|specimens)|contributed (?:reagents|materials)",
    "supervision": r"supervis|coordinat|led the|oversaw|mentor",
    "project_administration": r"project administration|administ",
    "funding_acquisition": r"funding|obtained (?:the )?(?:funds|grant)|acquired (?:the )?fund|financ",
    "writing_original": r"wrote|writing[\s\-–—:]*(?:the )?(?:original|first)|original draft|drafted|draft(?:ing)? (?:of )?the manuscript|"
                        r"prepared the manuscript|writing\b(?![\s\-–—:]*(?:review|edit))",
    "writing_review": r"review(?:ed)?(?: and|&)? ?edit|revis|edit(?:ed|ing)|critical(?:ly)? (?:review|revision|read)|"
                      r"commented|improved the manuscript|proofread",
    "visualization": r"visuali[sz]|figures|maps?\b",
    "validation": r"validat|verif",
}
_ROLES_RX = {k: re.compile(v, re.I) for k, v in ROLES.items()}
CONCEIVE = {"conceptualization", "methodology", "formal_analysis", "writing_original", "funding_acquisition", "supervision"}
HANDS = {"fieldwork_sampling", "lab_work", "resources"}
_ALL = re.compile(r"(?i)\ball (?:the )?(?:co-?)?authors?\b|\beach author\b")
_INIT = re.compile(r"(?<![A-Za-z])((?:[A-Z][a-z]?\.?-?){1,5}[A-Z][a-z]?\.?)(?![A-Za-z])")   # no spaces inside


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", G.S(s)).encode("ascii", "ignore").decode()


def initials_variants(name: str) -> set[str]:
    """Initials an author may be given: all name parts, given + last, first + last parts, with hyphenated given
    names split (Jean-Pierre -> JP)."""
    parts = [p for p in re.split(r"[\s.]+", _ascii(name)) if p and p[0].isalpha()]
    if not parts:
        return set()
    split = [x for p in parts for x in p.split("-") if x]
    ini = [p[0].upper() for p in split]
    whole = [p[0].upper() for p in parts]
    v = {"".join(ini), "".join(whole), ini[0] + ini[-1], whole[0] + whole[-1]}
    if len(whole) > 2:
        v |= {"".join(whole[:-1]) + whole[-1], whole[0] + "".join(whole[1:]), "".join(whole[1:]) + whole[0]}
        v |= {whole[0] + whole[-2] + whole[-1], whole[0] + whole[-2]}          # compound surnames
    if len(whole) > 1:
        v.add(whole[-1] + whole[0])                                            # family name first (East Asian order)
    return {x for x in v if len(x) >= 2}


def _key(s: str) -> str:
    return re.sub(r"[^A-Z]", "", _ascii(s).upper())


def parse_contributions(text: str, authors: list[str]) -> pd.DataFrame:
    """authors: display names in byline order. Returns author_order (1-based), role, matched_by."""
    t = re.sub(r"(?<=\b[A-Z]\.)\s+(?=[A-Z]\.)", "", G.S(text))           # "M. D. F." -> "M.D.F."
    if not t.strip() or not authors:
        return pd.DataFrame(columns=["author_order", "role", "matched_by"])
    variants = [initials_variants(a) for a in authors]
    surnames = [(_ascii(a).split()[-1].lower() if _ascii(a).split() else "") for a in authors]
    rows = set()
    clauses = re.split(r"(?<=[.;])\s+(?=[A-ZÀ-Ý(])|;|\n|\)\s*,\s*(?=[A-ZÀ-Ý])", t)
    # CRediT lists often use "Role: persons, Role: persons" in one line: split before "Word:" too
    clauses = [c for x in clauses for c in re.split(r",\s*(?=[A-Z][a-z]+(?: [a-z&\-–]+){0,4}\s*:)", x)]
    for c in clauses:
        roles = [k for k, rx in _ROLES_RX.items() if rx.search(c)]
        if not roles:
            continue
        who: dict[int, str] = {}
        if _ALL.search(c):
            who = {i: "all_authors" for i in range(len(authors))}
        for m in _INIT.finditer(c):
            k = _key(m.group(1))
            if len(k) < 2:
                continue
            hits = [i for i, v in enumerate(variants) if k in v]
            if len(hits) == 1:
                who.setdefault(hits[0], "initials")
        low = _ascii(c).lower()
        for i, s in enumerate(surnames):
            if len(s) >= 3 and re.search(r"\b" + re.escape(s) + r"\b", low):
                who.setdefault(i, "name")
        for i, how in who.items():
            for r in roles:
                rows.add((i + 1, r, how))
    d = pd.DataFrame(sorted(rows), columns=["author_order", "role", "matched_by"])
    return d.sort_values(["author_order", "role", "matched_by"]).drop_duplicates(["author_order", "role"])


def contributions(statements: dict, auth: pd.DataFrame) -> pd.DataFrame:
    """statements: oa_id -> contribution text; auth: authorships (oa_id, author_order, author_name)."""
    names = auth.sort_values(["oa_id", "author_order"]).groupby("oa_id").author_name.agg(lambda s: list(map(G.S, s)))
    out = []
    for w, txt in statements.items():
        d = parse_contributions(txt, names.get(w, []))
        if len(d):
            out.append(d.assign(oa_id=w))
    return pd.concat(out, ignore_index=True)[["oa_id", "author_order", "role", "matched_by"]] if out else \
        pd.DataFrame(columns=["oa_id", "author_order", "role", "matched_by"])


def roles_per_paper(contrib: pd.DataFrame, authors_iso3: pd.DataFrame, study_countries: dict) -> pd.DataFrame:
    """authors_iso3: oa_id, author_order, iso3 ('|'). Per paper x role: by_local, by_foreign (author from a study
    country or not; authors without a country are left out)."""
    a = contrib.merge(authors_iso3[["oa_id", "author_order", "iso3"]], on=["oa_id", "author_order"], how="left")
    a["iso3"] = a.iso3.fillna("")
    sc = a.oa_id.map(lambda w: set(G.S(study_countries.get(w)).split("|")) - {""})
    a["local"] = [bool(set(i.split("|")) & s) if i and s else None for i, s in zip(a.iso3, sc)]
    a = a[a.local.notna()]
    g = a.groupby(["oa_id", "role"]).local
    return pd.DataFrame({"by_local": g.agg(lambda s: bool(s.any())), "by_foreign": g.agg(lambda s: bool((~s.astype(bool)).any()))}).reset_index()


def hands_and_minds(roles: pd.DataFrame) -> pd.DataFrame:
    """Per paper: local_hands (fieldwork / lab / resources by a local author), local_minds (conception, analysis,
    writing, supervision or funding by a local author), foreign_minds; pattern 'local hands, foreign minds' when
    local authors appear only in hands roles and conceiving roles are all foreign."""
    out = []
    for w, g in roles.groupby("oa_id"):
        h = g[g.role.isin(HANDS)]
        m = g[g.role.isin(CONCEIVE)]
        lh, lm, fm = bool(h.by_local.any()), bool(m.by_local.any()), bool(m.by_foreign.any())
        out.append({"oa_id": w, "local_hands": lh, "local_minds": lm, "foreign_minds": fm,
                    "local_hands_foreign_minds": lh and fm and not lm})
    return pd.DataFrame(out, columns=["oa_id", "local_hands", "local_minds", "foreign_minds", "local_hands_foreign_minds"])


# ---------------------------------------------------------------- inferred gender (private)
def load_gender(cache_path, prob_min: float = 0.90) -> dict:
    """{"Full Name||CC": "F"/"M"} from the notebook-05 cache (JSON lines); consensus answers only."""
    out = {}
    if not cache_path or not Path(cache_path).is_file():        # empty path = "." (a folder): no cache
        return out
    p = Path(cache_path)
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("gender") in ("male", "female") and float(d.get("prob") or 0) >= prob_min:
                out[d["key"]] = "F" if d["gender"] == "female" else "M"
    return out


def gender_of(name: str, country2: str, cache: dict, by_name: dict | None = None) -> str:
    k = f"{G.S(name).strip()}||{G.S(country2).strip().upper()}"
    if k in cache:
        return cache[k]
    if by_name is not None:
        return by_name.get(G.S(name).strip(), "unknown")
    return "unknown"


def name_index(cache: dict) -> dict:
    """Name -> gender when every cached country agrees (a fallback for authors whose country differs)."""
    seen: dict[str, set] = {}
    for k, g in cache.items():
        seen.setdefault(k.split("||")[0], set()).add(g)
    return {n: next(iter(g)) for n, g in seen.items() if len(g) == 1}


def gender_positions(auth: pd.DataFrame, cache: dict) -> pd.DataFrame:
    """auth: oa_id, author_order, author_name (or raw_author_name), countries (ISO2 '|'). Per paper: first_gender,
    last_gender (single authors: last = first), n_women, n_known, n_authors."""
    byn = name_index(cache)
    a = auth.sort_values(["oa_id", "author_order"]).copy()
    col = lambda k: a[k].fillna("") if k in a else pd.Series("", index=a.index)
    a["g"] = [gender_of(G.S(n) or G.S(r), (G.S(c).split("|") or [""])[0], cache, byn)
              for n, r, c in zip(col("author_name"), col("raw_author_name"), col("countries"))]
    g = a.groupby("oa_id").g
    return pd.DataFrame({"first_gender": g.first(), "last_gender": g.last(), "n_authors": g.size(),
                         "n_known": g.agg(lambda s: int(s.ne("unknown").sum())),
                         "n_women": g.agg(lambda s: int(s.eq("F").sum()))}).reset_index()
