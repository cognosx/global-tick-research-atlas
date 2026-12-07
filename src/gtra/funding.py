"""
Who pays for tick research: funders and grant numbers per paper, from three sources, without an LLM.

    openalex    OpenAlex funders + awards of the harvest (works.oa_funder_ids / oa_funders, awards.parquet)
    jats        structured funding of the full text (documents.parquet "funders": JATS funding-group, TEI funder)
    text        funding and acknowledgement sections of the full text: funders found by name or acronym (the
                corpus's own funder list, with OpenAlex alternate names), grant numbers next to them, and the
                papers that declare NO funding

    from_openalex(works, awards)                 rows (oa_id, funder_id, funder_name, award, source)
    from_documents(documents)                    rows from the structured funding of the full text
    funding_text_from_store(path, ids)           {work_id: text of the funding / acknowledgement sections}
    FunderMeta(cache_path, fetch)                OpenAlex funder records (country, alternate names, Crossref id),
                                                 cached; .lookup(ids), .by_crossref(dois)
    Dictionary(meta)                             funder names / acronyms -> funder id, for the text rules
    from_text(texts, dictionary)                 rows found in the text + status per paper
    status(texts)                                funded / no_external_but_support / declared_unfunded / not_stated per paper
    combine(*row_tables, meta)                   one row per paper x funder (union of sources, country added)
    per_paper(rows, status, papers)              one row per paper: funded, n_funders, funder countries, sources
    coverage(pp)                                 how much each source adds
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from . import screen_llm as G

COLS = ["oa_id", "funder_id", "funder_name", "award", "source"]
FUND_SECTIONS = ("funding", "acknowledgements")          # conflicts left out: "X received fees from Bayer" is not funding
SCAN_SECTIONS = ("other", "discussion", "conclusion", "conflicts", "author_contrib", "supplementary", "ethics",
                 "consent", "data_availability", "appendix")
# a funding sentence outside the funding sections (back matter merged into the last section by PDF / HTML parsers)
STRONG = re.compile(r"(?i)\b(?:this|the|our|present) (?:work|study|research|project|survey|investigation|article|paper)"
                    r"\b[^.;]{0,60}\b(?:was|were|is|has been|have been)\s+(?:\w+\s+){0,2}(?:supported|funded|financed|"
                    r"sponsored)\b|\b(?:funded|financed) by\b|\bsupported (?:in part |partly |financially )?by (?:a |the )?"
                    r"(?:grants?|funds?|fellowships?)\b|\bgrant (?:no|number|nr|#)\b|\bfinancial support (?:was )?"
                    r"(?:provided|received|from)\b")
_COI = re.compile(r"(?i)\b(?:consult\w*|honorari\w*|speaker\w*|employee|employed by|advisory board|shares|stock|"
                  r"competing|conflict|patent)\b")


def _split(x) -> list[str]:
    return [p.strip() for p in re.split(r"\s*\|\s*", G.S(x)) if p.strip()]


def from_openalex(works: pd.DataFrame, awards: pd.DataFrame | None = None) -> pd.DataFrame:
    """Funders of the OpenAlex harvest. Awards give funder + grant number; works.oa_funder_ids adds the funders
    named without a grant."""
    rows = []
    if awards is not None and len(awards):
        for r in awards.itertuples(index=False):
            rows.append({"oa_id": r.oa_id, "funder_id": G.S(r.funder_id), "funder_name": G.S(r.funder_name),
                         "award": G.S(r.funder_award_id), "source": "openalex"})
    if "oa_funder_ids" in works:
        for w, ids, names in zip(works.oa_id, works.oa_funder_ids, works.get("oa_funders", works.oa_funder_ids)):
            ids, names = _split(ids), _split(names)
            for i, f in enumerate(ids):
                rows.append({"oa_id": w, "funder_id": f, "funder_name": names[i] if i < len(names) else "",
                             "award": "", "source": "openalex"})
    t = pd.DataFrame(rows, columns=COLS)
    t["oa_id"] = t.oa_id.map(G.short_id)
    return _dedupe(t)


def _dedupe(t: pd.DataFrame) -> pd.DataFrame:
    """One row per paper x funder x award; a funder row without award is dropped when the same funder has one."""
    if t.empty:
        return t
    t = t.drop_duplicates(["oa_id", "funder_id", "funder_name", "award", "source"])
    key = t.funder_id.where(t.funder_id.ne(""), t.funder_name.str.lower())
    has_award = t.assign(k=key).groupby(["oa_id", "k"]).award.transform(lambda a: a.ne("").any())
    return t[~(t.award.eq("") & has_award)].reset_index(drop=True)


_CROSSREF = re.compile(r"10\.13039/(\d+)")


def from_documents(documents: pd.DataFrame) -> pd.DataFrame:
    """Structured funding of the full text (documents.parquet, column 'funders' = JSON list of {name, funder_id,
    award}). funder_id holds a Crossref funder DOI when the publisher gave one: kept as 'crossref:<number>'."""
    rows = []
    for w, js in zip(documents.work_id, documents.funders):
        try:
            fs = json.loads(js) if G.S(js) else []
        except ValueError:
            fs = []
        for f in fs:
            m = _CROSSREF.search(G.S(f.get("funder_id")) + " " + G.S(f.get("name")))
            rows.append({"oa_id": w, "funder_id": f"crossref:{m.group(1)}" if m else "",
                         "funder_name": _CROSSREF.sub("", G.S(f.get("name"))).strip(" ,;"),
                         "award": G.S(f.get("award")), "source": "jats"})
    return pd.DataFrame(rows, columns=COLS)


def funding_text_from_store(path, ids, kinds=FUND_SECTIONS, scan=SCAN_SECTIONS) -> dict[str, str]:
    """{work_id: funding + acknowledgement text}, streamed from sections.parquet, plus the strong funding sentences
    ("This study was funded by ...", "supported by grant no ...") found in other sections: PDF and HTML parsers
    often merge the back matter into the last section or lose its heading. Conflict-of-interest sentences
    (consulting, honoraria, employment) are not taken."""
    import pyarrow.dataset as ds
    d = ds.dataset(str(path))
    flt = ds.field("canonical").isin(list(kinds) + list(scan)) & ds.field("work_id").isin(list(set(ids)))
    out: dict[str, list] = {}
    for b in d.to_batches(columns=["work_id", "order", "canonical", "text"], filter=flt):
        for w, o, c, x in b.to_pandas().itertuples(index=False):
            x = G.S(x)
            if c in kinds:
                out.setdefault(w, []).append((o, x))
            elif STRONG.search(x):
                keep = [z for z in re.split(r"(?<=[.;])\s+(?=[A-Z(])", x) if STRONG.search(z) and not _COI.search(z)]
                if keep:
                    out.setdefault(w, []).append((o, " ".join(keep)))
    return {w: "\n".join(x for o, x in sorted(v)) for w, v in out.items()}


# ---------------------------------------------------------------- funder metadata (OpenAlex /funders)
class FunderMeta:  # noqa: D101
    """OpenAlex funder records, cached in one JSON file: {funder_id: {name, country, alt, crossref}}.
    fetch(url) -> dict (requests in Colab; a fake in the tests)."""
    API = "https://api.openalex.org/funders"

    def __init__(self, cache_path, fetch=None, mailto: str = "cognosxx@gmail.com"):
        self.failed = 0
        self.path = Path(cache_path)
        self.fetch, self.mailto = fetch, mailto
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.crossref = {v.get("crossref"): k for k, v in self.data.items()
                         if isinstance(v, dict) and v.get("crossref")}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False))

    @staticmethod
    def _rec(r: dict) -> tuple[str, dict]:
        ids = r.get("ids") or {}
        return G.short_id(r.get("id")), {"name": G.S(r.get("display_name")), "country": G.S(r.get("country_code")),
                                         "alt": [G.S(a) for a in r.get("alternate_titles") or []],
                                         "crossref": G.S(ids.get("crossref")), "ror": G.short_id(ids.get("ror")),
                                         "homepage": G.S(r.get("homepage_url")),
                                         "description": G.S(r.get("description"))[:200]}

    def lookup(self, ids) -> dict:
        todo = sorted({G.short_id(i) for i in ids if G.S(i).startswith("F")} - set(self.data))
        sel = "id,display_name,country_code,alternate_titles,ids,homepage_url,description"
        for i in range(0, len(todo), 50) if self.fetch else []:
            js = self.fetch(f"{self.API}?filter=openalex:{'|'.join(todo[i:i + 50])}&per-page=50&select={sel}"
                            f"&mailto={self.mailto}")
            for r in (js or {}).get("results", []):
                k, v = self._rec(r)
                self.data[k] = v
            if isinstance(js, dict) and "results" in js:          # answered: ids OpenAlex does not know get a blank
                for k in todo[i:i + 50]:
                    self.data.setdefault(k, {"name": "", "country": "", "alt": [], "crossref": ""})
            else:
                self.failed += 1
        if todo and self.fetch:
            self._save()
            self.crossref = {v.get("crossref"): k for k, v in self.data.items()
                             if isinstance(v, dict) and v.get("crossref")}
        return {G.short_id(i): self.data.get(G.short_id(i), {}) for i in ids}

    def by_crossref(self, numbers) -> dict:
        """{crossref number: OpenAlex funder id} (asks OpenAlex for the ones not cached)."""
        todo = sorted({G.S(n) for n in numbers if G.S(n)} - set(self.crossref))
        sel = "id,display_name,country_code,alternate_titles,ids,homepage_url,description"
        for i in range(0, len(todo), 50) if self.fetch else []:
            js = self.fetch(f"{self.API}?filter=ids.crossref:{'|'.join(todo[i:i + 50])}&per-page=50&select={sel}"
                            f"&mailto={self.mailto}")
            for r in (js or {}).get("results", []):
                k, v = self._rec(r)
                self.data[k] = v
                if v["crossref"]:
                    self.crossref[v["crossref"]] = k
        if todo and self.fetch:
            self._save()
        return {n: self.crossref.get(G.S(n), "") for n in numbers}

    def candidates(self, names) -> dict:
        """{name as written: [candidate funder ids]}: OpenAlex funder search (5 hits), cached; the records are
        added to the metadata."""
        self.data.pop("__candidates__", None)            # v1 cache: failed searches were stored as empty lists
        self.data.setdefault("__candidates_v2__", {})
        cache = self.data["__candidates_v2__"]
        todo = sorted({G.S(n).strip() for n in names if G.S(n).strip()} - set(cache))
        sel = "id,display_name,country_code,alternate_titles,ids,homepage_url,description"
        for n in todo if self.fetch else []:
            q = re.sub(r"\s*\([^)]*\)", "", n).strip() or n
            js = self.fetch(f"{self.API}?search={_quote(q)}&per-page=8&select={sel}&mailto={self.mailto}")
            if not isinstance(js, dict) or "results" not in js:
                self.failed += 1                          # not cached: asked again next run
                continue
            ids = []
            for r in (js or {}).get("results", []):
                k, v = self._rec(r)
                self.data.setdefault(k, v)
                ids.append(k)
            cache[n] = ids
        if todo and self.fetch:
            self._save()
        return {n: cache.get(G.S(n).strip(), []) for n in names}

    failed = 0

    def search(self, names, countries=None) -> dict:
        """{name as written: OpenAlex funder id or ""}. A hit is accepted when its name or an alternate name agrees
        with the written name (token-sort similarity >= 88, or the acronym in brackets / the whole name equals an
        alternate name); when several agree, the one based in the given countries (ISO2) wins; else "" (ambiguous:
        "National Research Foundation" without a South African or Korean author)."""
        countries = set(countries or ())
        out = {}
        for n, ids in self.candidates(names).items():
            ok = self._agree(n, ids)
            local = [k for k in ok if self.data.get(k, {}).get("country") in countries]
            if not local and countries and len(countries) <= 2 and (len(ok) != 1):
                # generic names ("Ministry of Education", "National Science Foundation"): ask again with the country
                for c in sorted(countries):
                    cn = _country_name(c)
                    if cn:
                        q2 = f"{_strip_the(n)} {cn}"
                        ids2 = self.candidates([q2])[q2]
                        local += [k for k in self._agree(n, ids2, cn) if self.data.get(k, {}).get("country") == c]
            # OpenAlex ranks the main funder first: the first agreeing funder of the authors' country wins; else a
            # single funder whose name or alternate name is exactly the written name
            q = _strip_the(re.sub(r"\s*\([^)]*\)", "", n)).lower()
            exact = [k for k in ok if q in {_strip_the(x).lower() for x in [self.data.get(k, {}).get("name", "")]
                                             + list(self.data.get(k, {}).get("alt") or [])}]
            out[n] = local[0] if local else ok[0] if len(ok) == 1 else exact[0] if len(exact) == 1 else ""
        return out

    def _agree(self, n: str, ids: list, country_name: str = "") -> list:
        from rapidfuzz import fuzz
        q = _strip_the(re.sub(r"\s*\([^)]*\)", "", n)).lower()
        acr = re.search(r"\(([A-Z][A-Za-z\-]{1,12})\)", n)
        ok = []
        for k in ids:
            v = self.data.get(k, {})
            cand = [v.get("name", "")] + list(v.get("alt") or [])
            cand += [re.sub(re.escape(country_name), "", G.S(c), flags=re.I) for c in cand] if country_name else []
            qn = _no_country(q)
            if any(fuzz.token_sort_ratio(q, _strip_the(G.S(c)).lower().strip(" ,.-")) >= 88 for c in cand) or (
                    qn and any(qn == _no_country(G.S(c).lower()) for c in cand)) or (
                    acr and acr.group(1) in v.get("alt", [])) or _strip_the(n) in v.get("alt", []):
                ok.append(k)
        return ok


def _strip_the(x: str) -> str:
    return re.sub(r"(?i)^the\s+", "", G.S(x).strip())


def _country_name(iso2: str) -> str:
    try:
        import pycountry
        r = pycountry.countries.get(alpha_2=iso2)
        return getattr(r, "common_name", None) or r.name if r else ""
    except Exception:
        return ""


def _no_country(x: str) -> str:
    """'national research foundation of south africa' -> 'national research foundation' (2+ words left, else "")."""
    k = re.sub(r"[^a-z ]", " ", _strip_the(G.S(x)).lower())
    k = re.sub(r"\b(?:" + "|".join(_COUNTRY_WORDS()) + r")\b", " ", k)
    k = re.sub(r"\b(?:of|the|republic|people s|peoples)\b", " ", k)
    k = re.sub(r"\s+", " ", k).strip()
    return k if len(k.split()) >= 2 else ""


def _name_keys(v: dict) -> set:
    """Names of a funder for comparing funders: name + alternate names, without acronyms, lower case, without
    country names ("National Research Foundation of Korea" -> "national research foundation")."""
    out = set()
    for n in [v.get("name", "")] + list(v.get("alt") or []):
        n = G.S(n).strip()
        if not n or re.fullmatch(r"[A-Z][A-Za-z0-9&\-]{1,11}", n):
            continue
        k = re.sub(r"[^a-z ]", " ", _strip_the(n).lower())
        k = re.sub(r"\b(?:" + "|".join(_COUNTRY_WORDS()) + r")\b", " ", k)
        k = re.sub(r"\b(?:of|the|republic|people s|peoples)\b", " ", k)
        k = re.sub(r"\s+", " ", k).strip()
        if len(k.split()) >= 2:
            out.add(k)
    return out


_CW: list = []


def _COUNTRY_WORDS() -> list:
    if not _CW:
        try:
            import pycountry
            for c in pycountry.countries:
                for n in (c.name, getattr(c, "common_name", None)):
                    if n:
                        _CW.append(re.escape(re.sub(r"[^a-z ]", " ", n.lower()).strip()))
        except Exception:
            pass
        _CW.extend(["korea", "taiwan", "china", "usa", "u s", "uk", "london", "pakistan", "mauritius", "india",
                    "south africa", "brazil", "brasil"])
    return _CW


def _quote(x: str) -> str:
    from urllib.parse import quote
    return quote(x)


def resolve_names(rows: pd.DataFrame, meta: FunderMeta, countries: dict | None = None) -> pd.DataFrame:
    """Funders written in the text but not identified (funder_id empty) -> OpenAlex funder id when the funder
    search agrees, using the paper's author countries (ISO2) for names shared by several funders."""
    t = rows.copy()
    countries = countries or {}
    todo = t.funder_id.eq("") & t.funder_name.ne("")
    if todo.any():
        meta.candidates(t.loc[todo, "funder_name"].unique())
        t.loc[todo, "funder_id"] = [meta.search([n], countries.get(w, set())).get(n, "")
                                    for w, n in zip(t.loc[todo, "oa_id"], t.loc[todo, "funder_name"])]
    return t


_JUNK = {"", "unknown", "none", "n/a", "na", "not applicable", "no funding"}


def _variants(name: str) -> list[str]:
    """'National Institute of Allergy and Infectious Diseases Extramural Activities : NIAID' -> the whole name, the
    part before ':' and the acronym; 'Conselho ... (CNPq)' -> the name without brackets and 'CNPq'."""
    n = re.sub(r"\s+", " ", G.S(name)).strip(" ,;.")
    out = [n]
    if ":" in n:
        a, b = [x.strip() for x in n.split(":", 1)]
        out += [a, b]
    m = re.search(r"\(([^()]{2,15})\)\s*$", n)
    if m:
        out += [n[:m.start()].strip(), m.group(1).strip()]
    return [x for x in dict.fromkeys(out) if x]


def link_names(rows: pd.DataFrame, dictionary: "Dictionary", meta: FunderMeta, countries: dict | None = None,
               search: bool = True) -> pd.DataFrame:
    """Rows with a written funder name and no funder id (structured JATS funding, names found by pattern): the
    whole name, the part before ':' or the acronym in brackets looked up in the dictionary (exact, the authors'
    countries for shared names), then the OpenAlex funder search. 'unknown' / 'none' names are dropped."""
    countries = countries or {}
    t = rows[~rows.funder_name.fillna("").str.strip().str.lower().isin(_JUNK) | rows.award.fillna("").ne("")].copy()
    t.loc[t.funder_name.fillna("").str.strip().str.lower().isin(_JUNK), "funder_name"] = ""
    for i, (w, f, n) in enumerate(zip(t.oa_id, t.funder_id, t.funder_name)):
        if f or not n:
            continue
        here = countries.get(w, set())
        for v in _variants(n):
            cands = dictionary.names.get(v.lower()) or dictionary.acronyms.get(v) or []
            pick = _pick(cands, here, dictionary.meta, v) if cands else ""
            if pick:
                t.iat[i, t.columns.get_loc("funder_id")] = pick
                break
    return resolve_names(t, meta, countries) if search else t


def recheck_openalex(rows: pd.DataFrame, meta: FunderMeta, countries: dict) -> pd.DataFrame:
    """OpenAlex sometimes links a funder to the wrong one of several funders that share a name or acronym (the
    Pakistani "HEC" linked to the Higher Education Commission of Mauritius). A row is moved to the other funder
    when: its funder is based outside every author country, and a funder of the metadata with the same name (or
    alternate name; acronyms and country names left out, so "ARS" or "MEC" never decide) is based in an author
    country. Moved rows keep source 'openalex' and get
    'reassigned' = the old funder id."""
    t = rows.copy()
    t["reassigned"] = ""
    away = {f for w, f in zip(t.oa_id, t.funder_id) if countries.get(w)
            and meta.data.get(f, {}).get("country") and meta.data[f]["country"] not in countries[w]}
    if meta.fetch and away:                      # ask OpenAlex which other funders share their names (cached)
        meta.candidates(sorted({n for f in away for n in [meta.data[f]["name"]] + list(meta.data[f].get("alt") or [])
                                if G.S(n).strip()}))
    data = {k: v for k, v in meta.data.items() if k.startswith("F") and isinstance(v, dict)}
    keys, fk = {}, {}
    for k, v in data.items():
        fk[k] = _name_keys(v)
        for n in fk[k]:
            keys.setdefault(n, set()).add(k)
    for i, (w, f) in enumerate(zip(t.oa_id, t.funder_id)):
        v = data.get(f)
        here = countries.get(w, set())
        if not v or not here or not v.get("country") or v["country"] in here:
            continue
        others = set().union(set(), *[keys.get(n, set()) for n in fk.get(f, set())]) - {f}
        local = [o for o in others if data[o].get("country") in here
                 and not re.search(r"(?i)\b(?:london|office|branch|representation|liaison)\b", data[o].get("name", ""))]
        if len(local) == 1:
            t.iat[i, t.columns.get_loc("reassigned")] = f
            t.iat[i, t.columns.get_loc("funder_id")] = local[0]
            t.iat[i, t.columns.get_loc("funder_name")] = data[local[0]].get("name", "")
    return t


# ---------------------------------------------------------------- funders in the text
_ACR_STOP = {"HPC", "NGS", "SNP", "BSL", "QPCR", "GPS", "DNA", "RNA", "PCR", "USA", "UK", "MTA", "CI", "SD", "ID", "NA", "IT", "OR", "ITS",
             "PhD", "MSc", "BSc", "GIS", "GPS", "QC", "IRB", "SEM", "TEM", "ELISA", "IFA", "COI", "AI"}
_STOP = {"the", "and", "for", "of", "national", "foundation", "ministry", "council", "university", "institute",
         "science", "research", "fund", "program", "programme", "agency", "center", "centre", "health"}
# words of names made only of common words ("Research and Development", "Technology Development", "Innovation
# Fund", "The Research Council"): such a name counts only when it stands alone, not inside a longer name
_GENERIC = _STOP | {"development", "technology", "technological", "innovation", "education", "government",
                    "commission", "department", "office", "society", "academy", "sciences", "medical", "public",
                    "general", "state", "federal", "scientific", "higher", "key", "basic", "applied", "grant",
                    "grants", "board", "trust", "association", "service", "services", "laboratory", "a", "in", "on"}
_FUNC = {"the", "by", "from", "of", "and", "to", "a", "an", "with", "through", "via", "under", "in", "for", "thank",
         "thanks", "support", "supported", "funded", "funding", "grant", "grants", "this", "we", "also", "partly",
         "partially", "jointly"}


def _embedded(text: str, a: int, b: int) -> bool:
    """True when a match is part of a longer capitalised name: 'Japan Agency for Medical [Research and Development]',
    '[Research Council] of Lithuania', '[Research and Development] Program'."""
    before = re.findall(r"([A-Za-z\u00C0-\u024F][\w\u00C0-\u024F'’.-]*)\s*$", text[:a])
    if before and before[0][:1].isupper() and before[0].lower() not in _FUNC:
        return True
    after = text[b:b + 40]
    return bool(re.match(r"\s+(?:of|for|in|de|do|da)\s+(?:the\s+)?[A-Z]|\s*[-–]?\s*[A-Z][a-z]", after) or
                re.match(r"\s+(?:and|&)\s+[A-Z][a-z]+\s+(?:Program|Fund|Council|Foundation)", after))


class Dictionary:
    """Funder names and acronyms -> funder id. Built from the funder metadata (names + alternate titles).
    Acronyms (2-10 capitals) are matched case-sensitive as whole words; names case-insensitive. A name of one
    generic word ("Science") is never used."""

    def __init__(self, meta: dict, priority: dict | None = None):
        """priority: {funder_id: papers in the corpus}; when two funders share a name (a national office and its
        London branch), the more frequent one wins."""
        names, acr = {}, {}
        priority = priority or {}
        self.meta = meta
        for fid, v in sorted(((k, v) for k, v in meta.items() if k.startswith("F") and isinstance(v, dict)),
                             key=lambda kv: -priority.get(kv[0], 0)):
            official = re.sub(r"\s+", " ", G.S(v.get("name", ""))).strip()
            for n in [v.get("name", "")] + list(v.get("alt") or []):
                n = re.sub(r"\s+", " ", G.S(n)).strip()
                if not n:
                    continue
                words = n.lower().split()
                # an alternate name of 1-2 words ("Global Health") is too generic; the official name is used
                # when it has 3+ words or a word that is not generic ("National Science Foundation" is kept)
                if n != official and len(words) <= 2 and not re.fullmatch(r"[A-Z][A-Za-z0-9&\-]{1,9}", n):
                    continue
                if re.fullmatch(r"[A-Z][A-Za-z0-9&\-]{1,9}", n) and sum(ch.isupper() for ch in n) >= 2:
                    if n not in _ACR_STOP and len(n) >= 3:
                        acr.setdefault(n, [])
                        if fid not in acr[n]:
                            acr[n].append(fid)
                elif len(n) >= 8 and (len(words) >= 3 or not set(words) <= _STOP):
                    names.setdefault(n.lower(), [])
                    if fid not in names[n.lower()]:
                        names[n.lower()].append(fid)
        self.names, self.acronyms = names, acr
        shared = set()                         # names / acronyms that are generic: the same words name another funder
        for k, fids in list(names.items()) + list(acr.items()):
            if len(fids) > 1:
                shared.update(fids)
        _SHARED.update({f: True for f in shared})
        parts = sorted(names, key=len, reverse=True)
        self._name_rx = [re.compile(r"\b" + "|".join(re.escape(p) for p in parts[i:i + 400]) + r"\b", re.I)
                         for i in range(0, len(parts), 400)] if parts else []
        self._acr_rx = re.compile(r"(?<![\w-])(" + "|".join(re.escape(a) for a in sorted(acr, key=len, reverse=True))
                                  + r")(?![\w-])") if acr else None

    def find(self, text: str) -> list[tuple[int, int, list]]:
        """(start, end, candidate funder ids, most frequent first), longest match first, no overlaps."""
        hits = []
        for rx in self._name_rx:
            hits += [(m.start(), m.end(), self.names[m.group(0).lower()]) for m in rx.finditer(text)
                     if m.group(0).lower() in self.names and not (
                         set(re.findall(r"\w+", m.group(0).lower())) <= _GENERIC and _embedded(text, m.start(), m.end()))]
        if self._acr_rx:
            hits += [(m.start(), m.end(), self.acronyms[m.group(1)]) for m in self._acr_rx.finditer(text)]
        hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
        out, end = [], -1
        for h in hits:
            if h[0] >= end:
                out.append(h)
                end = h[1]
        return out


_GRANT = re.compile(r"(?<![\w/.-])((?=[A-Za-z0-9/.\-]*\d{3})[A-Z]{0,8}[\- ]?[A-Za-z0-9]*\d[A-Za-z0-9/.\-]{3,}[A-Za-z0-9])"
                    r"(?![\w/-])")
_NOT_GRANT = re.compile(r"^(?:19|20)\d\d$|^10\.\d{4,}|^\d{1,3}(?:\.\d+)?$|^\d{1,2}/\d{1,2}/\d{2,4}$")
_ADJ = r"(?:(?:specific|external|financial|dedicated|particular|any|direct|extramural|outside)\s+){0,3}"
UNFUNDED = re.compile(r"(?i)funding\W{0,6}(?:not applicable|none|n/?a)\b|\b(?:(?:this|the) (?:research|study|work|"
                      r"article|project) (?:has )?(?:received|was conducted without|did not receive) (?:no )?" + _ADJ +
                      r"(?:grants?|funding|financial support)|(?:received|receive|did not receive) (?:no|any) " + _ADJ +
                      r"(?:grants?|funding|financial support)|no " + _ADJ + r"(?:funding|financial support|grants?) "
                      r"(?:was|were|has been) (?:received|obtained|provided|used)|not (?:supported|funded) by any|"
                      r"without (?:any )?" + _ADJ + r"funding|self[- ]funded|\bunfunded\b|\bno " + _ADJ + r"funding\b|"
                      r"(?:funded|financed|provided) by the authors|authors? (?:themselves|personally) (?:funded|financed))")
APC = re.compile(r"(?i)\b(?:APC|article processing charges?|publication (?:fee|costs?|charges?)|open access "
                 r"(?:funding|fee|publication|charges?))\b")
FUNDED = re.compile(r"(?i)\b(?:funded|supported|financed|sponsored|grants?|award(?:ed)?|fellowships?|scholarships?|"
                    r"bursar(?:y|ies)|grant-in-aids?|financial "
                    r"(?:support|assistance)|funding)\b")


def status(texts: dict) -> dict:
    """Per paper, from the funding + acknowledgement text:
      funded              a funding sentence
      no_external_but_support   "no external funding", yet support is named (own university, scholarships, an
                          internal programme), or only the open-access fee (APC) was paid
      declared_unfunded   "received no funding", "Funding: not applicable", "self-funded", and nothing else
      not_stated          text, but no funding statement."""
    out = {}
    for w, t in texts.items():
        t = G.S(t)
        sents = sentences(t)
        paid = [z for z in sents if (MONEY.search(z) or re.search(r"(?i)\b(?:funded|supported|financed|sponsored) by\b|"
                                                                   r"\bfinancial (?:support|assistance)\b", z))
                and not UNFUNDED.search(z) and not re.search(r"(?i)\bfunders? (?:had|have|played) no\b", z)]
        if UNFUNDED.search(t):
            out[w] = "no_external_but_support" if paid else "declared_unfunded"
        elif paid and all(APC.search(z) for z in paid):
            out[w] = "no_external_but_support"
        else:
            out[w] = "funded" if FUNDED.search(t) else "not_stated"
    return out


_LINK = r"(?:of|for|and|the|de|da|do|dos|das|du|des|del|la|le|à|a|al|für|und|y|e|et|em|on|in|&)"
_NAMED = re.compile(r"(?:funded|supported|financed|sponsored|granted)\s+(?:in part\s+|partly\s+|partially\s+)?"
                    r"(?:by|from)\s+(?:a\s+grant\s+from\s+|grants?\s+from\s+)?(?:the\s+)?"
                    r"([A-Z][\w’'\-]+(?:\s+(?:" + _LINK + r"\s+)*[A-Z][\w’'\-]+){0,9}(?:\s*\([A-Z][A-Za-z\-]{1,12}\))?)")


_BAD_NAME = re.compile(r"(?i)^(?:the\s+)?(?:dr|prof|professor|mr|mrs|ms|umr|cnrs umr|grant|grants|project|projects|"
                       r"contract|cooperative agreement|agreement|award|program|programme|fellowship|funds?|"
                       r"[A-Z]{1,3})\b(?:\s+(?:number|no|nos|n°))?\.?$|^(?:the\s+)?(?:dr|prof)\b")


def _pick(cands: list, here: set, meta: dict, written: str = "") -> str:
    """One funder among the candidates of a name / acronym: the only one, else the one based in a country of the
    paper's authors; "" when ambiguous (the name as written then goes to resolve_names, which searches OpenAlex
    with the authors' countries). A single candidate based outside the authors' countries is kept only when the
    text gives its full official name or when no other funder shares the words (CNPq, FAPESP, JSPS from abroad are
    fine; "HEC", "Higher Education Commission", "MRC" may belong to another country's funder)."""
    if len(cands) == 1:
        m = meta.get(cands[0], {})
        c = m.get("country", "")
        full = G.S(written).lower() == G.S(m.get("name")).lower()
        return cands[0] if not here or not c or c in here or full or not _SHARED.get(cands[0]) else ""
    local = [f for f in cands if meta.get(f, {}).get("country", "") in here]
    return local[0] if len(local) == 1 else ""


_SHARED: dict = {}


_ABBR = re.compile(r"(?i)\b(?:no|nos|nr|n°|grant|e\.g|i\.e|et al|dr|prof|fig|vol|approx|ca|inc|ltd|co|st|mr|mrs|ms|"
                   r"univ|dept|resp|incl)\.$|(?:^|\s)[A-Z]\.$")


def sentences(text: str) -> list[str]:
    """Sentences of a funding text; no cut after "No.", "Grant.", "et al.", "Dr.", initials ("M. J."), so that a
    grant number or a person's initials do not split a funding sentence."""
    parts = re.split(r"(?<=[.;])\s+(?=[A-Z(\d])", G.S(text))
    out = []
    for p in parts:
        if out and (_ABBR.search(out[-1]) or len(out[-1]) < 4):
            out[-1] += " " + p
        else:
            out.append(p)
    return out


FACILITY = re.compile(r"(?i)\b(?:facilit(?:y|ies)|computing|computational (?:resources|grant)|infrastructure|"
                      r"high[- ]performance|providing (?:the )?(?:samples?|data|strains?|materials?|ticks|antibod\w+|"
                      r"cells?|isolates?|access)|technical (?:support|assistance|help)|for (?:help|assistance|advice|"
                      r"access|permission|hosting)|logistic\w* support|hospitality)\b")
MONEY = re.compile(r"(?i)\b(?:fund(?:ed|ing|s)?|financ\w+|grants? (?:no|number|from|agreement)|award\w*|"
                   r"fellowships?|scholarships?|bursar\w+|stipends?)\b")
_CLAUSE = re.compile(r";|,\s+(?:and\s+)?(?:the|by|from|a|an)\s|\s+and\s+(?:the|by|from|a|an)\s|\.\s")


_THANKS = re.compile(r"(?i)\b(?:thank\w*|grateful|gratitude|acknowledg\w*|indebted|appreciat\w*)\b")
_PURPOSE = re.compile(r"(?i)\bfor (?:the |their |its |his |her |kindly |generously )?((?:\w+[\s-]?){1,4})")
_NOT_MONEY_PURPOSE = re.compile(r"(?i)^(?:technical|assistance|help|helping|advice|access|providing|provision|"
                                r"samples?|sampling|collect\w*|logistic\w*|hosting|hospitality|comments?|reading|"
                                r"reviewing|editing|language|statistical|analys\w*|sequencing|laboratory|lab|field|"
                                r"permission|permits?|use|the use|supplying|sharing|maps?|data|support with|"
                                r"their (?:help|support)|valuable|useful|insightful|excellent|expert|kind)")


def _thanked_not_paid(sent: str, end: int) -> bool:
    """In a thanks sentence, the purpose that follows a name decides: "the McGill ... Centre for technical
    assistance" is not funding, "the Ouranos Consortium ... for funding" is."""
    if not _THANKS.search(sent):
        return False
    m = _PURPOSE.search(sent, end)
    if not m:
        return False
    p = m.group(1)
    return bool(_NOT_MONEY_PURPOSE.search(p)) and not MONEY.search(p)


def from_text(texts: dict, dictionary: Dictionary, countries: dict | None = None) -> pd.DataFrame:
    """Funders named in the funding / acknowledgement text, with the grant numbers that follow them in the same
    sentence (before the next funder). Funders not in the dictionary are kept as written ('funded by the X
    Agency'), funder_id empty, for resolve_names(); grant numbers in a funding sentence with no funder are kept
    with an empty funder. countries: {oa_id: set of ISO2 author countries}, to choose between funders that share a
    name or acronym ("HEC", "National Research Foundation", "MRC")."""
    rows = []
    countries = countries or {}
    for w, t in texts.items():
        here = countries.get(w, set())
        for sent in sentences(t):
            if not FUNDED.search(sent) or (FACILITY.search(sent) and not MONEY.search(sent)) or UNFUNDED.search(sent) \
                    or (APC.search(sent) and not re.search(r"(?i)\b(?:research|study|work|project)\b", sent)):
                continue
            hits = [(a, b, _pick(c, here, dictionary.meta, sent[a:b])) for a, b, c in dictionary.find(sent)
                    if not _thanked_not_paid(sent, b)]
            for m in _NAMED.finditer(sent):
                if _BAD_NAME.match(m.group(1)) or len(m.group(1)) < 4 or _thanked_not_paid(sent, m.end(1)):
                    continue
                if not any(h[0] < m.end(1) and m.start(1) < h[1] for h in hits):
                    hits.append((m.start(1), m.end(1), ""))
            hits.sort()
            if not hits:
                for g in _GRANT.findall(sent):
                    if not _NOT_GRANT.match(g.strip()):
                        rows.append({"oa_id": w, "funder_id": "", "funder_name": "", "award": g.strip(), "source": "text"})
                continue
            for i, (s, e, fid) in enumerate(hits):
                seg = sent[e: hits[i + 1][0] if i + 1 < len(hits) else len(sent)]
                cut = _CLAUSE.search(seg, 3)            # grants belong to the funder of their own clause
                seg = seg[:cut.start()] if cut else seg
                grants = [g.strip() for g in _GRANT.findall(seg) if not _NOT_GRANT.match(g.strip())]
                for g in grants or [""]:
                    rows.append({"oa_id": w, "funder_id": fid, "funder_name": sent[s:e], "award": g, "source": "text"})
    return _dedupe(pd.DataFrame(rows, columns=COLS))


def _award_key(a: str) -> str:
    """Upper-case letters and digits, without a leading 'No', 'Grant', 'Project', 'Code' ("No.31372431" =
    "31372431")."""
    k = re.sub(r"[^A-Z0-9]", "", G.S(a).upper())
    return re.sub(r"^(?:NO|NR|NUMBER|GRANTNO|GRANT|PROJECTNO|PROJECT|CODE|AWARD|CONTRACT)(?=\d)", "", k)


def combine(*tables: pd.DataFrame, meta: FunderMeta | None = None) -> pd.DataFrame:
    """Union of the sources, one row per paper x funder x award; Crossref ids mapped to OpenAlex ids when the
    metadata knows them; funder name and country from the metadata; 'sources' lists who found it."""
    t = pd.concat([x for x in tables if x is not None and len(x)], ignore_index=True) if any(
        x is not None and len(x) for x in tables) else pd.DataFrame(columns=COLS)
    if meta is not None and len(t):
        cr = t.funder_id.str.startswith("crossref:")
        if cr.any():
            m = meta.by_crossref(t.loc[cr, "funder_id"].str[9:].tolist())
            t.loc[cr, "funder_id"] = [m.get(x[9:]) or x for x in t.loc[cr, "funder_id"]]
        info = meta.lookup(t.funder_id[t.funder_id.str.startswith("F")].unique())
        t["funder_country"] = t.funder_id.map(lambda f: info.get(f, {}).get("country", ""))
        t["funder_name"] = [info.get(f, {}).get("name") or n for f, n in zip(t.funder_id, t.funder_name)]
    else:
        t["funder_country"] = ""
    if meta is not None and len(t):
        t = _unify_names(t, meta)
    t["key"] = t.funder_id.where(t.funder_id.ne(""), t.funder_name.str.lower())
    t["award_key"] = t.award.map(_award_key)
    # fragments: "CZ.02.1.01/0.0" next to "CZ.02.1.01/0.0/0.0/16_019/0000759" for the same funder and paper,
    # "0914476" next to "EF-0914476": the shorter one is the same award
    full = t.groupby(["oa_id", "key"]).award_key.agg(lambda a: sorted({x for x in a if x}, key=len)).to_dict()

    def _whole(w, k, a):
        if len(a) < 4:
            return a
        longer = [x for x in full.get((w, k), []) if len(x) > len(a) and a in x]
        return longer[-1] if longer else a
    t["award_key"] = [_whole(w, k, a) for w, k, a in zip(t.oa_id, t.key, t.award_key)]
    g = t.groupby(["oa_id", "key", "award_key"], as_index=False).agg(
        funder_id=("funder_id", "first"), funder_name=("funder_name", "first"),
        award=("award", lambda a: max(a, key=lambda x: len(G.S(x)))),
        funder_country=("funder_country", "first"), sources=("source", lambda s: "; ".join(sorted(set(s)))))
    # a funder row without award is dropped when the same funder has a grant number in that paper
    has = g.groupby(["oa_id", "key"]).award_key.transform(lambda a: a.ne("").any())
    g = g[~(g.award_key.eq("") & has)]
    return g.drop(columns=["key", "award_key"]).reset_index(drop=True)


def _norm_name(x: str) -> str:
    import unicodedata
    x = unicodedata.normalize("NFKD", G.S(x)).encode("ascii", "ignore").decode().lower()
    x = re.sub(r"\([^)]*\)", " ", x)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", _strip_the(x))).strip()


_ACR_RX = r"[A-Z][A-Za-z0-9&\-]{1,11}"


def _unify_names(t: pd.DataFrame, meta: FunderMeta) -> pd.DataFrame:
    """In each paper, a funder written in the text and not linked (funder_id "" or "L...") takes the id of a linked
    funder of the same paper when the names agree (token-set >= 92 on 6+ characters, or an acronym in common):
    "National Institute for Allergy and Infectious Disease" = NIAID of the OpenAlex row."""
    from rapidfuzz import fuzz
    t = t.copy()
    linked = t[t.funder_id.str.startswith("F")]
    names = {}
    for f in linked.funder_id.unique():
        m = meta.data.get(f, {})
        names[f] = ({_norm_name(x) for x in [m.get("name", "")] + list(m.get("alt") or []) if x},
                    {x for x in m.get("alt") or [] if re.fullmatch(_ACR_RX, x)})
    by_paper = linked.groupby("oa_id").funder_id.agg(lambda s: sorted(set(s))).to_dict()
    todo = ~t.funder_id.str.startswith("F") & t.funder_name.ne("")
    for i in t.index[todo]:
        w, n = t.at[i, "oa_id"], t.at[i, "funder_name"]
        nn = _norm_name(n)
        acr = set(re.findall(r"\((" + _ACR_RX + r")\)", n)) | ({n.strip()} if re.fullmatch(_ACR_RX, n.strip()) else set())
        for f in by_paper.get(w, []):
            full, acrs = names.get(f, (set(), set()))
            if (len(nn) >= 6 and any(fuzz.token_set_ratio(nn, x) >= 92 for x in full if len(x) >= 6)) or acr & acrs:
                t.at[i, "funder_id"] = f
                break
    return t


def per_paper(rows: pd.DataFrame, stat: dict | None = None, papers=None) -> pd.DataFrame:
    """One row per paper: funded (any funder found), n_funders, n_awards, funder names / countries, sources,
    statement status (funded / declared_unfunded / not_stated / no_text)."""
    stat = stat or {}
    g = rows.groupby("oa_id")
    pp = pd.DataFrame({
        "n_funders": g.funder_id.apply(lambda s: s.where(s.ne(""), None).nunique()).astype(int),
        "n_awards": g.award.apply(lambda s: s.ne("").sum()).astype(int),
        "funders": g.funder_name.apply(lambda s: "; ".join(dict.fromkeys(s))),
        "funder_countries": g.funder_country.apply(lambda s: "; ".join(sorted(set(s) - {""}))),
        "sources": g.sources.apply(lambda s: "; ".join(sorted({x for v in s for x in v.split("; ")}))),
    }) if len(rows) else pd.DataFrame(columns=["n_funders", "n_awards", "funders", "funder_countries", "sources"])
    ids = pd.Index(sorted(set(papers) if papers is not None else set(pp.index) | set(stat)), name="oa_id")
    pp = pp.reindex(ids)
    pp["n_funders"] = pp.n_funders.fillna(0).astype(int)
    pp["n_awards"] = pp.n_awards.fillna(0).astype(int)
    pp = pp.fillna("")
    pp["statement"] = [stat.get(w, "no_text") for w in pp.index]
    pp["funded"] = pp.n_funders.gt(0) | pp.statement.eq("funded")
    return pp.reset_index()


def coverage(rows: pd.DataFrame, pp: pd.DataFrame) -> pd.DataFrame:
    """Papers with at least one funder, by source, and what each source adds alone."""
    src = rows.assign(s=rows.sources.str.split("; ")).explode("s").groupby("s").oa_id.agg(set)
    allp = set(rows.oa_id)
    out = []
    for s, ids in src.items():
        other = set().union(*[v for k, v in src.items() if k != s]) if len(src) > 1 else set()
        out.append({"source": s, "papers": len(ids), "only_this_source": len(ids - other)})
    out.append({"source": "any", "papers": len(allp), "only_this_source": None})
    c = pd.DataFrame(out)
    c["share_of_papers"] = (c.papers / max(len(pp), 1)).round(3)
    return c


def check_openalex(rows: pd.DataFrame, texts: dict, stat: dict, meta: FunderMeta) -> pd.DataFrame:
    """For every funder row that comes ONLY from OpenAlex, what the paper's own funding text says:
      confirmed      the funder (name, alternate name or acronym) is in a funding sentence of the paper
      thanked_only   it is named in the acknowledgements, but not as a funder (facilities, samples, people)
      not_in_text    the paper has a funding statement and the funder is not in it
      contradicted   the paper says it received no funding at all
      no_text        no funding / acknowledgement text for this paper (nothing to check against)
    Rows found by the text or the structured funding are 'text'. OpenAlex adds the institutions of people thanked,
    funders of other papers, and reads GenBank accessions as grants ("MH121148" -> NIMH): the column lets every
    analysis keep or drop them."""
    t = rows.copy()
    only_oa = t.sources.fillna("").eq("openalex")
    sents_of: dict = {}
    cache: dict = {}
    out = []
    for i, w, f, n in zip(t.index, t.oa_id, t.funder_id, t.funder_name):
        if not only_oa[i]:
            out.append("text")
            continue
        if stat.get(w) == "declared_unfunded":
            out.append("contradicted")
            continue
        txt = G.S(texts.get(w))
        if not txt:
            out.append("no_text")
            continue
        key = (w, f or n)
        if key not in cache:
            m = meta.data.get(f, {}) if isinstance(f, str) else {}
            cand = [x for x in {n, m.get("name", ""), *(m.get("alt") or [])} if x and len(x) >= 3]
            if w not in sents_of:
                sents_of[w] = sentences(txt)
            fund = thanks = False
            ss = sents_of[w]
            for k, z in enumerate(ss):
                pos = [m.end() for c in cand for m in ([re.search(r"(?<![\w-])" + re.escape(c) + r"(?![\w-])", z)]
                       if re.fullmatch(_ACR_RX, c) else [re.search(re.escape(c), z, re.I)]) if m]
                hit = bool(pos)
                if hit and all(_thanked_not_paid(z, e) for e in pos):
                    thanks = True
                    continue
                if hit:
                    # a numbered list ("This work was supported by: 1. ... 2. ...") keeps the cue of the line before
                    ctx = z if FUNDED.search(z) else " ".join(ss[max(0, k - 2): k + 1])
                    if FUNDED.search(ctx) and not (FACILITY.search(z) and not MONEY.search(z)):
                        fund = True
                        break
                    thanks = True
            cache[key] = "confirmed" if fund else "thanked_only" if thanks else "not_in_text"
        out.append(cache[key])
    t["oa_check"] = out
    return t
