"""
Patents on ticks and tick-borne diseases, from Lens.org (API token) and / or Google Patents on BigQuery (a Google Cloud
project). Either source alone works; with both, the records are merged by publication number and patent family. No LLM.

    TICK_RX / relevance(text)       which tick evidence a title + abstract carries: core (tick genera, ixodid, tick-borne,
                                    tick bite...), pathogen (Lyme, Borrelia burgdorferi, Babesia, Theileria, Anaplasma,
                                    Ehrlichia, CCHF...), ticks_context (the word tick near flea / parasite / cattle / dog /
                                    repellent...), acaricide_only (acaricide with no tick word: often crop mites, kept apart),
                                    none (dropped: clock ticks, check boxes, tick data)
    lens_query() / LensClient       POST https://api.lens.org/patent/search with scroll; rows via from_lens()
    bigquery_sql() / from_bigquery  one SQL on patents-public-data.patents.publications (dry run first: the cost is shown
                                    and the query refuses to run above max_gb)
    pub_key()                       "US-2005123456-A1" (Google) and US / 20050123456 / A1 (Lens) -> the same key
    families(rows)                  union of Lens and Google family ids through shared publication keys -> one row per
                                    family: earliest priority year, applicants, applicant type and country, jurisdictions,
                                    granted, topics, relevance
    topics(cpc, text)               vaccine, diagnostic, ectoparasiticide, repellent, biocontrol, device, therapeutic,
                                    molecular (several allowed; first = main)
    applicant_type(name, inventors) university / public_research / company / individual / other
    npl_links(rows, doi_to_oa, pmid_to_oa)
                                    patents citing corpus papers (DOIs / PMIDs in the non-patent literature cited)
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd

from . import screen_llm as G

# --- what counts as a tick patent -------------------------------------------------------------------------------------
_CORE = (r"ixodes|ixodid|argasid|rhipicephal|boophilus|amblyomma|dermacentor|haemaphysalis|hyalomma|ornithodoros|"
         r"\bargas\b|tick[- ]?borne|tick[- ]bites?\b|tick paralysis|\bticks? (?:control|infestation|repellen\w*|vaccine)|"
         r"anti[- ]?ticks?\b|ticks? (?:and|or|&) fleas?|fleas? (?:and|or|&) ticks?|acaricid\w* .{0,40}\bticks?\b")
_PATHOGEN = (r"lyme (?:disease|borreliosis|arthritis)|borrelia (?:burgdorferi|afzelii|garinii|miyamotoi|mayonii)|borreliella|"
             r"babesi\w*|theileri\w*|anaplasm\w*|ehrlichi\w*|crimean[- ]congo|cchf|severe fever with thrombocytopenia|"
             r"\bsfts\b|kyasanur|powassan|heartwater|cowdria|east coast fever|alpha[- ]gal (?:syndrome|allergy)|"
             r"spotted fever")
_CONTEXT = (r"\bticks?\b.{0,80}(?:flea|parasit|cattle|livestock|bovine|sheep|goat|\bdogs?\b|\bcats?\b|\bpets?\b|"
            r"companion animal|repell|acari|\bmites?\b|\blice\b|louse|mosquito|insect|arthropod|ectoparasit)|"
            r"(?:flea|parasit|cattle|livestock|\bdogs?\b|\bcats?\b|\bpets?\b|repell|acari|\bmites?\b|\blice\b|mosquito|"
            r"insect|arthropod|ectoparasit).{0,80}\bticks?\b")
_ACARICIDE = r"acaricid\w*"
TICK_RX = {k: re.compile(v, re.I | re.S) for k, v in
           (("core", _CORE), ("pathogen", _PATHOGEN), ("ticks_context", _CONTEXT), ("acaricide_only", _ACARICIDE))}
RELEVANCE_ORDER = ["core", "pathogen", "ticks_context", "acaricide_only", "none"]
KEEP = {"core", "pathogen", "ticks_context"}          # acaricide_only is reported apart (mostly crop mites)


def relevance(text: str) -> str:
    t = G.S(text)
    for k, rx in TICK_RX.items():
        if rx.search(t):
            return k
    return "none"


# words searched in the sources (wide); relevance() then sorts the hits
SEARCH_TERMS = ["ixodes", "ixodid*", "argasid*", "rhipicephal*", "boophilus", "amblyomma", "dermacentor", "haemaphysalis",
                "hyalomma", "ornithodoros", "tick-borne", "tickborne", "tick bite", "ticks", "acaricid*",
                "lyme disease", "lyme borreliosis", "borrelia burgdorferi", "borreliella", "babesia", "babesiosis",
                "theileria", "anaplasma", "ehrlichia", "crimean-congo", "severe fever with thrombocytopenia",
                "kyasanur", "powassan", "heartwater", "alpha-gal syndrome"]


# --- Lens.org -------------------------------------------------------------------------------------------------------
LENS_URL = "https://api.lens.org/patent/search"
LENS_INCLUDE = ["lens_id", "jurisdiction", "doc_number", "kind", "date_published", "families.simple_family.family_id",
                "biblio.invention_title", "biblio.parties.applicants", "biblio.parties.inventors",
                "biblio.classifications_cpc", "biblio.priority_claims.earliest_claim", "biblio.references_cited",
                "abstract", "legal_status"]


def lens_query(fields=("title", "abstract"), terms=SEARCH_TERMS) -> dict:
    q = " OR ".join(f'"{t}"' if (" " in t or "-" in t) else t for t in terms)
    return {"query_string": {"query": q, "fields": list(fields), "default_operator": "or"}}


class LensClient:
    """post(url, json, headers) -> (status, dict, headers). Scrolls through all hits; pages are written to a JSONL file
    so a stopped run is not lost (a scroll cannot be resumed: rerun starts again but skips nothing it already has)."""

    def __init__(self, token: str, post, cache, size: int = 100, pause: float = 0.6):
        self.token, self.post, self.cache, self.size, self.pause = token, post, Path(cache), size, pause

    def records(self) -> list[dict]:
        if not self.cache.exists():
            return []
        return [json.loads(l) for l in self.cache.read_text().splitlines() if l.strip()]

    def search(self, query: dict, max_records: int | None = None) -> int:
        head = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}
        seen = {r.get("lens_id") for r in self.records()}
        body = {"query": query, "size": self.size, "scroll": "1m", "include": LENS_INCLUDE}
        n_new, total = 0, 0
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        with self.cache.open("a") as fh:
            while True:
                for k in range(6):
                    status, js, hd = self.post(LENS_URL, body, head)
                    if status == 429:
                        time.sleep(float((hd or {}).get("x-rate-limit-retry-after-seconds", 2 ** k)) + 0.5)
                        continue
                    break
                if status == 204 or not js:
                    break
                if status != 200:
                    raise RuntimeError(f"Lens {status}: {str(js)[:300]}")
                data = js.get("data") or []
                for r in data:
                    if r.get("lens_id") not in seen:
                        fh.write(json.dumps(r) + "\n")
                        seen.add(r.get("lens_id"))
                        n_new += 1
                total += len(data)
                if not data or not js.get("scroll_id") or (max_records and total >= max_records):
                    break
                body = {"scroll_id": js["scroll_id"], "scroll": "1m"}
                time.sleep(self.pause)
        return n_new


def _first_text(items, prefer="en") -> str:
    items = items or []
    for it in items:
        if G.S(it.get("lang")).lower() == prefer and it.get("text"):
            return G.S(it["text"])
    return G.S(items[0].get("text")) if items else ""


def from_lens(rec: dict) -> dict:
    b = rec.get("biblio") or {}
    parties = b.get("parties") or {}
    app = parties.get("applicants") or []
    inv = parties.get("inventors") or []
    cites = (b.get("references_cited") or {}).get("citations") or []
    npl = [c.get("nplcit") for c in cites if c.get("nplcit")]
    ext = [x for n in npl for x in (n.get("external_ids") or [])]
    ls = rec.get("legal_status") or {}
    return {"source": "lens", "pub_key": pub_key(rec.get("jurisdiction"), rec.get("doc_number"), rec.get("kind")),
            "lens_id": G.S(rec.get("lens_id")),
            "family_src": "L" + G.S(((rec.get("families") or {}).get("simple_family") or {}).get("family_id")),
            "jurisdiction": G.S(rec.get("jurisdiction")), "pub_year": _yr(rec.get("date_published")),
            "priority_year": _yr(((b.get("priority_claims") or {}).get("earliest_claim") or {}).get("date")) or _yr(rec.get("date_published")),
            "title": _first_text(b.get("invention_title")), "abstract": _first_text(rec.get("abstract")),
            "applicants": "; ".join(G.S((a.get("extracted_name") or {}).get("value")) for a in app),
            "applicant_countries": "|".join(G.S(a.get("residence")) for a in app),
            "inventors": "; ".join(G.S((a.get("extracted_name") or {}).get("value")) for a in inv),
            "inventor_countries": "|".join(G.S(a.get("residence")) for a in inv),
            "cpc": " ".join(G.S(c.get("symbol")) for c in (b.get("classifications_cpc") or {}).get("classifications") or []),
            "granted": bool(ls.get("granted")), "status": G.S(ls.get("patent_status")).lower(),
            "npl_text": " || ".join(G.S(n.get("text")) for n in npl), "npl_ids": " ".join(G.S(x) for x in ext)}


# --- Google Patents on BigQuery ----------------------------------------------------------------------------------------
BQ_TABLE = "patents-public-data.patents.publications"


def _re2() -> str:
    """One RE2 pattern for BigQuery (same words as SEARCH_TERMS, on lower-cased text)."""
    parts = []
    for t in SEARCH_TERMS:
        t = re.escape(t.lower()).replace(r"\*", r"\w*").replace(r"\-", "[- ]?").replace(r"\ ", " ")
        parts.append(t)
    return r"\b(?:" + "|".join(parts) + r")"


def bigquery_sql(with_npl: bool = True, since_year: int = 1900) -> str:
    npl = (",\n  ARRAY(SELECT c.npl_text FROM UNNEST(citation) c WHERE c.npl_text != '') AS npl" if with_npl else "")
    return f"""
SELECT publication_number, family_id, country_code, publication_date, priority_date,
  (SELECT t.text FROM UNNEST(title_localized) t ORDER BY t.language = 'en' DESC LIMIT 1) AS title,
  (SELECT a.text FROM UNNEST(abstract_localized) a ORDER BY a.language = 'en' DESC LIMIT 1) AS abstract,
  ARRAY(SELECT AS STRUCT x.name, x.country_code FROM UNNEST(assignee_harmonized) x) AS assignees,
  ARRAY(SELECT AS STRUCT x.name, x.country_code FROM UNNEST(inventor_harmonized) x) AS inventors,
  ARRAY(SELECT c.code FROM UNNEST(cpc) c) AS cpc,
  grant_date{npl}
FROM `{BQ_TABLE}`
WHERE publication_date >= {since_year * 10000}
  AND (EXISTS(SELECT 1 FROM UNNEST(title_localized) t WHERE REGEXP_CONTAINS(LOWER(t.text), r'{_re2()}'))
    OR EXISTS(SELECT 1 FROM UNNEST(abstract_localized) a WHERE REGEXP_CONTAINS(LOWER(a.text), r'{_re2()}')))
"""


def run_bigquery(client, sql: str, max_gb: float = 900.0):
    """Dry run first; refuses above max_gb (the free tier is 1 TB of queries per month). Returns (DataFrame, gb)."""
    from google.cloud import bigquery
    dry = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
    gb = dry.total_bytes_processed / 1e9
    if gb > max_gb:
        raise RuntimeError(f"this query would read {gb:,.0f} GB (> max_gb = {max_gb}); raise max_gb or set with_npl=False")
    return client.query(sql).to_dataframe(), gb


def from_bigquery(r) -> dict:
    g = r if isinstance(r, dict) else r._asdict() if hasattr(r, "_asdict") else dict(r)
    pn = G.S(g.get("publication_number"))
    cc, num, kind = (pn.split("-") + ["", "", ""])[:3]
    def lst(x):
        return list(x) if x is not None and not isinstance(x, str) else []
    ass, inv = lst(g.get("assignees")), lst(g.get("inventors"))
    npl = [G.S(x) for x in lst(g.get("npl"))]
    gd = g.get("grant_date")
    return {"source": "google", "pub_key": pub_key(cc, num, kind), "lens_id": "",
            "family_src": "G" + G.S(g.get("family_id")), "jurisdiction": G.S(g.get("country_code")),
            "pub_year": _yr(g.get("publication_date")), "priority_year": _yr(g.get("priority_date")) or _yr(g.get("publication_date")),
            "title": G.S(g.get("title")), "abstract": G.S(g.get("abstract")),
            "applicants": "; ".join(G.S(a.get("name")) for a in ass),
            "applicant_countries": "|".join(G.S(a.get("country_code")) for a in ass),
            "inventors": "; ".join(G.S(a.get("name")) for a in inv),
            "inventor_countries": "|".join(G.S(a.get("country_code")) for a in inv),
            "cpc": " ".join(G.S(c) for c in lst(g.get("cpc"))),
            "granted": bool(gd) and str(gd) not in ("0", "nan", "None", "<NA>"),
            "status": "", "npl_text": " || ".join(npl), "npl_ids": ""}


# --- shared helpers --------------------------------------------------------------------------------------------------
def _yr(x) -> int | None:
    m = re.match(r"(\d{4})", G.S(x))
    y = int(m.group(1)) if m else None
    return y if y and 1800 < y < 2100 else None


def pub_key(cc, num, kind) -> str:
    """Same key for Google 'US-2005123456-A1' and Lens US / 20050123456 / A1."""
    cc, num, kind = G.S(cc).upper().strip(), re.sub(r"\D", "", G.S(num)), G.S(kind).upper().strip()
    if cc == "US" and len(num) == 11 and num.startswith(("19", "20")) and num[4] == "0":
        num = num[:4] + num[5:]                       # 2005 0123456 -> 2005 123456
    num = num.lstrip("0")
    return f"{cc}-{num}-{kind}" if cc and num else ""


CPC_TOPICS = [("vaccine", r"^A61K39"), ("diagnostic", r"^(G01N33/(569|68)|C12Q1/(68|689|70))"),
              ("ectoparasiticide", r"^(A61P33/14|A01P7|A01N(4[3-7]|5[0-9]))"), ("repellent", r"^A01P17"),
              ("biocontrol", r"^A01N63"), ("device", r"^(A01M|A01K13|A01K27|A61B17/50)"),
              ("therapeutic", r"^(A61P31|A61P33|A61P37)"), ("molecular", r"^(C12N15|C07K14|C07K16)")]
WORD_TOPICS = [("vaccine", r"vaccin|immunogenic"), ("diagnostic", r"diagnos|detect|assay|test kit|biomarker|serolog"),
               ("ectoparasiticide", r"acaricid|ectoparasit|isoxazoline|fluralaner|afoxolaner|sarolaner|lotilaner|"
                                    r"fipronil|permethrin|amitraz|ivermectin|spot-on|pour-on|flea and tick"),
               ("repellent", r"repell"), ("biocontrol", r"entomopathogen|metarhizium|beauveria|biological control"),
               ("device", r"tick remov|\btrap|tweezer|\bcomb\b|collar|device|apparatus"),
               ("therapeutic", r"\btreat|therap|antibiotic|antiviral|antibod"), ("molecular", r"polypeptide|nucleic acid|recombinant|sequence id")]
TOPIC_ORDER = [k for k, _ in CPC_TOPICS]


def topics(cpc: str, text: str) -> list[str]:
    found = set()
    for code in G.S(cpc).split():
        for k, rx in CPC_TOPICS:
            if re.match(rx, code):
                found.add(k)
    t = G.S(text).lower()
    for k, rx in WORD_TOPICS:
        if re.search(rx, t):
            found.add(k)
    return [k for k in TOPIC_ORDER if k in found] or ["other"]


_UNIV = re.compile(r"univ|universit|college|hochschule|polytechn|\becole\b|school of|faculty|daxue|\bfac\b", re.I)
_PUBLIC = re.compile(r"ministry|government|secretary|department of|national institute|institut|agency|council|"
                     r"\bcnrs\b|\binra|csiro|embrapa|\bicar\b|academy of|research cent|\bcent(?:re|er) for|commission|"
                     r"army|navy|\bstate of\b|united states of america|\bus (?:army|navy|gov)|hospital|foundation|"
                     r"kexueyuan|yanjiusuo", re.I)
_COMPANY = re.compile(r"\b(inc|corp|corporation|co|company|ltd|limited|llc|gmbh|ag|sa|sas|srl|bv|nv|kk|plc|pty|oy|ab|"
                      r"spa|kg|lp)\b\.?|pharma|animal health|biotech|laborator|chemical|industr|merial|zoetis|elanco|bayer|"
                      r"boehringer|intervet|novartis|virbac|ceva|\bmsd\b|merck|syngenta|basf|sumitomo|kabushiki|kaisha|"
                      r"gongsi|youxian|\bltda\b|s\.a\.|enterprises", re.I)


def applicant_type(name: str, inventors: str = "") -> str:
    n = G.S(name).strip()
    if not n:
        return "unknown"
    if _UNIV.search(n):
        return "university"
    if _COMPANY.search(n):
        return "company"
    if _PUBLIC.search(n):
        return "public_research"
    inv = {re.sub(r"\W", "", x).lower() for x in G.S(inventors).split(";")}
    key = re.sub(r"\W", "", n).lower()
    if key in inv or (len(n.split()) in (2, 3) and n.replace(",", "").replace(" ", "").isalpha()):
        return "individual"
    return "other"


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def families(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """rows: from_lens / from_bigquery dicts. Returns (rows with family, one row per family)."""
    from . import equity as Q
    r = rows.copy()
    uf = _UF()
    for f, k in zip(r.family_src, r.pub_key):
        fam = f if len(f) > 1 else "K" + k
        uf.union("P" + k, fam) if k else uf.find(fam)
    r["family"] = [uf.find("P" + k) if k else uf.find(f) for f, k in zip(r.family_src, r.pub_key)]
    r["text"] = r.title.fillna("") + "\n" + r.abstract.fillna("")
    r["relevance"] = r.text.map(relevance)
    out = []
    for fam, g in r.groupby("family", sort=False):
        en = g[g.abstract.str.len() > 0]
        best = (en if len(en) else g).iloc[0]
        rel = min(g.relevance, key=RELEVANCE_ORDER.index)
        app = next((a for a in g.applicants if G.S(a)), "")
        first_app = app.split("; ")[0] if app else ""
        app_cc = next((c for c in g.applicant_countries if G.S(c).strip("|")), "")
        cc1 = next((c for c in G.S(app_cc).split("|") if c), "")
        inv_cc = sorted({c for s in g.inventor_countries for c in G.S(s).split("|") if c})
        cpc = " ".join(sorted({c for s in g.cpc for c in G.S(s).split()}))
        tp = topics(cpc, best.text)
        out.append({"family": fam, "n_publications": len(g), "sources": "+".join(sorted(set(g.source))),
                    "priority_year": int(g.priority_year.dropna().min()) if g.priority_year.notna().any() else None,
                    "title": best.title, "relevance": rel, "kept": rel in KEEP,
                    "first_applicant": first_app, "applicants": app,
                    "applicant_type": applicant_type(first_app, best.inventors),
                    "applicant_country": Q.to_iso3(cc1) if cc1 else "",
                    "inventor_countries": "|".join(Q.to_iso3(c) or c for c in inv_cc),
                    "jurisdictions": "|".join(sorted(set(g.jurisdiction))), "n_jurisdictions": g.jurisdiction.nunique(),
                    "granted": bool(g.granted.any()), "topics": "|".join(tp), "main_topic": tp[0],
                    "cpc": cpc, "pub_keys": " ".join(sorted(set(g.pub_key) - {""}))})
    return r, pd.DataFrame(out)


_DOI = re.compile(r"10\.\d{4,9}/[^\s\"<>|,;]+", re.I)
_PMID = re.compile(r"\bpmid[:\s]*(\d{5,9})\b", re.I)


def npl_links(rows: pd.DataFrame, doi_to_oa: dict, pmid_to_oa: dict) -> pd.DataFrame:
    """Patents citing corpus papers: DOIs and PMIDs in the cited non-patent literature (text and Lens external ids)."""
    out = []
    for r in rows.itertuples(index=False):
        s = G.S(r.npl_text) + " " + G.S(r.npl_ids)
        for d in {m.group(0).rstrip(".)]").lower() for m in _DOI.finditer(s)}:
            if d in doi_to_oa:
                out.append({"family": r.family, "pub_key": r.pub_key, "oa_id": doi_to_oa[d], "how": "doi"})
        pm = {m.group(1) for m in _PMID.finditer(s)} | {x for x in G.S(r.npl_ids).split() if x.isdigit() and 5 <= len(x) <= 9}
        for p in pm:
            if p in pmid_to_oa:
                out.append({"family": r.family, "pub_key": r.pub_key, "oa_id": pmid_to_oa[p], "how": "pmid"})
    return pd.DataFrame(out, columns=["family", "pub_key", "oa_id", "how"]).drop_duplicates(["family", "oa_id"])


FAMILY_DETAIL_COLS = ["family", "title", "priority_year", "first_applicant", "applicants", "applicant_type",
                      "applicant_country", "inventor_countries", "jurisdictions", "n_jurisdictions", "granted",
                      "main_topic", "topics", "relevance", "kept", "sources", "pub_keys", "cpc"]


def paper_details(links: pd.DataFrame, fam: pd.DataFrame, papers: pd.DataFrame, rows: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per paper x citing patent family: the family's details, the citing publication, the Lens id (for a
    link https://www.lens.org/lens/patent/<lens_id>) and the paper's title / year / DOI."""
    f = fam[[c for c in FAMILY_DETAIL_COLS if c in fam]].rename(columns={"title": "patent_title"})
    d = links[["family", "pub_key", "oa_id", "how"]].merge(f, on="family", how="left").merge(papers, on="oa_id", how="left")
    if rows is not None and "lens_id" in rows:
        d = d.merge(rows[["pub_key", "lens_id"]].drop_duplicates("pub_key"), on="pub_key", how="left")
    if "oa_year" in d:
        d["patent_minus_paper_years"] = d.priority_year - d.oa_year
    return d


def per_paper_summary(details: pd.DataFrame) -> pd.DataFrame:
    """One row per paper: number of citing families (all / tick ones), their applicants and topics."""
    g = details.groupby("oa_id")
    return pd.DataFrame({"n_patent_families": g.family.nunique(),
                         "n_tick_patent_families": g.apply(lambda x: x[x.kept.fillna(False).astype(bool)].family.nunique()),
                         "first_citing_year": g.priority_year.min(),
                         "applicants": g.first_applicant.agg(lambda s: "; ".join(sorted(set(s.dropna()) - {""}))[:500]),
                         "topics": g.main_topic.agg(lambda s: "; ".join(sorted(set(s.dropna()))))}).reset_index()
