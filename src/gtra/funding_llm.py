"""
LLM help for funding, on short inputs only (names and funding sentences, never whole papers), and the funder
registry: one row per funder with its characteristics, kept from run to run with your corrections.

Three passes, each with its own prompt version, regression cases and cache:
    1 type       one call per 25 funders: type, public / private, sector       (TYPE_PROMPT, gtra-funder-type-v1)
    2 pick       names written in the text and not matched to OpenAlex: the LLM picks one of the OpenAlex candidates
                 or "none" (then gives a normalised name, country, type)     (PICK_PROMPT, gtra-funder-pick-v1)
    3 sentences  papers whose funding text says "funded" but where no funder was identified: funders and grant
                 numbers from the funding sentences, 10 papers per call     (SENT_PROMPT, gtra-funding-sentences-v1)

Code checks around the LLM (no silent override): rule_type() for names that settle the type ("University",
"Ministry", "Ltd", "European Commission" ...); a pick must be one of the candidates; a pick based outside the
authors' countries, when the written name gives no country, is kept as a suggestion; quoted sentences and grant
numbers must be in the text.

Registry (funder_registry.parquet / .xlsx): funder_key, openalex_id, name, acronyms, alternate_names, country,
type, public_private, sector, type_basis (rule / llm / rule+llm / llm_vs_rule / reviewed), confidence, reason,
crossref_id, ror, homepage, description, names_as_written, n_papers, n_awards, first_year, last_year, sources,
and your columns review_type / review_country / review_name / review_note (kept when the registry is rebuilt;
a filled review_* value wins).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

from . import screen_llm as G
from . import fulltext_facts as X

TYPE_VERSION = "gtra-funder-type-v1"
PICK_VERSION = "gtra-funder-pick-v1"
SENT_VERSION = "gtra-funding-sentences-v1"

TYPES = ["research_council", "ministry_government", "university_institute", "foundation_charity", "industry",
         "international_multilateral", "military_defence", "ngo_other"]
SECTORS = ["health", "agriculture_veterinary", "environment_wildlife", "science_general", "education", "defence",
           "development", "other"]
OWNERSHIP = ["public", "private", "mixed", "unknown"]
CONF = ["high", "medium", "low"]


def key(name: str, prefix: str = "N") -> str:
    return prefix + hashlib.sha1(G.S(name).strip().lower().encode()).hexdigest()[:12]


# ---------------------------------------------------------------- rules that settle the type
_RULES = [
    ("military_defence", r"\b(?:army|navy|naval|air force|military|(?<!agricultural )(?<!sanitary )(?<!plant )defen[cs]e|armed forces|walter reed|"
                         r"\bdtra\b|\bdarpa\b|\bafhsd\b|\busamrdc\b|\bnmrc\b)\b"),
    ("international_multilateral", r"\b(?:european (?:commission|union|research council|regional development fund)|"
                                   r"horizon 2020|\bfp7\b|world bank|world health organi[sz]ation|\bwho\b|\bfao\b|"
                                   r"cgiar|\bilri\b|\biaea\b|united nations|\bunicef\b|\bundp\b|african union|"
                                   r"\bcost action\b|\bcost\b|\boie\b|\bwoah\b|global fund|european cooperation)"),
    ("industry", r"(?:\b(?:ltd|limited|inc|corp|corporation|gmbh|s\.?a\.?s?|s\.?p\.?a\.?|plc|llc|b\.?v\.?|ag|"
                 r"co\.)\.?$|\b(?:zoetis|elanco|merck|msd|boehringer|bayer|novartis|sanofi|merial|virbac|ceva|"
                 r"pfizer|ceva|intervet|hipra|biogenesis|ouro fino|vetoquinol|norbrook|syngenta|basf|dupont|"
                 r"pharmaceuticals?|animal health|laborat[oó]rios?\s+\w+\s+(?:s\.?a\.?|ltda))\b)"),
    ("university_institute", r"\b(?:universit\w*|universidad\w*|universidade\w*|université|college|polytechnic|"
                             r"hochschule|école|escola|faculdade|facultad)\b"),
    ("ministry_government", r"\b(?:ministry|ministerio|ministério|ministère|ministero|bundesministerium|"
                            r"department of (?:agriculture|health|defen[cs]e|science|the environment)|"
                            r"secretar[ií]a|government of|state government|provincial government|"
                            r"public health service|centers? for disease control|\bcdc\b)\b"),
]
_RULES = [(t, re.compile(rx, re.I)) for t, rx in _RULES]
_RULES = [r for r in _RULES if r[0] != "university_institute"] + [r for r in _RULES if r[0] == "university_institute"]
# a programme or a public body named after universities is not a university ("University Grants Commission",
# "Fundamental Research Funds for the Central Universities", "Multidisciplinary University Research Initiative")
_NOT_UNIV = re.compile(r"(?i)\b(?:grants? commission|research funds?|funds? for|initiative|program(?:me)?|scholars?|"
                       r"council|commission|agency|foundation|fondation|fundaç|fundación|stiftung|trust|society)\b")
# a public or non-profit body whose name ends like a company ("Nature Foundation SA", "Animal Health Commission")
_NOT_INDUSTRY = re.compile(r"(?i)\b(?:fund|commission|institute|instituto|institut|foundation|fondation|fundaç\w*|"
                           r"fundación|agency|council|ministry|department|society|association|university|"
                           r"science and technology|corporation for public)\b")


def rule_type(name: str, alt=()) -> str:
    """Type settled by the official name alone, else "" (a research council or a foundation needs the LLM).
    Alternate names are not used: OpenAlex lists routes as alternate names ("NIHR (via University of Oxford)")."""
    n = G.S(name)
    for t, rx in _RULES:
        if not rx.search(n):
            continue
        if t == "university_institute" and _NOT_UNIV.search(n):
            continue
        if t == "industry" and _NOT_INDUSTRY.search(n):
            continue
        return t
    return ""


# ---------------------------------------------------------------- pass 1: type
TYPE_PROMPT = f"""You classify research funders of tick and tick-borne disease studies, for a science-of-science
atlas that compares who pays for research where. Each record gives a funder: NAME, ALTERNATE NAMES, COUNTRY (ISO2,
may be empty), DESCRIPTION (may be empty) and up to 3 SENTENCES from papers that thank it.
Return ONLY a JSON array, one object per record, same order: {{"i": record number, "type": one of {TYPES},
"public_private": one of {OWNERSHIP}, "sector": one of {SECTORS}, "country": ISO2 of where the funder is based (keep
the given one unless it is clearly wrong; "" when unknown), "confidence": one of {CONF}, "reason": <= 15 words}}.
Types:
  research_council            national / regional research funding agency or council (NIH, NSF, CNPq, NSFC, NRF,
                              DFG, ANR, JSPS, Wellcome is NOT one: it is a charity)
  ministry_government         ministry, government department, public health or veterinary authority (CDC, USDA,
                              state veterinary services), government programme without its own agency
  university_institute        university, research institute, hospital, museum or laboratory funding its own staff
  foundation_charity          private foundation, charity, trust, learned society, patient association
  industry                    company (pharmaceutical, animal health, agrochemical, biotech, food)
  international_multilateral  European Union / Commission programmes, WHO, FAO, World Bank, CGIAR centres, AU,
                              UN agencies, international networks and consortia funded by several countries
  military_defence            armed forces, defence ministries, military research commands and their programmes
  ngo_other                   non-governmental organisation, other, unknown
Use the description and the sentences when the name is not enough. Keep the country of the funder itself (the US
Naval Medical Research Unit in Egypt is US, military_defence)."""


def type_records(rows: pd.DataFrame, meta: dict, sentences: dict | None = None) -> pd.DataFrame:
    """One record per funder found in funding_rows (OpenAlex id, or 'N...' key for an unlinked name)."""
    sentences = sentences or {}
    out = []
    for f, g in rows[rows.funder_id.ne("") | rows.funder_name.ne("")].groupby(
            rows.funder_id.where(rows.funder_id.ne(""), rows.funder_name.map(key))):
        if not f or f == key(""):
            continue
        m = meta.get(f, {}) if f.startswith("F") else {}
        out.append({"oa_id": f, "name": m.get("name") or g.funder_name.iloc[0], "alt": list(m.get("alt") or []),
                    "country": m.get("country") or "", "description": m.get("description", ""),
                    "sentences": sentences.get(f, [])[:3], "n_papers": g.oa_id.nunique()})
    return pd.DataFrame(out)


def message_type(batch: list[dict]) -> str:
    parts = []
    for i, r in enumerate(batch, 1):
        s = "\n".join(f"  - {x[:300]}" for x in r.get("sentences") or [])
        parts.append(f"{i}. NAME: {r['name']}\nALTERNATE NAMES: {'; '.join(r.get('alt') or [])}\n"
                     f"COUNTRY: {r.get('country', '')}\nDESCRIPTION: {r.get('description', '')}\nSENTENCES:\n{s or '  -'}")
    return "Classify each funder:\n\n" + "\n\n".join(parts)


def validate_type(o: dict) -> dict | None:
    if not isinstance(o, dict) or not G.S(o.get("type")):
        return None
    c = G.S(o.get("country")).strip().upper()
    return {"type": X._enum(o.get("type"), TYPES, "ngo_other"),
            "public_private": X._enum(o.get("public_private"), OWNERSHIP, "unknown"),
            "sector": X._enum(o.get("sector"), SECTORS, "other"),
            "country": c if re.fullmatch(r"[A-Z]{2}", c) else "",
            "confidence": X._enum(o.get("confidence"), CONF, "low"), "reason": G.S(o.get("reason"))[:150]}


# names the rule settles whatever the LLM says: "University of ...", "Ministry of ...", "... GmbH"
_STRONG = re.compile(r"(?i)^(?:the\s+)?(?:universit(?:y|ät|à|é|e)\b|universidad|universidade|ministry\b|"
                     r"minist[eé]rio|minist[eè]re|ministero)|\b(?:ltd|limited|inc|gmbh|plc|llc)\.?$")


def settle_type(rec: dict, ans: dict | None) -> dict:
    """Rule and LLM together: basis rule (rule only), llm, rule+llm (agree), llm_vs_rule (disagree). On a
    disagreement the LLM's type is kept when it is sure (high / medium: "Secretaría de Ciencia ..." is a research
    council, "CDC Foundation" a foundation, "Sarawak Forestry Corporation" a public body), the rule's when it is not;
    both are in the review sheet."""
    r = rule_type(rec["name"], rec.get("alt") or [])
    a = ans or {}
    if r and a.get("type") and a["type"] != r:
        strong = bool(_STRONG.search(G.S(rec["name"]).strip())) and not (
            r == "ministry_government" and a["type"] == "military_defence")      # Ministère de la Défense
        keep = a["type"] if a.get("confidence") in ("high", "medium") and not strong else r
        return {**a, "type": keep, "llm_type": a["type"], "rule_type": r, "type_basis": "llm_vs_rule"}
    if r:
        return {**a, "type": r, "llm_type": a.get("type", ""), "type_basis": "rule+llm" if a else "rule"}
    if a:
        return {**a, "llm_type": a["type"], "type_basis": "llm"}
    return {"type": "", "llm_type": "", "type_basis": ""}


# ---------------------------------------------------------------- pass 2: pick among OpenAlex candidates
PICK_PROMPT = f"""You link funder names written in tick research papers to the OpenAlex funder registry. Each record
gives the NAME AS WRITTEN, the SENTENCE it comes from, the AUTHOR COUNTRIES (ISO2) and numbered CANDIDATES from an
OpenAlex search (name; country; alternate names). Generic names ("Ministry of Education", "National Research
Foundation", "Higher Education Commission") usually mean the funder of the authors' country, unless the sentence
says otherwise.
Return ONLY a JSON array, one object per record, same order: {{"i": record number, "choice": the candidate number
or 0 when none of them is this funder, "name": the funder's normalised official name in English or as used
(if choice = 0), "country": ISO2 of the funder ("" if unknown), "type": one of {TYPES}, "confidence": one of {CONF},
"reason": <= 15 words}}. Never choose a candidate only because the words are similar: country and meaning must fit.
Not funders (choice 0, type ngo_other, name ""): a programme or project name without a funder ("Basic Science
Research Program" -> the funder it belongs to if the sentence says so), "the authors", a person."""


def pick_records(rows: pd.DataFrame, cand: dict, meta: dict, countries: dict, sentences: dict) -> pd.DataFrame:
    """One record per (name as written, authors' countries) for names still without funder_id. cand: {name:
    [candidate ids]} (FunderMeta.candidates); sentences: {(oa_id, name): sentence}."""
    t = rows[rows.funder_id.eq("") & rows.funder_name.ne("")]
    out, seen = [], set()
    for w, n in zip(t.oa_id, t.funder_name):
        cs = sorted(countries.get(w, set()))
        k = key(n + "|" + ",".join(cs), "P")
        if k in seen:
            continue
        seen.add(k)
        out.append({"oa_id": k, "name": n, "countries": cs, "sentence": sentences.get((w, n), ""),
                    "candidates": [{"n": i + 1, "id": c, "name": meta.get(c, {}).get("name", ""),
                                    "country": meta.get(c, {}).get("country", ""),
                                    "alt": list(meta.get(c, {}).get("alt") or [])[:4]}
                                   for i, c in enumerate(cand.get(n, [])[:8])]})
    return pd.DataFrame(out)


def message_pick(batch: list[dict]) -> str:
    parts = []
    for i, r in enumerate(batch, 1):
        cs = "\n".join(f"  {c['n']}. {c['name']}; {c['country']}; {', '.join(c['alt'])}" for c in r["candidates"])
        parts.append(f"{i}. NAME AS WRITTEN: {r['name']}\nSENTENCE: {G.S(r.get('sentence'))[:400]}\n"
                     f"AUTHOR COUNTRIES: {', '.join(r['countries'])}\nCANDIDATES:\n{cs or '  (none)'}")
    return "Link each name:\n\n" + "\n\n".join(parts)


def validate_pick(o: dict) -> dict | None:
    if not isinstance(o, dict):
        return None
    try:
        ch = int(o.get("choice") or 0)
    except (TypeError, ValueError):
        ch = 0
    c = G.S(o.get("country")).strip().upper()
    return {"choice": max(ch, 0), "name": G.S(o.get("name")).strip(), "country": c if re.fullmatch(r"[A-Z]{2}", c) else "",
            "type": X._enum(o.get("type"), TYPES, "ngo_other"), "confidence": X._enum(o.get("confidence"), CONF, "low"),
            "reason": G.S(o.get("reason"))[:150]}


def settle_pick(rec: dict, ans: dict | None) -> dict:
    """funder_id from the pick, with the code checks: the choice must be a candidate; a candidate based outside the
    authors' countries, when the written name names no country, is only a suggestion (status 'suggested')."""
    a = ans or {}
    ch = a.get("choice", 0)
    cands = {c["n"]: c for c in rec["candidates"]}
    if ch and ch in cands:
        c = cands[ch]
        foreign = rec["countries"] and c["country"] and c["country"] not in rec["countries"]
        named = c["country"] and _country_named(rec["name"], c["country"])
        if foreign and not named:
            return {"funder_id": "", "suggested": c["id"], "status": "suggested", "llm_name": c["name"]}
        return {"funder_id": c["id"], "suggested": "", "status": "llm_pick", "llm_name": c["name"]}
    if a.get("name"):
        return {"funder_id": key(a["name"], "L"), "suggested": "", "status": "llm_unlinked", "llm_name": a["name"],
                "llm_country": a.get("country", ""), "llm_type": a.get("type", "")}
    return {"funder_id": "", "suggested": "", "status": "not_a_funder" if ans else "", "llm_name": ""}


def _country_named(text: str, iso2: str) -> bool:
    from . import funding as FU
    n = FU._country_name(iso2)
    return bool(n) and n.lower() in G.S(text).lower()


# ---------------------------------------------------------------- pass 3: funding sentences without a funder
SENT_PROMPT = f"""You read the funding and acknowledgement sentences of tick research papers and list who funded the
work. Each record gives the AUTHOR COUNTRIES (ISO2) and numbered SENTENCES.
Return ONLY a JSON array, one object per record, same order: {{"i": record number, "funders": [{{"name": as written,
"normalised": official name in English or as used, "country": ISO2 of the funder or "", "type": one of {TYPES},
"awards": [grant numbers as written], "evidence": the sentence part, <= 20 words, copied as written}}],
"unfunded": true if the text says the work received no funding}}.
Only bodies that paid for the work (grants, fellowships, contracts, scholarships, institutional funding). NOT
funders: people thanked, a university or institute thanked only for facilities, samples, equipment or hosting, a
journal, "the authors". A fellowship or scholarship counts (its funder is the funder)."""


def sentence_records(texts: dict, countries: dict, papers) -> pd.DataFrame:
    from . import funding as FU
    out = []
    for w in papers:
        sents = [s.strip() for s in re.split(r"(?<=[.;])\s+(?=[A-Z(])", G.S(texts.get(w))) if FU.FUNDED.search(s)]
        if sents:
            out.append({"oa_id": w, "countries": sorted(countries.get(w, set())), "sentences": sents[:12]})
    return pd.DataFrame(out)


def message_sent(batch: list[dict]) -> str:
    parts = []
    for i, r in enumerate(batch, 1):
        s = "\n".join(f"  {k}. {x[:500]}" for k, x in enumerate(r["sentences"], 1))
        parts.append(f"{i}. AUTHOR COUNTRIES: {', '.join(r['countries'])}\nSENTENCES:\n{s}")
    return "List the funders of each record:\n\n" + "\n\n".join(parts)


def validate_sent(o: dict) -> dict | None:
    if not isinstance(o, dict):
        return None
    fs = []
    for f in X._list(o.get("funders")):
        if not isinstance(f, dict) or not (G.S(f.get("name")) or G.S(f.get("normalised"))):
            continue
        c = G.S(f.get("country")).strip().upper()
        fs.append({"name": G.S(f.get("name")).strip(), "normalised": G.S(f.get("normalised")).strip(),
                   "country": c if re.fullmatch(r"[A-Z]{2}", c) else "", "type": X._enum(f.get("type"), TYPES, "ngo_other"),
                   "awards": [G.S(a).strip() for a in X._list(f.get("awards")) if G.S(a).strip()],
                   "evidence": G.S(f.get("evidence")).strip()})
    return {"funders": fs, "unfunded": bool(o.get("unfunded")) if isinstance(o.get("unfunded"), bool)
            else G.S(o.get("unfunded")).lower() == "true"}


def sentence_rows(answers: dict, records: pd.DataFrame) -> pd.DataFrame:
    """Funding rows from pass 3, with the checks: evidence in the sentences, each grant number in the sentences
    (others dropped). funder_id empty (resolved next by the OpenAlex search / pass 2)."""
    txt = {r.oa_id: " ".join(r.sentences) for r in records.itertuples()}
    norm = lambda x: re.sub(r"[^a-z0-9]", "", G.S(x).lower())
    rows = []
    for w, o in answers.items():
        t = norm(txt.get(w, ""))
        for f in (o or {}).get("funders") or []:
            ev_ok = norm(f["evidence"])[:60] in t if f["evidence"] else False
            awards = [a for a in f["awards"] if norm(a) and norm(a) in t] or [""]
            for a in awards:
                rows.append({"oa_id": w, "funder_id": "", "funder_name": f["normalised"] or f["name"], "award": a,
                             "source": "llm_sentence", "written": f["name"], "llm_country": f["country"],
                             "llm_type": f["type"], "evidence_ok": ev_ok})
    return pd.DataFrame(rows, columns=["oa_id", "funder_id", "funder_name", "award", "source", "written",
                                       "llm_country", "llm_type", "evidence_ok"])


def sentence_index(rows: pd.DataFrame, texts: dict) -> tuple[dict, dict]:
    """({(oa_id, name as written): sentence}, {funder_key: [up to 3 sentences]}) for the rows found in the text."""
    by_pair, by_key = {}, {}
    split = {}
    for w, n, f in zip(rows.oa_id, rows.funder_name, rows.funder_id):
        if not G.S(n) or w not in texts:
            continue
        if w not in split:
            split[w] = re.split(r"(?<=[.;])\s+(?=[A-Z(])", G.S(texts[w]))
        s = next((x for x in split[w] if G.S(n) in x), "")
        if s:
            by_pair[(w, n)] = s
            k = f or key(n)
            if len(by_key.setdefault(k, [])) < 3 and s not in by_key[k]:
                by_key[k].append(s)
    return by_pair, by_key


def apply_picks(rows: pd.DataFrame, picks: dict, records: pd.DataFrame, countries: dict) -> pd.DataFrame:
    """funder_id of the rows still without one, from the settled picks; 'basis' says how."""
    t = rows.copy()
    if "basis" not in t:
        t["basis"] = ""
    if t.empty or records.empty:
        return t
    rec = {r["oa_id"]: r for r in records.to_dict("records")}
    for i, (w, f, n) in enumerate(zip(t.oa_id, t.funder_id, t.funder_name)):
        if f or not n:
            continue
        k = key(n + "|" + ",".join(sorted(countries.get(w, set()))), "P")
        if k in rec:
            s = settle_pick(rec[k], picks.get(k))
            t.iat[i, t.columns.get_loc("funder_id")] = s["funder_id"]
            t.iat[i, t.columns.get_loc("basis")] = s["status"]
            if s["status"] == "llm_unlinked":
                t.iat[i, t.columns.get_loc("funder_name")] = s["llm_name"]
    return t


# ---------------------------------------------------------------- the registry
REVIEW = ["review_type", "review_country", "review_name", "review_note"]
REG_COLS = ["funder_key", "openalex_id", "name", "acronyms", "alternate_names", "country", "type", "public_private",
            "sector", "type_basis", "llm_type", "confidence", "reason", "crossref_id", "ror", "homepage",
            "description", "names_as_written", "n_papers", "n_awards", "first_year", "last_year", "sources"] + REVIEW


def build_registry(rows: pd.DataFrame, meta: dict, typed: dict, years: dict, old_path=None) -> pd.DataFrame:
    """One row per funder of the funding rows. typed: {funder_key: settle_type() result}. Your review_* columns of
    an earlier registry are kept, and a filled review value replaces the computed one in name / country / type."""
    r = rows.copy()
    r["funder_key"] = r.funder_id.where(r.funder_id.ne(""), r.funder_name.map(key))
    r = r[r.funder_key.ne(key(""))]
    r["year"] = r.oa_id.map(years)
    written = r.get("written", pd.Series("", index=r.index)).fillna("")
    r["as_written"] = written.where(written.ne(""), r.funder_name)
    out = []
    for f, g in r.groupby("funder_key"):
        m = meta.get(f, {}) if f.startswith("F") else {}
        alt = list(m.get("alt") or [])
        ty = typed.get(f, {})
        names = g.as_written.value_counts().head(5).index.tolist()
        out.append({
            "funder_key": f, "openalex_id": f if f.startswith("F") else "",
            "name": m.get("name") or (g.funder_name.mode().iloc[0] if len(g) else ""),
            "acronyms": "; ".join(a for a in alt if re.fullmatch(r"[A-Z][A-Za-z0-9&\-]{1,11}", a)),
            "alternate_names": "; ".join(a for a in alt if not re.fullmatch(r"[A-Z][A-Za-z0-9&\-]{1,11}", a))[:500],
            "country": m.get("country") or ty.get("country") or _mode(g.get("llm_country")),
            "type": ty.get("type", ""), "public_private": ty.get("public_private", ""), "sector": ty.get("sector", ""),
            "type_basis": ty.get("type_basis", ""), "llm_type": ty.get("llm_type", ""),
            "confidence": ty.get("confidence", ""), "reason": ty.get("reason", ""),
            "crossref_id": m.get("crossref", ""), "ror": m.get("ror", ""), "homepage": m.get("homepage", ""),
            "description": m.get("description", ""), "names_as_written": " | ".join(names),
            "n_papers": g.oa_id.nunique(), "n_awards": int(g.award.fillna("").ne("").sum()),
            "first_year": g.year.min(), "last_year": g.year.max(),
            "sources": "; ".join(sorted({x for v in (g["sources"] if "sources" in g else g["source"]) for x in G.S(v).split("; ") if x}))})
    reg = pd.DataFrame(out)
    for c in REVIEW:
        reg[c] = ""
    if old_path and Path(old_path).exists():
        old = pd.read_parquet(old_path) if str(old_path).endswith(".parquet") else pd.read_excel(old_path)
        old = old.fillna("").set_index("funder_key")
        for c in REVIEW:
            if c in old:
                reg[c] = reg.funder_key.map(old[c]).fillna("")
    for c, col in (("review_type", "type"), ("review_country", "country"), ("review_name", "name")):
        hit = reg[c].astype(str).str.strip().ne("")
        reg.loc[hit, col] = reg.loc[hit, c]
        if c == "review_type":
            reg.loc[hit, "type_basis"] = "reviewed"
    return reg[REG_COLS].sort_values("n_papers", ascending=False).reset_index(drop=True)


def _mode(s) -> str:
    if s is None:
        return ""
    v = s.fillna("").astype(str)
    v = v[v.ne("")]
    return v.mode().iloc[0] if len(v) else ""


def save_registry(reg: pd.DataFrame, folder) -> None:
    """funder_registry.parquet (for the code) and funder_registry.xlsx (to read and correct: fill the review_*
    columns, then rebuild; read back from the xlsx when it is newer)."""
    folder = Path(folder)
    reg.to_parquet(folder / "funder_registry.parquet", index=False)
    reg.to_excel(folder / "funder_registry.xlsx", index=False)


def registry_reviews(folder) -> Path | None:
    """The file your corrections are read from: the xlsx when you edited it after the parquet was written."""
    folder = Path(folder)
    x, p = folder / "funder_registry.xlsx", folder / "funder_registry.parquet"
    if x.exists() and (not p.exists() or x.stat().st_mtime > p.stat().st_mtime + 5):
        return x
    return p if p.exists() else None
