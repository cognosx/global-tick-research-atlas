"""
Abbreviations defined in the papers themselves.

Most unresolved organism names are not misspellings: they are abbreviations the paper defines at first use
("Awat tick nairovirus (ATNV)", "ATNV, Awat tick nairovirus", "B. burgdorferi" after "Borrelia burgdorferi").
NCBI and GBIF cannot resolve those, and asking an LLM for every one of them is slow and uncertain, so the review
sheet filled up with them (641 rows of the first full run, 536 of which no authority knew).

This module reads the definition out of the paper's own text, with rules only (no model, no network):

    expand(term, text)             -> (expansion, how, evidence) for one abbreviation in one paper
    expansions(queue, texts)       -> suggested_name / source "paper_definition" for the rows it can settle
    initialisms(term, text)        -> "B. burgdorferi" -> "Borrelia burgdorferi" from the same paper
    lexicon(decided)               -> abbreviation -> accepted name, from rows already decided (reusable next run)
    apply_lexicon(queue, lex)      -> settles a term an earlier run already expanded

Rules used, in order (the first that matches wins; `how` says which):
    paren_after   full name (ABBR)            "Awat tick nairovirus (ATNV)"
    paren_before  ABBR (full name)            "ATNV (Awat tick nairovirus)"
    comma         ABBR, full name,            "ATNV, Awat tick nairovirus, was found"
    hereafter     full name, hereafter ABBR   "... (hereafter ATNV)"
    initialism    B. burgdorferi              the genus spelled out elsewhere in the same paper
Letters must match the abbreviation (first letters of the words, acronyms with digits allowed), so "(PCR)" or
"(95 % CI)" cannot be read as an organism.
"""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from . import screen_llm as G
from . import taxa_lexicon as TX

MAX_WORDS = 8                      # an expansion longer than this is not a name
_STOP = {"the", "a", "an", "of", "and", "or", "in", "for", "with", "from", "to", "by", "on", "at", "as", "its"}
_BAD_WORD = re.compile(r"(?i)\b(pcr|rna|sequencing|primer|assay|kit|method|protocol|analysis|study|sample|"
                       r"polymerase chain reaction|confidence interval|standard deviation|p ?value|odds ratio|"
                       r"et al|national|university|ministry|department|institute|committee|guidelines?)\b")
# an organism name carries a proper name or a taxonomic ending; "polymerase chain reaction" carries neither
_ORGANISM_CUE = re.compile(r"\b[A-ZÀ-Þ][a-zà-ÿ]|"
                           r"(?i:\b\w*(?:virus(?:es)?|viridae|viroid|phage|bacteri(?:um|a)|coccus|bacter|monas|"
                           r"plasma|spirochet\w*|rickettsi\w*|borreli\w*|spora|zoon|myces|ella)\b)")
_WORD = r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'\-]*"


def _letters(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _initials(phrase: str) -> str:
    ws = [w for w in re.findall(_WORD + r"|\d+", phrase) if w.lower() not in _STOP]
    return "".join(w[0].lower() if not w.isdigit() else w for w in ws)


def _fits(abbr: str, phrase: str) -> bool:
    """The abbreviation's letters must be the initials of the phrase's words (digits kept), allowing a trailing
    number ("Bole tick virus 1" -> BLTV1 / BTV1) and letters taken inside a word ("BLTV" from "BoLe Tick Virus")."""
    a, ini = _letters(abbr), _initials(phrase)
    if not a or not ini:
        return False
    if a == ini:
        return True
    an, inn = re.sub(r"\d+$", "", a), re.sub(r"\d+$", "", ini)
    if a != an and ini != inn and an == inn and a[len(an):] == ini[len(inn):]:
        return True
    # letters taken from inside the words ("CHOAV" from "Chaoyang virus", "CPTV1" from "Changping tick virus 1"):
    # the abbreviation's letters run in order through the phrase, and the phrase's initials run in order through
    # the abbreviation, so every word of the phrase is represented.
    pl = _letters(phrase)
    if len(a) < 3 or not pl.startswith(a[0]):
        return False

    def _subseq(small: str, big: str) -> bool:
        i = 0
        for ch in small:
            i = big.find(ch, i)
            if i < 0:
                return False
            i += 1
        return True

    return _subseq(a, pl) and _subseq(ini, a)


def _clean(phrase: str) -> str:
    p = re.sub(r"\s+", " ", phrase).strip(" ,;:.()")
    p = re.sub(r"(?i)^(the|a|an|novel|new|putative|candidate)\s+", "", p)
    return p


def _ok_phrase(p: str) -> bool:
    w = p.split()
    return (bool(p) and 1 < len(w) <= MAX_WORDS and not _BAD_WORD.search(p) and not re.search(r"\d{4}", p)
            and bool(_ORGANISM_CUE.search(p)))


def expand(term: str, text: str) -> tuple[str, str, str]:
    """(expansion, how, evidence sentence) for `term` in this paper's text; ("", "", "") when no definition is found."""
    t, txt = G.S(term).strip(), G.S(text)
    if not t or not txt or len(t) > 14:
        return ("", "", "")
    esc = re.escape(t)
    many = rf"(?:{_WORD}|\d+)(?:[ \-](?:{_WORD}|\d+)){{1,{MAX_WORDS - 1}}}"
    pats = [("paren_after", rf"({many})\s*[\(\[]\s*{esc}\s*[\)\]]"),
            ("paren_before", rf"{esc}\s*[\(\[]\s*({many})\s*[\)\]]"),
            ("hereafter", rf"({many})[^.]{{0,40}}?(?:hereafter|hereinafter|abbreviated(?: as)?|referred to as)\s*[\(\[]?\s*{esc}"),
            ("comma", rf"(?:^|[.;]\s|\b){esc}\s*,\s*({many})\s*[,.;]")]
    for how, pat in pats:
        for m in re.finditer(pat, txt, re.I if how == "comma" else 0):
            whole = _clean(m.group(1))
            ws = whole.split()
            # the regex is greedy ("We detected Awat tick nairovirus"): try the shortest ending that fits the letters
            ends = [" ".join(ws[-k:]) for k in range(2, min(len(ws), MAX_WORDS) + 1)] if how != "paren_before" else \
                [" ".join(ws[:k]) for k in range(2, min(len(ws), MAX_WORDS) + 1)]
            for ph in ends:
                if _ok_phrase(ph) and _fits(t, ph):
                    s = txt[max(0, m.start() - 120): m.end() + 120].replace("\n", " ")
                    return (ph, how, re.sub(r"\s+", " ", s).strip())
    return ("", "", "")


def initialisms(term: str, text: str) -> tuple[str, str, str]:
    """"B. burgdorferi" -> "Borrelia burgdorferi" when the genus is spelled out in the same paper."""
    # "B. burgdorferi", "B burgdorferi": a single capital, then a separator. "Cox-asia" is a strain code, not this.
    m = re.fullmatch(r"([A-Z])(?:[.\u00ad]\s*|\s+)([a-zà-ÿ][a-zà-ÿ\-]{2,})\.?", G.S(term).strip())
    if not m:
        return ("", "", "")
    first, epithet = m.group(1), m.group(2)
    txt = G.S(text)
    cand = Counter(g for g in re.findall(rf"\b({first}[a-zà-ÿ]{{2,}})\s+{re.escape(epithet)}\b", txt))
    if not cand:
        cand = Counter(g for g in re.findall(rf"\b({first}[a-zà-ÿ]{{3,}})\b", txt)
                       if g.lower() not in {"the", "this", "these", "those"})
    if not cand:
        return ("", "", "")
    genus, n = cand.most_common(1)[0]
    name = f"{genus} {epithet}"
    mm = re.search(re.escape(genus), txt)
    ev = re.sub(r"\s+", " ", txt[max(0, mm.start() - 100): mm.start() + 160]).strip() if mm else ""
    return (name, f"initialism (genus found {n}x in the paper)", ev)


def papers_of(layers: pd.DataFrame) -> dict:
    """{(facet, name): [oa_id, ...]} from the pseudo layer rows of entities.names_from_records."""
    out: dict = {}
    for r in layers.itertuples():
        for x in r.items:
            out.setdefault((r.facet, G.S(x)), []).append(G.S(r.oa_id))
    return out


_WRITTEN_FACETS = {"tick_taxa": ("ticks", "tick_mentions"), "pathogens": ("pathogens",),
                   "other_organisms": ("other_organisms",), "hosts": ("hosts_written",)}


def papers_written(records: list[dict]) -> dict:
    """{(facet, as_written): [oa_id, ...]} over EVERY organism named in the records, resolved or not.

    `papers_of` reads the curation layer rows, which by construction hold only names that still need a decision: once a
    code is curated the resolver knows it, the record no longer carries "not in lexicon", and no layer row is written
    for it. Looking a curated code up there therefore always finds nothing. This index reads the records themselves, so
    a code already in the lexicon is still found in the papers that use it."""
    out: dict = {}
    for j in records:
        oid = G.S(j.get("oa_id"))
        for facet, keys in _WRITTEN_FACETS.items():
            vals = []
            for k in keys:
                v = j.get(k)
                if isinstance(v, dict):                      # ticks: {"taxa": [...], "mentions": [...]}
                    v = [x for kk in ("taxa", "mentions", "tick_mentions") for x in (v.get(kk) or [])]
                for x in (v or []):
                    if isinstance(x, dict):
                        for f in ("as_written", "name", "en"):
                            y = x.get(f)                     # as_written is a list in the written records
                            vals += list(y) if isinstance(y, (list, tuple)) else [y]
                    else:
                        vals.append(x)
            for n in {G.S(x).strip() for x in vals if G.S(x).strip()}:
                out.setdefault((facet, n), []).append(oid)
    return out


def add_papers(queue: pd.DataFrame, layers: pd.DataFrame) -> pd.DataFrame:
    """Adds a `papers` column (space separated oa_ids) to the review queue, for expansions() and for the sheet."""
    by = papers_of(layers)
    q = queue.copy()
    q["papers"] = [" ".join(dict.fromkeys(by.get((f, x), [])))[:800] for f, x in zip(q.facet, q.found_as)]
    return q


def expansions(queue: pd.DataFrame, texts: dict, papers_col: str = "papers") -> pd.DataFrame:
    """Fills suggested_name / suggested_level / source / note for the rows a paper's own text can settle.
    `texts` = {oa_id: full text}; the queue's paper column holds the oa_ids a term was found in (space or comma
    separated). Rows that already have a suggestion or a decision are left alone."""
    q = queue.copy()
    for c in ("suggested_name", "suggested_level", "source", "note", "evidence_definition"):
        if c not in q:
            q[c] = ""
    for i, r in q.fillna("").iterrows():
        if G.S(r.get("decision")).strip() or G.S(r.get("suggested_name")).strip():
            continue
        term = G.S(r.get("cleaned")) or G.S(r.get("found_as"))
        ids = [x for x in re.split(r"[ ,;|]+", G.S(r.get(papers_col))) if x]
        best = ("", "", "")
        for w in ids[:20]:
            best = expand(term, texts.get(w, "")) or best
            if best[0]:
                break
            got = initialisms(term, texts.get(w, ""))
            if got[0]:
                best = got
                break
        if not best[0]:
            continue
        name, how, ev = best
        q.loc[i, ["suggested_name", "suggested_level", "source", "note", "evidence_definition"]] = [
            name, TX.level_from_name(name, default="species"), "paper_definition",
            f"defined in the paper ({how})", ev[:500]]
    return q


LEXICON_COLS = ["term", "name", "facet", "level", "source", "note"]


def lexicon(decided: pd.DataFrame) -> pd.DataFrame:
    """abbreviation -> name, from rows already decided (accepted or edited). Save it and pass it to apply_lexicon so
    the same abbreviation is never asked twice, in this project or the next."""
    d = decided.fillna("")
    keep = d[d.decision.isin(["accept", "edit"])]
    rows = []
    for r in keep.itertuples():
        term = G.S(r.cleaned) or G.S(r.found_as)
        name = G.S(getattr(r, "edit_name", "")) or G.S(getattr(r, "suggested_name", ""))
        if term and name and term.lower() != name.lower():
            rows.append({"term": term, "name": name, "facet": G.S(getattr(r, "edit_facet", "")) or G.S(r.facet),
                         "level": G.S(getattr(r, "edit_level", "")) or TX.level_from_name(name, default="species"),
                         "source": G.S(getattr(r, "source", "")) or "reviewed", "note": G.S(getattr(r, "note", ""))})
    return pd.DataFrame(rows, columns=LEXICON_COLS).drop_duplicates(["term", "facet"], keep="last")


def apply_lexicon(queue: pd.DataFrame, lex: pd.DataFrame) -> pd.DataFrame:
    """Suggests the name an earlier review already gave to the same abbreviation."""
    q = queue.copy()
    for c in ("suggested_name", "suggested_level", "source", "note"):
        if c not in q:
            q[c] = ""
    by = {(G.S(r.term).lower(), G.S(r.facet)): r for r in lex.fillna("").itertuples()}
    for i, r in q.fillna("").iterrows():
        if G.S(r.get("decision")).strip() or G.S(r.get("suggested_name")).strip():
            continue
        term = (G.S(r.get("cleaned")) or G.S(r.get("found_as"))).lower()
        hit = by.get((term, G.S(r.get("facet")))) or by.get((term, ""))
        if hit is None:
            continue
        q.loc[i, ["suggested_name", "suggested_level", "source", "note"]] = [
            hit.name, hit.level or "species", "reviewed_lexicon", "same abbreviation accepted in an earlier review"]
    return q


def scope_codes(add: pd.DataFrame, layers: pd.DataFrame, max_papers: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ties codes curated before scoping existed to the papers they were read in.

    `layers` is either the paper index from `papers_written(records)` -- what to pass, because it covers every name in
    the corpus -- or the curation layer rows, which only cover names still awaiting a decision.

    A code is given a `papers` scope when it occurs in at most `max_papers` papers of the corpus: there its meaning
    was read and nowhere else can it be applied. A code occurring in more papers is NOT scoped automatically, because
    the meaning was verified in one of them only and the others may use it differently ("AT" is a tick species in one
    paper and a Rickettsia genotype in another): those are returned for review.
    Returns (additions with scopes filled, codes to review)."""
    from . import taxa_lexicon as TX
    by = layers if isinstance(layers, dict) else papers_of(layers)
    d = add.copy()
    if "papers" not in d:
        d["papers"] = ""
    d["papers"] = d["papers"].fillna("")
    todo, review = [], []
    for i, r in d.iterrows():
        term = G.S(r.get("term"))
        if r["papers"] or G.S(r.get("facet")) == "ignore" or not TX.needs_paper_scope(term, G.S(r.get("name"))):
            continue
        ids = list(dict.fromkeys(by.get((G.S(r.get("facet")), term), []) or by.get(("", term), [])))
        if not ids:
            review.append({**r.to_dict(), "papers_found": 0, "why": "the code is not in this corpus any more"})
        elif len(ids) <= max_papers:
            d.at[i, "papers"] = " ".join(ids)
            todo.append(term)
        else:
            review.append({**r.to_dict(), "papers_found": len(ids),
                           "why": f"used in {len(ids)} papers: check that it means the same in each"})
    return d, pd.DataFrame(review)
