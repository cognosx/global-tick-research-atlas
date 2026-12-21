"""Finding and judging spelling variants among curated organism names.

The curated list grows one paper at a time, so the same organism arrives written several ways: a plural
("hemoplasma" / "hemoplasmas"), a different case ("Rickettsia-like organisms" / "rickettsia-like organisms"), a
trailing code ("Coxiella-like endosymbionts (LE)"), an older spelling, or a name the nomenclature has since moved
("Rickettsia massiliae Bar29" -> a strain of a named species).

Names that LOOK like variants of each other are not always variants. "Ecotype 1" and "Ecotype 2", "Qinghai Lake virus
1 / 2 / 3", "genomic group I" and "II", "T. spp. MK" and "T. spp. TO3" differ only in a number or a code, and that
number is the paper's own labelling: merging them would state that two different things are one, and carrying one
paper's numbering into another would state that two papers mean the same thing by "variant 1". So a cluster whose
members differ only by a number or a code is never merged here, whatever the model answers -- it is reported as
paper-specific instead.

The division of labour: the key finds candidate clusters, the model reads the papers and proposes, NCBI / GBIF / ICTV
confirm what they can, and the curator decides. Nothing in this module writes a name into the lexicon.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd

from . import screen_llm as G
from . import llm_label as LL

NORM_VERSION = "gtra-namenorm-v1"

_STOP = {"the", "of", "and", "family", "genus", "group", "sp", "spp", "ssp", "subsp", "str", "strain", "sensu",
         "lato", "stricto", "candidatus", "novel", "new", "other", "isolate", "type", "var"}
_BRACKET = re.compile(r"\s*[\(\[][^)\]]*[)\]]\s*")
# A trailing label the paper itself assigned: a number, a roman numeral, or a short all-caps / mixed code.
# Case matters: "organisms" must not read as the code "ISMS".
_NUMTAIL = re.compile(r"[\s\-]+(?:\d+[a-z]?|[IVXLC]+|[A-Z][A-Za-z]{0,3}\d*|[A-Z]\d+)\.?\s*$")


def _plain(n: str) -> str:
    """Lower-case, bracket-free, singularised -- word order kept, so only true spellings of one name match."""
    n = _BRACKET.sub(" ", unicodedata.normalize("NFKD", G.S(n).lower()))
    n = "".join(c for c in n if not unicodedata.combining(c))
    n = n.replace("ae", "e").replace("oe", "e")      # haemoplasma / hemoplasma, coeruleus / ceruleus
    return " ".join(re.sub(r"(?<=[a-z]{3})s$", "", w) for w in re.sub(r"[^a-z0-9 \-]", " ", n).split())


def fold(n: str) -> str:
    """Accent-free, lower-case, singularised bag of the meaningful words: the key candidate variants share."""
    n = unicodedata.normalize("NFKD", G.S(n).lower())
    n = "".join(c for c in n if not unicodedata.combining(c))
    n = re.sub(r"[^a-z0-9 ]", " ", n).replace("ae", "e").replace("oe", "e")
    w = [re.sub(r"(?<=[a-z]{3})s$", "", x) for x in n.split()]
    return " ".join(sorted(x for x in w if len(x) > 2 and x not in _STOP))


def differ_by_number(names: list[str]) -> bool:
    """True when the members are the same words with a different number or code at the end ("Ecotype 1" / "2")."""
    if len({c for n in names for c in re.findall(r"[\(\[]([^)\]]+)[)\]]", G.S(n))}) > 1:
        return True                                      # "(myc1)" / "(myc2)": the brackets hold the distinguishing code
    stems = {_plain(_NUMTAIL.sub("", _BRACKET.sub(" ", G.S(n)).strip())) for n in names}
    tails = {G.S(m.group(0)).strip().lower() for n in names
             if (m := _NUMTAIL.search(_BRACKET.sub(" ", G.S(n)).strip()))}
    return len(stems) == 1 and len(tails) > 1


def surface_only(names: list[str]) -> bool:
    """True when the members differ only by case, plural or a bracketed code: merging loses nothing."""
    return len({_plain(n) for n in names}) == 1 and not differ_by_number(names)


def _one_letter_apart(keys: list[str]) -> list[tuple[str, str]]:
    """Pairs of keys that differ by one letter: a plain typo, which no folding rule catches."""
    out, by = [], defaultdict(list)
    for k in keys:
        if len(k) > 7:
            by[k[:3]].append(k)                            # only keys opening the same way are compared
    for group in by.values():
        for i, a_ in enumerate(group):
            for b_ in group[i + 1:]:
                if abs(len(a_) - len(b_)) <= 1 and _dist1(a_, b_):
                    out.append((a_, b_))
    return out


def _dist1(a: str, b: str) -> bool:
    """True when a and b are one edit apart: one letter changed, added, removed, or two letters swapped."""
    if a == b:
        return False
    if len(a) == len(b):
        d = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        return len(d) == 1 or (len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]])
    s_, l_ = (a, b) if len(a) < len(b) else (b, a)
    return any(l_[:i] + l_[i + 1:] == s_ for i in range(len(l_)))


def clusters(add: pd.DataFrame, name_col: str = "name") -> pd.DataFrame:
    """Candidate variant clusters among the curated names. One row per name, with the cluster it falls in."""
    seen: dict = defaultdict(set)
    for n in add[name_col].fillna(""):
        k = fold(n)
        if G.S(n).strip() and k:          # an empty key ("R.", "10", "novel", "Doe") is no name to compare: see short_names
            seen[k].add(G.S(n).strip())
    for a_, b_ in _one_letter_apart(list(seen)):          # typos the key cannot fold: "Caproleus" / "Capreolus"
        seen[a_] |= seen.pop(b_, set())
    rows = []
    for cid, (k, names) in enumerate(sorted((k, v) for k, v in seen.items() if len(v) > 1), 1):
        ns = sorted(names)
        variant = "numbered" if differ_by_number(ns) else "surface" if surface_only(ns) else "mixed"
        for n in ns:
            rows.append({"cluster": cid, "key": k, "name": n, "variant": variant, "members": len(ns)})
    return pd.DataFrame(rows, columns=["cluster", "key", "name", "variant", "members"])


def short_names(add: pd.DataFrame, name_col: str = "name") -> pd.DataFrame:
    """Curated names with nothing left to compare once case, plurals and label words are folded away: "R.", "10",
    "novel", "Doe", "T. spp.", "Group-C". They cannot be judged as variants and most are not names at all."""
    d = add.fillna("")
    m = d[name_col].str.strip().ne("") & d[name_col].map(fold).eq("") & d.get("facet", "").ne("ignore")
    return d[m][[c for c in ("term", "facet", name_col, "papers") if c in d]]


def check_accepted(j: pd.DataFrame, ncbi_fn=None, gbif_fn=None) -> pd.DataFrame:
    """Checks the model's accepted_name against NCBI, then GBIF. The model's name is advice, not a fact: where the
    authority knows it under another name, that name is shown beside it ("Chimay betaricinrhavirus" -> ICTV's
    binomial "Betaricinrhavirus chimay"); where no authority knows it, it is marked and never used as accepted."""
    d = j.copy()
    for c in ("authority", "authority_name"):
        d[c] = ""
    names = sorted({G.S(x) for x in d.get("accepted_name", pd.Series(dtype=str)) if G.S(x)})
    if not names:
        return d
    hits: dict = {}
    if ncbi_fn is not None:
        for r in ncbi_fn(names).fillna("").itertuples():
            if G.S(getattr(r, "taxid", "")):
                hits[G.S(r.query).lower()] = ("ncbi", G.S(r.sci_name))
    if gbif_fn is not None:
        left = [n for n in names if n.lower() not in hits]
        if left:
            for r in gbif_fn(left).fillna("").itertuples():
                if G.S(getattr(r, "gbif_key", "")):
                    hits[G.S(r.query).lower()] = ("gbif", G.S(getattr(r, "gbif_name", "")))
    for i, n in d["accepted_name"].fillna("").items():
        if not n:
            continue
        who, nm = hits.get(n.lower(), ("not found", ""))
        d.at[i, "authority"], d.at[i, "authority_name"] = who, nm
    return d


def with_context(cl: pd.DataFrame, add: pd.DataFrame, titles: dict | None = None,
                 name_col: str = "name") -> pd.DataFrame:
    """Adds, per name, the terms it was curated from and the titles of the papers it was read in."""
    t = titles or {}
    terms, ctx = [], []
    for n in cl[name_col]:
        rs = add[add[name_col].fillna("") == n]
        terms.append(" | ".join(sorted({G.S(x) for x in rs.get("term", pd.Series(dtype=str)) if G.S(x)}))[:200])
        ids = [i for s in rs.get("papers", pd.Series(dtype=str)).fillna("") for i in G.S(s).split()]
        ctx.append(" ; ".join(G.S(t.get(G.short_id(i), ""))[:160] for i in dict.fromkeys(ids) if t.get(G.short_id(i)))[:600])
    return cl.assign(terms=terms, context=ctx)


PROMPT = """You help a tick-research team decide whether organism names that look alike are the same organism.

You get one CLUSTER at a time: a list of names as different papers wrote them, the abbreviations they were curated
from, and titles of the papers they were read in. Judge ONLY from what you are given.

Answer:
- same_organism: "yes" if every name in the cluster refers to the same organism and differ only in spelling, plural,
  case, an abbreviation or an older name; "no" if they are different organisms, different strains, different
  variants, or if the numbering or code distinguishes them; "unsure" if the titles do not say.
- canonical: the one name to keep for the whole cluster, written as the literature writes it, if same_organism is
  "yes"; "" otherwise.
- accepted_name: the currently accepted scientific name (NCBI / GBIF / ICTV), if you are sure of it; "" if not.
  Never invent a species, never make a genus-level or family-level mention into a species.
- level: species | complex | genus | family | unspecified -- the most precise level the names actually support.
  An informal name ("Coxiella-like endosymbiont", "hemoplasmas", "spirochetes") is unspecified: it is a real mention
  but not a species.
- paper_specific: "yes" if the name only means something inside the paper that defined it (a strain label, "variant
  2", "genomic group I", "Ecotype 3", a local code), so it must not be applied to other papers; "no" otherwise.
- why: max 25 words, citing what in the names or titles decided it.

Return ONLY a JSON array, one object per cluster, same order, with keys:
i, same_organism, canonical, accepted_name, level, paper_specific, why"""


def message(batch: list[dict]) -> str:
    out = []
    for i, r in enumerate(batch, 1):
        out.append(f"{i}. NAMES: {G.S(r.get('names'))}\n   CURATED FROM: {G.S(r.get('terms')) or '-'}"
                   f"\n   PAPER TITLES: {G.S(r.get('context')) or '-'}")
    return "Clusters:\n\n" + "\n".join(out)


def validate(o: dict) -> dict | None:
    if not isinstance(o, dict):
        return None
    s = G.S(o.get("same_organism")).strip().lower()
    lv = G.S(o.get("level")).strip().lower()
    return {"same_organism": s if s in ("yes", "no", "unsure") else "unsure",
            "canonical": G.S(o.get("canonical")).strip()[:150],
            "accepted_name": G.S(o.get("accepted_name")).strip()[:150],
            "level": lv if lv in ("species", "complex", "genus", "family", "unspecified") else "",
            "paper_specific": "yes" if G.S(o.get("paper_specific")).strip().lower() == "yes" else "no",
            "why": G.S(o.get("why"))[:200]}


def judge(cl: pd.DataFrame, cache_dir: Path | None = None, providers=("gpt_6_luna",), batch: int = 8) -> pd.DataFrame:
    """Asks the model about each cluster. The answer is advice: a numbered cluster is never merged on its say-so."""
    g = (cl.groupby("cluster")
           .agg(names=("name", lambda s: " | ".join(sorted(s))), variant=("variant", "first"),
                terms=("terms", lambda s: " | ".join(sorted({x for x in s if G.S(x)}))[:300]),
                context=("context", lambda s: " ; ".join(sorted({x for x in s if G.S(x)}))[:800]))
           .reset_index())
    g["oa_id"] = "cluster-" + g.cluster.astype(str)        # the cache is keyed by record; a cluster is the record here
    ans = LL.extract(g, PROMPT, message, validate, NORM_VERSION, cache_dir=cache_dir,
                     providers=providers, batch=batch)[providers[0]]
    rows = []
    for r in g.itertuples():
        a = dict(ans.get(G.short_id(r.oa_id)) or {})
        if r.variant == "numbered":                           # the paper's own numbering: never one organism
            if a.get("same_organism") == "yes":
                a["why"] = f"[held back] model said yes; members differ only by number or code. {G.S(a.get('why'))}"[:200]
            a.update(same_organism="no", canonical="", paper_specific="yes")
        rows.append({"cluster": r.cluster, "names": r.names, "variant": r.variant, "terms": r.terms,
                     "titles": r.context, **a})
    return pd.DataFrame(rows)


def review_sheet(j: pd.DataFrame, cl: pd.DataFrame, path: Path) -> pd.DataFrame:
    """One row per name, the proposal beside it, and empty columns for the curator. Nothing is applied."""
    d = cl.merge(j.drop(columns=[c for c in ("names", "variant", "terms") if c in j]), on="cluster", how="left").fillna("")
    for c in ("authority", "authority_name"):
        if c not in d:
            d[c] = ""
    d["keep_name"] = ""
    d["accept"] = ""
    d["note"] = ""
    d = d[["cluster", "variant", "name", "terms", "same_organism", "canonical", "accepted_name", "level",
           "paper_specific", "authority", "authority_name", "why", "titles", "keep_name", "accept", "note"]]
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        pd.DataFrame({"how to read this": INSTRUCTIONS}).to_excel(w, sheet_name="how to use", index=False)
        d.to_excel(w, sheet_name="clusters", index=False)
    print(f"{d.cluster.nunique()} clusters, {len(d)} names -> {path}")
    return d


INSTRUCTIONS = [
    "Each cluster is a set of curated names that look like spellings of one organism. Nothing here has been applied.",
    "variant = surface: the names differ only by plural, case or a bracketed code. Merging them loses nothing.",
    "variant = numbered: the names differ by a number or a code ('Ecotype 1' / 'Ecotype 2'). These are NOT merged, and",
    "   the number means what the paper that wrote it says it means, so the name stays tied to that paper.",
    "variant = mixed: look at it. The model's answer is in same_organism / canonical / why.",
    "accept = y  -> use the proposal in canonical / accepted_name for this name.",
    "accept = n  -> leave this name as it is.",
    "keep_name   -> type the name you want instead, if neither fits. What you type always wins.",
    "authority / authority_name: what NCBI or GBIF call the model's accepted_name. 'not found' = no authority knows",
    "   it: do not use it as the accepted name. Where authority_name differs, the authority's spelling is the one to use.",
]
