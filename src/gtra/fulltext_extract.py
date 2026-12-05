"""
Full-text extraction pilot: the same entity extraction as the abstract run (prompt v11, same keys, same
validator), but the LLM reads the WHOLE article: every section in reading order, every table (as text) and every
figure caption, with no character limit and no cap on the number of items returned.
Comparing both answers paper by paper shows what full text adds, field by field.

    FT_VERSION, FT_PROMPT          prompt = v11 + a short note on how to use the full text
    full_text(sections, objects)   whole article per work_id (sections in order + tables + figure captions)
    message_ft(batch)              TITLE / ABSTRACT / KEYWORDS / FULL TEXT per record, nothing truncated
    validate_ft(o)                 the v11 validator without its item caps
    draw_sample(...)               stratified pilot sample (by parser and study design)
    compare(abs_answers, ft_answers)     one row per paper x field: items in abstract answer, in full-text
                                         answer, common, gained, lost
    summary(cmp)                   per field: share of papers gaining items, mean items before / after, overlap
    review_sheet(...)              Excel sheet for a human check of the gained items (are they correct?)
"""
from __future__ import annotations

import re

import pandas as pd

from . import entities as E
from . import screen_llm as G

FT_VERSION = "gtra-entities-ft-pilot-v2"           # v2: whole article, no truncation, no item caps
FT_NOTE = """

FULL TEXT. Each record also carries the WHOLE ARTICLE after the abstract: every section in reading order
(introduction, methods, results, discussion, back matter...), then every table (as tab-separated text) and every
figure caption. Read all of it and use it for every key: tick species identified (also those only in Methods,
Results or tables), pathogens tested and detected, hosts sampled, every study country and sampling place
(district, village, park, farm), the exact sampling period, lab techniques, molecular targets, control tools and
outcomes, and the factors (drivers) the study tested. List every item; there is no maximum. Report only what THIS
study did or found: skip species, places or results that the text cites from other studies (typically in the
Introduction and Discussion). The evidence span may come from any section or table.
"""
FT_PROMPT = E.ENTITY_PROMPT_V11 + FT_NOTE

# fields compared (keys of the validated v11 object)
FIELDS = ["tick_mentions", "pathogens", "hosts", "diseases", "other_organisms", "study_countries", "study_places",
          "study_regions", "study_period", "habitat", "control_tools", "actives", "molecular_targets",
          "lab_techniques", "methods", "molecules", "drivers", "study_design"]


def full_text(sections: pd.DataFrame, objects: pd.DataFrame | None = None,
              include_references: bool = False) -> pd.Series:
    """Whole article per work_id: '## heading' + text for every section in reading order, then each table as
    text and each figure caption. Nothing is cut. The bibliography (canonical 'references') is left out unless
    include_references=True: it lists other studies, which the prompt asks the model to ignore."""
    s = sections.copy()
    if not include_references and "canonical" in s:
        s = s[s["canonical"].ne("references")]
    s = s.sort_values(["work_id", "order"])
    s["block"] = "## " + s["heading"].fillna("").astype(str) + "\n" + s["text"].fillna("").astype(str)
    body = s.groupby("work_id")["block"].agg("\n\n".join)
    if objects is None or objects.empty:
        return body.rename("full_text")
    o = objects.sort_values(["work_id", "order"]).copy()
    o["block"] = ("### " + o["kind"].fillna("").astype(str).str.upper() + " " + o["label"].fillna("").astype(str)
                  + "\n" + o["caption"].fillna("").astype(str)
                  + ("\n" + o["text"].fillna("").astype(str)).where(o["text"].fillna("").astype(str).ne(""), ""))
    objs = o.groupby("work_id")["block"].agg("\n\n".join)
    both = pd.concat([body.rename("b"), objs.rename("o")], axis=1)
    out = both["b"].fillna("") + ("\n\n## TABLES AND FIGURES\n" + both["o"]).where(both["o"].notna(), "")
    return out.str.strip().rename("full_text")


def message_ft(batch: list[dict]) -> str:
    parts = []
    for i, r in enumerate(batch, 1):
        ab = G.S(r.get("abstract")) or "[no abstract]"
        block = [f"{i}. TITLE: {G.S(r.get('oa_title'))}", f"ABSTRACT: {ab}"]
        kw = G.S(r.get("kw_author"))
        if kw:
            block.append(f"KEYWORDS: {kw}")
        ft = G.S(r.get("full_text"))
        if ft:
            block.append(f"FULL TEXT:\n{ft}")
        else:                                              # older samples: blocks only, still uncut
            for key, label in (("methods", "METHODS"), ("results", "RESULTS"), ("back", "BACK MATTER")):
                t = G.S(r.get(key))
                if t:
                    block.append(f"{label}:\n{t}")
        parts.append("\n".join(block))
    return "Extract from each record:\n\n" + "\n\n".join(parts)


def validate_ft(o: dict) -> dict | None:
    """The v11 validator with no cap on the number of items (abstract runs keep their caps)."""
    with E.uncapped():
        return E.llm_validate_v11(o)


def draw_sample(recs: pd.DataFrame, blocks: pd.DataFrame, docs: pd.DataFrame, n: int = 200,
                seed: int = 20261205, min_q: float = 0.6) -> pd.DataFrame:
    """Papers with a Methods block from a well-split full text (q_score >= min_q), stratified by parser
    (jats / grobid_tei / pymupdf / html) and spread over study designs. recs: the extraction records."""
    b = blocks.reset_index().rename(columns={"index": "work_id"}) if "work_id" not in blocks else blocks
    d = recs.merge(b[["work_id", "methods", "results", "back"]], left_on="oa_id", right_on="work_id", how="inner")
    d = d.merge(docs[["work_id", "parser", "q_score"]], on="work_id", how="left")
    d = d[d["methods"].fillna("").str.len().ge(800) & pd.to_numeric(d["q_score"], errors="coerce").ge(min_q)]
    shares = {"jats": 0.40, "grobid_tei": 0.25, "pymupdf": 0.20, "html": 0.15}
    out = []
    for p, sh in shares.items():
        g = d[d["parser"] == p]
        k = min(len(g), round(n * sh))
        if k:
            out.append(g.sample(k, random_state=seed))
    s = pd.concat(out) if out else d.head(0)
    if len(s) < n:                                         # top up from any parser
        rest = d[~d["oa_id"].isin(s["oa_id"]) & d["parser"].isin(list(shares))]
        s = pd.concat([s, rest.sample(min(len(rest), n - len(s)), random_state=seed)])
    return s.drop(columns=["work_id"]).reset_index(drop=True)


def _norm(x: str) -> str:
    x = G.S(x).lower()
    x = re.sub(r"[‐-―]", "-", x)
    x = re.sub(r"\s+", " ", re.sub(r"[^\w\s\-./>]", " ", x)).strip()
    return x


def _items(obj: dict, field: str) -> set[str]:
    v = (obj or {}).get(field)
    if v is None:
        return set()
    if isinstance(v, (str, int, float)):
        v = [v]
    out = set()
    for it in v if isinstance(v, (list, tuple, set)) else [v]:
        if isinstance(it, dict):
            it = (it.get("en") or it.get("name") or it.get("as_written") or it.get("factor_category")
                  or next((x for x in it.values() if isinstance(x, str) and x), ""))
        t = _norm(it)
        if t:
            out.add(t)
    return out


def compare(abs_answers: dict, ft_answers: dict, sample: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per paper x field. Only papers with both answers."""
    rows = []
    meta = sample.set_index("oa_id") if sample is not None else None
    for w in sorted(set(abs_answers) & set(ft_answers)):
        for f in FIELDS:
            a, b = _items(abs_answers[w], f), _items(ft_answers[w], f)
            rows.append({"oa_id": w, "field": f, "n_abstract": len(a), "n_fulltext": len(b),
                         "n_common": len(a & b), "gained": sorted(b - a), "lost": sorted(a - b),
                         "parser": meta.loc[w, "parser"] if meta is not None and w in meta.index else ""})
    df = pd.DataFrame(rows)
    df["n_gained"] = df["gained"].map(len)
    df["n_lost"] = df["lost"].map(len)
    return df


def summary(cmp: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    keys = ["field"] + ([by] if by else [])
    g = cmp.groupby(keys)
    s = pd.DataFrame({
        "papers": g["oa_id"].nunique(),
        "with_item_abstract": g.apply(lambda x: (x.n_abstract > 0).mean(), include_groups=False).round(3),
        "with_item_fulltext": g.apply(lambda x: (x.n_fulltext > 0).mean(), include_groups=False).round(3),
        "mean_items_abstract": g["n_abstract"].mean().round(2),
        "mean_items_fulltext": g["n_fulltext"].mean().round(2),
        "papers_gaining": g.apply(lambda x: (x.n_gained > 0).mean(), include_groups=False).round(3),
        "papers_losing": g.apply(lambda x: (x.n_lost > 0).mean(), include_groups=False).round(3),
        "overlap": g.apply(lambda x: (x.n_common.sum() / max(1, (x.n_abstract + x.n_fulltext - x.n_common).sum())),
                           include_groups=False).round(3),
    })
    return s.sort_values("papers_gaining", ascending=False) if not by else s


def review_sheet(cmp: pd.DataFrame, sample: pd.DataFrame, path, n_papers: int = 40, seed: int = 7,
                 fields=("tick_mentions", "pathogens", "hosts", "study_places", "study_period", "lab_techniques",
                         "drivers")) -> pd.DataFrame:
    """One row per (paper, field, gained or lost item) for n_papers papers, with a 'correct?' column to fill:
    is the item really what this study did or found (yes / no / unsure)?"""
    papers = cmp[cmp.field.isin(fields) & (cmp.n_gained + cmp.n_lost > 0)].oa_id.drop_duplicates()
    papers = papers.sample(min(n_papers, len(papers)), random_state=seed)
    t = sample.set_index("oa_id")
    rows = []
    for r in cmp[cmp.oa_id.isin(papers) & cmp.field.isin(fields)].itertuples():
        for kind, items in (("gained", r.gained), ("lost", r.lost)):
            for it in items:
                rows.append({"oa_id": r.oa_id, "title": G.S(t.loc[r.oa_id, "oa_title"])[:200] if r.oa_id in t.index else "",
                             "parser": r.parser, "field": r.field, "change": kind, "item": it, "correct": ""})
    df = pd.DataFrame(rows)
    with pd.ExcelWriter(path) as xw:
        df.to_excel(xw, sheet_name="review", index=False)
        pd.DataFrame({"how to fill": [
            "correct: yes = this study really reports it (open the paper if needed); no = wrong (cited from other "
            "studies, wrong place, hallucinated); unsure.",
            "gained = found only with full text; lost = found from the abstract but not with full text."]}
        ).to_excel(xw, sheet_name="instructions", index=False)
    return df
