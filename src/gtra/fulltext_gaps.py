"""
Research gaps, recommendations and limitations stated by the authors (Discussion, Conclusion, Limitations,
abstract). A map of "what the field says it needs", by topic, organism, place and audience.

Cheap by design, like the claims (notebook 16): a rule-based finder keeps the sentences that carry a cue ("further
studies are needed", "little is known", "we recommend", "a limitation of this study"), and the LLM reads only those
sentences, five papers per call. Papers without a cue cost nothing.

    GAP_SECTIONS                       section kinds read
    CUE                                the sentence finder
    snippets(title, abstract, text)    numbered candidate sentences with their section
    snippets_from_store(path, ids)     the same, streamed from sections.parquet
    GAPS_PROMPT, message_gaps, validate_gaps, GAPS_VERSION
    table(answers, sample)             one row per statement
    public(t)                          the LLM's own short paraphrase is kept, the quoted evidence is dropped
    summary(t), review_sheet(t, path)
"""
from __future__ import annotations

import re

import pandas as pd

from . import screen_llm as G
from . import fulltext_facts as X
from . import fulltext_claims as C

GAPS_VERSION = "gtra-gaps-ft-pilot-v3"            # v3: "status" (open / addressed_here), topic tick_biology_molecular
# v2 (2026-12-07): wider "should / must / need to" candidates
GAP_SECTIONS = ("discussion", "results_discussion", "conclusion", "limitations", "introduction")

KINDS = ["gap", "recommendation", "limitation"]
TOPICS = ["surveillance_distribution", "pathogen_detection_diagnostics", "vector_competence_transmission",
          "ecology_climate_environment", "hosts_reservoirs_wildlife", "human_health_clinical",
          "animal_health_livestock", "control_acaricides_vaccines", "genomics_taxonomy", "tick_biology_molecular",
          "awareness_education_policy",
          "methods_sampling", "other"]
AUDIENCES = ["researchers", "public_health", "veterinary_services", "policy_makers", "farmers_public", "clinicians",
             "not_stated"]

CUE = re.compile(
    r"\b(?:further|future|more|additional|larger|longitudinal|long-term|systematic|comprehensive|follow-up|in-depth)\s+"
    r"(?:\w+\s+){0,3}?(?:stud(?:y|ies)|research|investigations?|surveys?|surveillance|work|sampling|analys[ie]s|"
    r"data|monitoring|efforts?|experiments?|trials?)\b(?:\s+\w+){0,6}?\s+(?:are|is|will be|would be|should|must|"
    r"needed|required|warranted|necessary)\b|"
    r"\b(?:is|are|remains?|still) (?:\w+ ){0,2}(?:needed|required|warranted|lacking|scarce|limited|unknown|unclear|"
    r"poorly (?:understood|known|documented|studied)|not (?:well )?(?:understood|known))\b|"
    r"\blittle is known\b|\bknowledge gaps?\b|\bgaps? in (?:our |the )?(?:knowledge|understanding|data)\b|"
    r"\b(?:lack|paucity|scarcity|absence|dearth) of (?:\w+ ){0,3}(?:data|information|knowledge|studies|research|"
    r"surveillance|evidence)\b|\bwe (?:strongly )?(?:recommend|suggest|propose|advocate|call for|urge)\b|"
    r"\b(?:it is|it would be) (?:\w+ ){0,1}(?:necessary|essential|important|crucial|recommended|advisable|vital|"
    r"urgent) to\b|\b(?:should|must|ought to|need to|needs to) (?:also |further |therefore |urgently )?(?:be )?"
    r"(?!be\b|noted|mentioned|emphasi[sz]ed|pointed|kept in mind|borne in mind|stressed|highlighted|considered as)\w+|"
    r"\b(?:need|needs) (?:for|to) (?:\w+ ){0,3}(?:surveillance|stud|research|control|monitor|investigat|"
    r"awareness|improv|develop|establish|implement)|\brecommendations?\b|\blimitations?\b|\bshortcomings?\b|"
    r"\bwarrants? (?:further|more|additional)\b|\bremains? to be (?:determined|elucidated|established|investigated|"
    r"clarified|explored)\b|\bdeserves? (?:further|more)\b|\bse necesitan\b|\bsão necessários\b|"
    r"\bdevraient être\b|\bil est nécessaire\b", re.I)
_NOISE = re.compile(r"\bwithin the limitations? of (?:the )?(?:test|assay|kit)\b|\bdetection limits?\b|"
                    r"\blimit of detection\b", re.I)
MAX_SNIPPETS, MAX_CHARS = 12, 450
_PRIORITY = {"abstract": 1, "conclusion": 2, "limitations": 2, "discussion": 3, "results_discussion": 3,
             "introduction": 6, "other": 8}


def snippets(title: str, abstract: str, text: str, k: int = MAX_SNIPPETS) -> str:
    """'- [CONCLUSION] Further studies are needed to ...' numbered by order of priority; '' when nothing matches."""
    blocks, cur = [("abstract", G.S(abstract))], "other"
    for part in re.split(r"(?m)^##+\s*", G.S(text)):
        if part.strip():
            head, _, body = part.partition("\n")
            lab = head.strip().lower() if head.strip().lower() in GAP_SECTIONS else C._label(head) if body else "other"
            cur = lab if lab != "other" else cur
            blocks.append((cur, body or head))
    found = []
    for sec, body in blocks:
        for s in C._sentences(body):
            if CUE.search(s) and not (_NOISE.search(s) and not CUE.search(_NOISE.sub(" ", s))):
                found.append((sec, s[:MAX_CHARS] + ("..." if len(s) > MAX_CHARS else "")))
    seen, out = set(), []
    for sec, s in sorted(found, key=lambda x: _PRIORITY.get(x[0], 8)):
        key = re.sub(r"\W+", "", s.lower())[:160]
        if key not in seen:
            seen.add(key)
            out.append((sec, s))
    return "\n".join(f"- [{sec.upper()}] {s}" for sec, s in out[:k])


def gap_text(sections: pd.DataFrame, kinds=GAP_SECTIONS) -> pd.Series:
    return C.claim_text(sections, kinds)


def snippets_from_store(path, ids, abstracts: dict | None = None, titles: dict | None = None,
                        batch_rows: int = 200_000) -> dict[str, str]:
    import pyarrow.dataset as ds
    ids = set(ids)
    d = ds.dataset(str(path))
    flt = ds.field("canonical").isin(list(GAP_SECTIONS)) & ds.field("work_id").isin(list(ids))
    parts: dict[str, list] = {}
    for b in d.to_batches(columns=["work_id", "order", "canonical", "text"], filter=flt, batch_size=batch_rows):
        for w, o, c, x in b.to_pandas().itertuples(index=False):
            if CUE.search(G.S(x)):
                parts.setdefault(w, []).append((o, c, x))
    abstracts, titles = abstracts or {}, titles or {}
    out = {}
    for w in ids:
        body = "\n\n".join(f"## {c}\n{x}" for o, c, x in sorted(parts.get(w, []), key=lambda z: z[0]))
        s = snippets(titles.get(w, ""), abstracts.get(w, ""), body)
        if s:
            out[w] = s
    return out


GAPS_PROMPT = f"""You read candidate sentences from tick research papers and extract what the AUTHORS say is missing
or needed: research gaps, recommendations and limitations. It feeds a global atlas of research needs on ticks and
tick-borne diseases. Each record has TITLE and numbered SENTENCES with their section in brackets. The sentences
were selected by keywords ("further studies", "little is known", "recommend", "limitation"), so some state nothing
useful: ignore those.

Return ONLY a JSON array, one object per record, same order: {{"i": record number, "items": [...]}}; items = []
when nothing qualifies. Each item:
- "kind": one of {KINDS}:
    gap             something unknown or not studied ("little is known about ...", "the role of X remains unclear",
                    "further studies are needed to determine ...")
    recommendation  an action proposed to someone (surveillance, control, awareness, a policy, a practice)
    limitation      a limitation of THIS study (small sample, one season, no molecular confirmation, ...)
- "topic": one of {TOPICS}.
- "status" (gaps only; "" for the other kinds): "addressed_here" when the gap is the one THIS paper sets out to fill
  (typical in the abstract or introduction: "little is known about X; here we ..."), "open" when it is still open
  after this paper (typical in the discussion or conclusion).
- "audience": who should act, one of {AUDIENCES} (researchers for research gaps unless the sentence names others).
- "organism": the tick, pathogen or host concerned AS WRITTEN, or "" (no pronouns: use the name given elsewhere).
- "place": AS WRITTEN or ""; "country": ISO 3166 alpha-3 of that place, or "".
- "summary": the need in YOUR OWN WORDS, <= 15 words, English, specific ("vector competence of H. marginatum for
  CCHFV in Spain"), never a copied phrase.
- "section": the bracketed section, lower case.
- "evidence": the sentence shortened to <= 30 words, copied as written.
Topic tick_biology_molecular = tick physiology, saliva, immunity, genes and proteins of the tick itself; use
"other" only when no topic fits.
Rules: only statements about ticks, tick-borne pathogens, their hosts, diseases or control. Not items: generic
boilerplate ("more studies are always needed" with no subject), statements about other papers' limitations,
detection limits of an assay. Merge repeats: one item per distinct need. At most 6 items per record, the most
specific first."""


def message_gaps(batch: list[dict]) -> str:
    parts = []
    for i, r in enumerate(batch, 1):
        s = G.S(r.get("snippets")) or snippets(r.get("oa_title"), r.get("abstract"), r.get("full_text"))
        parts.append(f"{i}. TITLE: {G.S(r.get('oa_title'))}\nSENTENCES:\n{s or '- (none)'}")
    return "Extract the gaps, recommendations and limitations of each record:\n\n" + "\n\n".join(parts)


def validate_gaps(o: dict) -> dict | None:
    if not isinstance(o, dict):
        return None
    out = []
    for c in X._list(o.get("items")):
        if not isinstance(c, dict) or not G.S(c.get("summary")).strip():
            continue
        kind = X._enum(c.get("kind"), KINDS, "gap")
        st = G.S(c.get("status")).strip().lower()
        out.append({"kind": kind, "status": (st if st in ("open", "addressed_here") else "open") if kind == "gap" else "", "topic": X._enum(c.get("topic"), TOPICS, "other"),
                    "audience": X._enum(c.get("audience"), AUDIENCES, "not_stated"),
                    "organism": G.S(c.get("organism")).strip(), "place": G.S(c.get("place")).strip(),
                    "country": C._country(c.get("country")),
                    "summary": " ".join(G.S(c.get("summary")).split()[:20]),
                    "section": G.S(c.get("section")).strip().lower().strip("[]"),
                    "evidence": G.S(c.get("evidence")).strip()})
    return {"items": out[:8]}


COLS = ["oa_id", "n", "kind", "status", "topic", "audience", "organism", "place", "country", "summary", "section", "evidence"]


def table(answers: dict, sample: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = [{"oa_id": w, "n": i + 1, **c} for w, o in answers.items() for i, c in enumerate((o or {}).get("items") or [])]
    t = pd.DataFrame(rows, columns=COLS)
    if sample is not None and "oa_year" in sample:
        t = t.merge(sample[["oa_id", "oa_year"]].drop_duplicates("oa_id"), on="oa_id", how="left")
    return t


def checks(t: pd.DataFrame, texts: dict) -> pd.DataFrame:
    """evidence_in_text (the quoted words are in the paper, >= 80 %), summary_copied (the 'own words' summary
    shares a run of 8+ words with the evidence: to rewrite before release)."""
    t = t.copy()
    def _in(w, ev):
        words = re.findall(r"[a-z0-9]{3,}", G.S(ev).lower())
        txt = G.S(texts.get(w)).lower()
        return bool(words) and sum(x in txt for x in words) / len(words) >= 0.8
    t["evidence_in_text"] = [_in(w, e) for w, e in zip(t.oa_id, t.evidence)]
    def _copied(s, e):
        a, b = G.S(s).lower().split(), " ".join(G.S(e).lower().split())
        return any(" ".join(a[i:i + 8]) in b for i in range(max(0, len(a) - 7))) if len(a) >= 8 else False
    t["summary_copied"] = [_copied(s, e) for s, e in zip(t.summary, t.evidence)]
    return t


def public(t: pd.DataFrame) -> pd.DataFrame:
    """No text from the papers: evidence dropped; a summary that copies 8+ words of the paper is dropped too."""
    d = t.drop(columns=["evidence"], errors="ignore").copy()
    if "summary_copied" in d:
        d.loc[d.summary_copied, "summary"] = ""
    return d


def summary(t: pd.DataFrame) -> pd.DataFrame:
    return t.groupby(["kind", "topic"]).agg(items=("oa_id", "size"), papers=("oa_id", "nunique")).reset_index() \
        .sort_values(["kind", "papers"], ascending=[True, False])


def review_sheet(t: pd.DataFrame, path, n_papers: int = 30, seed: int = 19) -> pd.DataFrame:
    import numpy as np
    ids = sorted(t.oa_id.unique())
    pick = set(np.random.default_rng(seed).choice(ids, size=min(n_papers, len(ids)), replace=False))
    r = t[t.oa_id.isin(pick)].copy()
    for c in ("correct", "fix"):
        r[c] = ""
    from pathlib import Path
    p = Path(path)
    if p.exists():
        old = pd.read_excel(p).fillna("")
        k = lambda d: d.oa_id.astype(str) + "|" + d.summary.astype(str)
        m = dict(zip(k(old), old.to_dict("records")))
        for c in ("correct", "fix"):
            r[c] = [m.get(x, {}).get(c, "") for x in k(r)]
    r.to_excel(p, index=False)
    return r
