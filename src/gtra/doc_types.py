"""
GTRA document types (gtra-doctype-v1): two levels for science-of-science analysis.

Level 1 (doc_type_l1)       Level 2 (doc_type_l2)
  research                  original_article, short_communication, case_report, data_paper,
                            methods_protocol, conference_paper, conference_abstract, thesis,
                            research_chapter
  evidence_synthesis        systematic_review, meta_analysis, scoping_review, narrative_review,
                            guideline_consensus, review_chapter
  scholarly_communication   editorial, commentary, letter, reply, news, book_review, erratum,
                            retraction_notice, obituary
  non_scholarly_record      taxonomic_treatment, figure_or_supplement, dataset_record,
                            repository_other, paratext

How a type is decided (first rule that fires wins; every record keeps the rule, the
evidence and a strength):
  1  non-scholarly records (record_kind rules, DataCite types, paratext titles)   strong
  2  notices: erratum / retraction / expression of concern                       strong
  3  PubMed publication types                                                     strong
  4  title patterns that name the type ("A systematic review", "Case report")     medium
  5  Semantic Scholar publication types                                          medium
  6  Crossref / OpenAlex type, source type (conference), page count               medium
  7  default: original_article                                                    default
Then `needs_llm` marks records where strong/medium signals disagree, reviews without a
subtype, and short items (<= 2 pages or no abstract) that defaulted. Only those go to an LLM.
Flags kept separately (not types): is_preprint, is_retracted.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .record_kind import record_kind as _record_kind

L1 = {
    "research": ["original_article", "short_communication", "case_report", "data_paper", "methods_protocol",
                 "conference_paper", "conference_abstract", "thesis", "research_chapter"],
    "evidence_synthesis": ["systematic_review", "meta_analysis", "scoping_review", "narrative_review",
                           "guideline_consensus", "review_chapter"],
    "scholarly_communication": ["editorial", "commentary", "letter", "reply", "news", "book_review", "erratum",
                                "retraction_notice", "obituary"],
    "non_scholarly_record": ["taxonomic_treatment", "figure_or_supplement", "dataset_record", "repository_other",
                             "paratext"],
}
L2_TO_L1 = {t: k for k, v in L1.items() for t in v}
TYPES = list(L2_TO_L1)
DOCTYPE_VERSION = "gtra-doctype-v1"


def S(x) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except (TypeError, ValueError):
        pass
    return str(x)


# --------------------------------------------------------------------------- signal maps
PUBMED = [  # (publication type, level-2 type) in priority order
    ("Retraction of Publication", "retraction_notice"), ("Expression of Concern", "retraction_notice"),
    ("Published Erratum", "erratum"), ("Meta-Analysis", "meta_analysis"), ("Systematic Review", "systematic_review"),
    ("Scoping Review", "scoping_review"), ("Practice Guideline", "guideline_consensus"),
    ("Guideline", "guideline_consensus"), ("Consensus Development Conference", "guideline_consensus"),
    ("Consensus Development Conference, NIH", "guideline_consensus"), ("Case Reports", "case_report"),
    ("Obituary", "obituary"), ("Editorial", "editorial"), ("Introductory Journal Article", "editorial"),
    ("News", "news"), ("Newspaper Article", "news"), ("Interview", "news"), ("Letter", "letter"),
    ("Comment", "commentary"), ("Lecture", "commentary"), ("Address", "commentary"), ("Congress", "conference_abstract"),
    ("Dataset", "data_paper"), ("Review", "narrative_review"),
]
S2 = [("MetaAnalysis", "meta_analysis"), ("CaseReport", "case_report"), ("Editorial", "editorial"),
      ("News", "news"), ("LettersAndComments", "letter"), ("Dataset", "data_paper"), ("Review", "narrative_review"),
      ("Conference", "conference_paper"), ("BookSection", "research_chapter")]
OA_TYPE = {"review": "narrative_review", "letter": "letter", "editorial": "editorial", "erratum": "erratum",
           "retraction": "retraction_notice", "paratext": "paratext", "dissertation": "thesis",
           "book-chapter": "research_chapter", "dataset": "dataset_record", "peer-review": "commentary",
           "supplementary-materials": "figure_or_supplement"}
CR_TYPE = {"proceedings-article": "conference_paper", "dissertation": "thesis", "book-chapter": "research_chapter",
           "dataset": "dataset_record", "component": "figure_or_supplement", "peer-review": "commentary",
           "posted-content": None, "journal-article": None, "report": None}

LAB = r"(?:^|[:\-\u2013\u2014.?]\s*)"   # the word LABELS the paper: at the start or after ':' '-' '.'
TITLE_RULES = [  # (regex on the cleaned title, type); multilingual where common in tick literature
    # strong anywhere
    (r"\bmeta[- ]?analy|\bmetan[áa]lis|\bm[ée]ta-analyse", "meta_analysis"),
    (r"\bsystematic (literature )?review\b|\brevis[ãa]o sistem[áa]tica|\brevisi[óo]n sistem[áa]tica|\brevue syst[ée]matique", "systematic_review"),
    (r"\bscoping review\b|\bmapping review\b|\brevis[ãa]o de escopo|\brevisi[óo]n de alcance|\bbibliometric (analysis|review|study)\b", "scoping_review"),
    (r"\b(practice guidelines?|consensus statement|position (paper|statement)|expert consensus)\b", "guideline_consensus"),
    (r"\b(case report|case series|a case of|report of (a|an|two|three) cases?|relato de caso|caso cl[íi]nico|reporte de caso|cas clinique)\b", "case_report"),
    (r"^(reply|response|in reply|author'?s? reply|rebuttal)\b|^(reply|response) to\b", "reply"),
    (r"\bletter to the editor\b|^letter\b|\bcarta al editor\b|\bcarta ao editor\b", "letter"),
    (r"^(editorial|foreword|preface|guest editorial|introduction to the special issue)\b", "editorial"),
    (r"\b(obituary|in memoriam)\b", "obituary"),
    (r"^book review\b", "book_review"),
    (r"\b(data descriptor|data paper)\b|" + LAB + r"an? (new )?(dataset|database) (of|for)\b", "data_paper"),
    (r"^(short communication|brief report|rapid communication|research note|short note|nota curta|nota breve|comunicaci[óo]n corta)\b", "short_communication"),
    (r"\b(phd|doctoral|master'?s?) (thesis|dissertation)\b|^(thesis|dissertation|tese|tesis)\b|\bnoticia de tesis\b", "thesis"),
    (r"^(abstracts?|proceedings|conference report|congress|symposium)\b|\babstracts? (of|from) the\b", "conference_abstract"),
    # weak words: only when they label the paper
    (LAB + r"(an? )?(commentary|perspective|viewpoint|opinion|point of view|debate)\b", "commentary"),
    (LAB + r"(guidelines?|recommendations?|consensus)( for| on| statement)?\b", "guideline_consensus"),
    (r"\bstudy protocol\b|\btechnical note\b|\bnota t[ée]cnica\b|" + LAB + r"(an? )?(new |improved )?(method|protocol)( for)?\b", "methods_protocol"),
    (LAB + r"(an? )?(brief |short |comprehensive |critical |updated? |mini[- ]?)?(review|overview|update)\b|"
     r"\b(literature review|review of (the )?literature|revis[ãa]o (de|da) literatura|revisi[óo]n (de la )?literatura|revis[ãa]o|revisi[óo]n)\b|^(a )?review (of|on)\b",
     "narrative_review"),
]
_TITLE_RX = [(re.compile(p, re.I), t) for p, t in TITLE_RULES]
PARATEXT = re.compile(r"(?i)^\s*(front matter|back matter|table of contents|contents|index|cover|masthead|"
                      r"issue information|editorial board|author index|subject index|instructions? (for|to) authors|"
                      r"acknowledg(e)?ments? to reviewers|reviewers? (list|thanks))\s*\.?$")
WEAK_TITLE_TYPES = {"commentary", "guideline_consensus", "methods_protocol", "narrative_review", "data_paper"}
REVIEW_TYPES = {"systematic_review", "meta_analysis", "scoping_review", "narrative_review", "guideline_consensus"}


def _clean(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", S(t))).strip().lower()


def title_type(title: str) -> str | None:
    t = _clean(title)
    for rx, ty in _TITLE_RX:
        if rx.search(t):
            return ty
    return None


def _pages(fp, lp) -> int | None:
    """Page count, or None when unknown. Article numbers ("e0123456", "105839", "S12") are not
    pages: first == last there, so a 1-page count is only trusted for small plain page numbers."""
    f, l = S(fp).strip(), S(lp).strip()
    if not f or not l:
        return None
    if not (f.isdigit() and l.isdigit()):
        return None
    a, b = int(f), int(l)
    if a == b and a >= 500:
        return None
    return b - a + 1 if 0 < b - a + 1 < 500 else None


def _first(types: str, table) -> str | None:
    have = set(S(types).split("|"))
    for k, v in table:
        if k in have:
            return v
    return None


# --------------------------------------------------------------------------- rules
def classify_row(r: dict) -> dict:
    title, doi = S(r.get("oa_title")), S(r.get("oa_doi"))
    oa_t, cr_t = S(r.get("oa_type")).lower(), S(r.get("type_crossref")).lower()
    src_t = S(r.get("oa_source_type")).lower()
    pages = _pages(r.get("oa_first_page"), r.get("oa_last_page"))
    has_abs = len(S(r.get("oa_abstract"))) >= 100 or len(S(r.get("pm_abstract"))) >= 100
    pm = _first(r.get("pm_pubtypes"), PUBMED)
    s2 = _first(r.get("s2_types"), S2)
    tt = title_type(title)
    oa = OA_TYPE.get(oa_t)
    cr = CR_TYPE.get(cr_t)
    dc = S(r.get("dc_type_general"))
    signals = {"pubmed": pm, "title": tt, "s2": s2, "openalex": oa, "crossref": cr}

    def out(t, rule, strength):
        return {"doc_type_l2": t, "doc_type_l1": L2_TO_L1[t], "doctype_rule": rule, "doctype_strength": strength,
                "doctype_signals": "|".join(f"{k}={v}" for k, v in signals.items() if v)}

    # 1 non-scholarly records
    rk = _record_kind(title, doi)
    if rk == "taxonomic_treatment":
        return out("taxonomic_treatment", "record_kind", "strong")
    if rk == "figure_or_supplement" or cr_t == "component":
        return out("figure_or_supplement", "record_kind", "strong")
    if PARATEXT.match(title) or oa_t == "paratext":
        return out("paratext", "paratext", "strong")
    if dc in ("Dataset", "Image", "Software", "Collection", "Audiovisual", "PhysicalObject"):
        return out("dataset_record" if dc == "Dataset" else "repository_other", "datacite", "strong")
    # 2 notices
    if rk == "notice" or oa_t in ("erratum", "retraction") or pm in ("erratum", "retraction_notice"):
        t = pm if pm in ("erratum", "retraction_notice") else (
            "retraction_notice" if re.search(r"(?i)retract|expression of concern|withdrawn", title) or oa_t == "retraction"
            else "erratum")
        return out(t, "notice", "strong")
    # 3 PubMed
    if pm:
        if pm == "narrative_review" and tt in REVIEW_TYPES:      # Review + title names the subtype
            return out(tt, "pubmed+title", "strong")
        return out(pm, "pubmed", "strong")
    # 4 title
    if tt:
        if tt == "narrative_review" and oa_t not in ("review",) and s2 != "narrative_review" and has_abs:
            pass  # "review of" in a research title is weak alone: fall through to other signals
        else:
            return out(tt, "title", "medium")
    # 5 Semantic Scholar
    if s2:
        if s2 == "conference_paper" and (pages is not None and pages <= 2 or not has_abs):
            return out("conference_abstract", "s2+pages", "medium")
        return out(s2, "s2", "medium")
    # 6 Crossref / OpenAlex / source
    if cr:
        if cr == "research_chapter" and tt == "narrative_review":
            return out("review_chapter", "crossref+title", "medium")
        return out(cr, "crossref", "medium")
    if oa:
        if oa == "research_chapter" and tt == "narrative_review":
            return out("review_chapter", "openalex+title", "medium")
        return out(oa, "openalex", "medium")
    if src_t == "conference":
        return out("conference_abstract" if (pages is not None and pages <= 2) or not has_abs else "conference_paper",
                   "source_type", "medium")
    if rk == "repository_other":
        return out("repository_other", "record_kind", "medium")
    # 7 default
    return out("original_article", "default", "default")


def needs_llm(r: dict, d: dict) -> str:
    """Why an LLM should look ('' = no)."""
    t = d["doc_type_l2"]
    if d["doctype_strength"] == "strong":
        if t == "narrative_review" and title_type(r.get("oa_title")) is None and d["doctype_rule"] == "pubmed":
            return "review_subtype"
        return ""
    sig = {k: v for k, v in (s.split("=") for s in d["doctype_signals"].split("|") if s)}
    vals = {v for v in sig.values() if v}
    if len({L2_TO_L1.get(v) for v in vals}) > 1:
        return "signals_disagree"
    if t == "narrative_review" and d["doctype_rule"] in ("openalex", "s2"):
        return "review_subtype"
    if d["doctype_rule"] == "title" and t in WEAK_TITLE_TYPES and len(vals) == 1:
        return "weak_title_rule"              # only the title word decided: let the LLM confirm
    pages = _pages(r.get("oa_first_page"), r.get("oa_last_page"))
    has_abs = len(S(r.get("oa_abstract"))) >= 100 or len(S(r.get("pm_abstract"))) >= 100
    if d["doctype_rule"] == "default" and ((pages is not None and pages <= 2) or not has_abs):
        return "short_or_no_abstract"
    return ""


def classify(df: pd.DataFrame) -> pd.DataFrame:
    recs = df.to_dict("records")
    rows = []
    for r in recs:
        d = classify_row(r)
        d["doctype_needs_llm"] = needs_llm(r, d)
        rows.append(d)
    out = pd.concat([df[["oa_id"]].reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    t = df.get("oa_type", pd.Series("", index=df.index)).astype(str).str.lower().reset_index(drop=True)
    cr = df.get("type_crossref", pd.Series("", index=df.index)).astype(str).str.lower().reset_index(drop=True)
    out["is_preprint"] = t.eq("preprint") | cr.eq("posted-content")
    out["is_retracted"] = df.get("oa_is_retracted", pd.Series(False, index=df.index)).fillna(False).astype(bool).values
    out["doctype_version"] = DOCTYPE_VERSION
    return out


# --------------------------------------------------------------------------- LLM for the hard cases
DOCTYPE_PROMPT = """You classify scientific records by DOCUMENT TYPE for a science-of-science study. Read the title,
abstract and the metadata hints. Records may be in any language.

Choose EXACTLY ONE type:
research:
  original_article      full primary study with methods and results
  short_communication   brief primary study (short communication, research note, brief report)
  case_report           one or a few clinical or veterinary cases
  data_paper            describes a dataset or database as its main contribution
  methods_protocol      a new method, technique, tool or a study protocol
  conference_paper      full paper in conference proceedings
  conference_abstract   meeting abstract, poster or proceedings abstract (usually 1-2 pages, no full methods)
  thesis                thesis or dissertation
  research_chapter      book chapter reporting primary research
evidence_synthesis:
  systematic_review     review with a stated systematic search and selection
  meta_analysis         pools results statistically
  scoping_review        maps the literature with a stated method (scoping, mapping, bibliometric review)
  narrative_review      review without a systematic method
  guideline_consensus   guidelines, recommendations, consensus or position statements
  review_chapter        book chapter that reviews a topic
scholarly_communication:
  editorial, commentary (opinion, perspective, viewpoint), letter, reply, news, book_review, erratum,
  retraction_notice, obituary

Rules: bibliometric or scientometric studies of the literature are scoping_review. A review must SUMMARISE
literature; "a review of cases at our clinic" is original_article. When the text is too short, use the
metadata hints and prefer the most likely type; set confidence "low".

Return ONLY a JSON array, one object per record, same order:
[{"i":1,"type":"original_article","evidence":"verbatim span (max 20 words) or 'metadata'","confidence":"high|medium|low"}]"""

DOCTYPE_LLM_TYPES = [t for t in TYPES if L2_TO_L1[t] != "non_scholarly_record"]


def llm_message(batch: list[dict]) -> str:
    parts = []
    for i, r in enumerate(batch, 1):
        ab = S(r.get("oa_abstract")) or S(r.get("pm_abstract")) or "[no abstract]"
        hints = "; ".join(f"{k}: {v}" for k, v in [
            ("OpenAlex type", r.get("oa_type")), ("Crossref type", r.get("type_crossref")),
            ("PubMed types", r.get("pm_pubtypes")), ("Semantic Scholar types", r.get("s2_types")),
            ("source", r.get("oa_journal")), ("source type", r.get("oa_source_type")),
            ("pages", _pages(r.get("oa_first_page"), r.get("oa_last_page")))] if S(v))
        parts.append(f"{i}. TITLE: {S(r.get('oa_title'))[:400]}\nABSTRACT: {ab[:2000]}\nHINTS: {hints}")
    return "Classify each record:\n\n" + "\n\n".join(parts)


def apply_llm(types: pd.DataFrame, llm: pd.DataFrame) -> pd.DataFrame:
    """llm: oa_id, label (final type), agree, conf from llm_label.label()."""
    out = types.copy()
    m = llm.set_index("oa_id")
    hit = out["oa_id"].isin(m.index) & m.reindex(out["oa_id"])["label"].isin(DOCTYPE_LLM_TYPES).values
    out.loc[hit, "doctype_rule_before_llm"] = out.loc[hit, "doctype_rule"]
    out.loc[hit, "doc_type_l2"] = out.loc[hit, "oa_id"].map(m["label"]).values
    out.loc[hit, "doc_type_l1"] = out.loc[hit, "doc_type_l2"].map(L2_TO_L1).values
    out.loc[hit, "doctype_rule"] = "llm"
    out.loc[hit, "doctype_strength"] = np.where(out.loc[hit, "oa_id"].map(m["agree"]).fillna(False), "medium", "low")
    return out


# --------------------------------------------------------------------------- validation
def draw_sample(types: pd.DataFrame, works: pd.DataFrame, n: int = 300, seed: int = 20261128) -> pd.DataFrame:
    """Stratified by level-2 type x rule (sqrt allocation, >= 3 per stratum), with weights."""
    d = types.merge(works[["oa_id", "oa_title", "oa_abstract", "oa_year", "oa_type", "oa_journal"]], on="oa_id")
    d["_stratum"] = d["doc_type_l2"] + "|" + d["doctype_rule"]
    sizes = d["_stratum"].value_counts()
    alloc = (np.sqrt(sizes) / np.sqrt(sizes).sum() * n).round().astype(int).clip(lower=3).clip(upper=sizes)
    while alloc.sum() > n:
        alloc[alloc.idxmax()] -= 1
    s = pd.concat([d[d["_stratum"] == k].sample(v, random_state=seed) for k, v in alloc.items() if v > 0])
    s = s.sample(frac=1, random_state=seed)
    s["_weight"] = s["_stratum"].map(sizes / alloc)
    s["record_no"] = range(1, len(s) + 1)
    return s.reset_index(drop=True)


def write_sheet(sample: pd.DataFrame, path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = "coding"
    ws.append(["record_no", "oa_id", "year", "journal", "title", "abstract", "type_l2", "memo"])
    for _, r in sample.iterrows():
        ws.append([int(r["record_no"]), r["oa_id"], S(r["oa_year"]), S(r["oa_journal"]), S(r["oa_title"]),
                   S(r["oa_abstract"])[:3000] or "[no abstract]", None, None])
    for i, w in enumerate([8, 13, 6, 25, 45, 90, 22, 30], 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    for c in ws[1]:
        c.font, c.fill = Font(bold=True), PatternFill("solid", fgColor="DFE9F6")
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "G2"
    dv = DataValidation(type="list", formula1='"' + ",".join(TYPES) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"G2:G{len(sample) + 1}")
    key = wb.create_sheet("key_do_not_open")
    key.append(["record_no", "oa_id", "_stratum", "_weight"])
    for _, r in sample.iterrows():
        key.append([int(r["record_no"]), r["oa_id"], r["_stratum"], float(r["_weight"])])
    key.sheet_state = "hidden"
    leg = wb.create_sheet("types")
    leg.append(["level 1", "level 2"])
    for l1, l2s in L1.items():
        for t in l2s:
            leg.append([l1, t])
    wb.save(path)


def score_sheet(path, types: pd.DataFrame) -> pd.DataFrame:
    c = pd.read_excel(path, sheet_name="coding")
    k = pd.read_excel(path, sheet_name="key_do_not_open")
    c = c[c["type_l2"].isin(TYPES)].merge(k[["record_no", "_stratum", "_weight"]], on="record_no")
    m = c.merge(types[["oa_id", "doc_type_l2", "doc_type_l1", "doctype_rule"]], on="oa_id")
    if m.empty:
        print("nothing coded yet")
        return m
    m["h_l1"] = m["type_l2"].map(L2_TO_L1)
    w = m["_weight"]
    res = pd.DataFrame([{
        "n": len(m),
        "level1_accuracy_weighted": round(np.average(m["h_l1"] == m["doc_type_l1"], weights=w), 3),
        "level2_accuracy_weighted": round(np.average(m["type_l2"] == m["doc_type_l2"], weights=w), 3),
        "level1_accuracy_raw": round((m["h_l1"] == m["doc_type_l1"]).mean(), 3),
        "level2_accuracy_raw": round((m["type_l2"] == m["doc_type_l2"]).mean(), 3)}])
    print(res.to_string(index=False))
    print("\nby rule (raw accuracy, level 2):")
    print(m.groupby("doctype_rule").apply(lambda g: pd.Series({"n": len(g), "acc": round((g["type_l2"] == g["doc_type_l2"]).mean(), 3)})).to_string())
    print("\nconfusion level 1 (rows = you):")
    print(pd.crosstab(m["h_l1"], m["doc_type_l1"]).to_string())
    return res
