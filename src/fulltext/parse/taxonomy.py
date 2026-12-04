"""
Canonical section types shared by every parser, so any science-of-science project gets the same labels.

    front   title, abstract, keywords, highlights
    body    introduction, methods, results, results_discussion, discussion, conclusion,
            limitations, case_report, other
    back    acknowledgements, funding, conflicts, author_contrib, data_availability, code_availability,
            ethics, consent, abbreviations, supplementary, appendix, references
    extras  table, figure (captions and table text, kept in their own table)

classify(heading)      multilingual heading -> canonical type (EN, FR, ES, PT, IT, DE, RU, ZH, plus common
                       variants); None when the heading is a topic title like "2.3 Tick collection"
from_jats(sec_type)    JATS @sec-type / @fn-type -> canonical type
propagate(sections)    a subsection with a topic title inherits its parent's type
                       ("2.3 Tick collection" under "2. Materials and methods" -> methods)
"""
from __future__ import annotations

import re

from ..util import S, strip_accents

FRONT = ["title", "abstract", "keywords", "highlights"]
BODY = ["introduction", "methods", "results", "results_discussion", "discussion", "conclusion",
        "limitations", "case_report", "other"]
BACK = ["acknowledgements", "funding", "conflicts", "author_contrib", "data_availability",
        "code_availability", "ethics", "consent", "abbreviations", "supplementary", "appendix", "references"]
CANONICAL = FRONT + BODY + BACK

_NUM = r"^\s*(?:[ivxlc]+[\.\)]|[a-h][\.\)]|\d+(?:\.\d+)*[\.\)]?)?\s*"

# order matters: specific before generic (results_discussion before results / discussion)
_RULES = [
    ("abstract", r"(abstract|summary|resume|resumen|resumo|riassunto|zusammenfassung|synopsis|аннотация|резюме|реферат|摘要)"),
    ("keywords", r"(key ?words?|mots[- ]cles?|palabras clave|palavras[- ]chave|parole chiave|schlusselworter|ключевые слова|关键词)"),
    ("highlights", r"(highlights|key points|research highlights|significance( statement)?|author summary|"
                   r"plain language summary|graphical abstract)"),
    ("data_availability", r"(data (and (code|materials?|software) )?availability( statement)?|availability of "
                          r"(data|supporting data)( and materials?)?|data (access|sharing)( statement)?|"
                          r"data accessibility|disponibilite des donnees|disponibilidad de (los )?datos|"
                          r"disponibilidade (dos|de) dados|accession numbers?)"),
    ("code_availability", r"(code availability|software availability|code and software)"),
    ("ethics", r"(ethic(s|al)( (statement|approval|considerations?|declarations?|clearance))?|"
               r"institutional review board( statement)?|irb (statement|approval)|animal (ethics|welfare)|"
               r"compliance with ethical standards|ethique|aspectos eticos|"
               r"consideracoes eticas|consideraciones eticas|этическ\w* (одобрение|аспекты|заявление))"),
    ("consent", r"(consent (to participate|for publication)|informed consent( statement)?|patient consent)"),
    ("funding", r"(funding( (statement|information|sources?|details))?|financial (support|disclosure)|grant support|"
                r"financement|financiacion|financiamiento|financiamento|fundings?|sources? of funding|"
                r"funding sources? and (the )?role of the funders?|финансирование|источники? финансирования|基金项目|资助)"),
    ("conflicts", r"(conflicts? of interests?( statement)?|competing (financial )?interests?|declaration of "
                  r"(competing )?interests?|disclosures?( statement)?|conflits? d.interets?|conflicto de intereses|"
                  r"conflito de interesses?|конфликт интересов|利益冲突)"),
    ("author_contrib", r"(authors?.? ?contributions?|credit authorship( contribution statement)?|"
                       r"contributions? des auteurs|contribucion de (los )?autores|contribuicoes? dos autores|"
                       r"author statement|вклад авторов)"),
    ("acknowledgements", r"(acknowledge?ments?|remerciements|agradecimientos|agradecimentos|danksagung|"
                         r"ringraziamenti|благодарности?|致谢)"),
    ("abbreviations", r"(abbreviations?|list of abbreviations|nomenclature|glossary)"),
    ("supplementary", r"(supplementary( (materials?|information|data|files?))?|supporting information|"
                      r"additional files?|electronic supplementary material|appendix [a-z0-9]? ?supplementary)"),
    ("appendix", r"(appendix( [a-z0-9]+)?|appendices|annex(es)?|annexe)"),
    ("references", r"(references?( cited)?|bibliography|literature cited|works cited|cited literature|"
                   r"referencias( bibliograficas)?|references bibliographiques|bibliografia|literatur(verzeichnis)?|"
                   r"riferimenti|литература|список литературы|список источников|参考文献)"),
    ("results_discussion", r"((results?|findings) (and|&) discussion|resultats et discussion|"
                           r"resultados y discusion|resultados e discussao|risultati e discussione|результаты и обсуждение|результаты и их обсуждение|结果与讨论|结果和讨论)"),
    ("case_report", r"(case (report|presentation|description|history)|clinical (case|presentation)|"
                    r"presentation of (the )?case|cas clinique|reporte de caso|relato de caso)"),
    ("introduction", r"(introduction|background|introduccion|introducao|einleitung|einfuhrung|hintergrund|"
                     r"introduzione|rationale|context and objectives|введение|предисловие|引言|前言|背景)"),
    ("methods", r"((materials?|patients?|subjects?)( and| &) methods?|methods?|methodology|experimental( section|"
                r" procedures?| design| methods?)?|study (design|area|site|population)|research design|"
                r"statistical (analysis|methods)|data (sources?|collection)( and methods?)?|"
                r"methodes?|materiel(s)? et methodes?|materiales y metodos|metodos?|metodologia|"
                r"material(es)? e metodos?|methoden|methodik|metodi|materiali e metodi|материалы? и методы( исследования)?|методы( исследования)?|методика( исследования)?|материал и методика|材料与方法|材料和方法|方法)"),
    ("results", r"(results?|findings|main results|resultats?|resultados?|ergebnisse|risultati|результаты( исследования| и их обсуждение)?|结果)"),
    ("discussion", r"(discussion|general discussion|interpretation|discusion|discussao|diskussion|discussione|обсуждение( результатов)?|讨论)"),
    ("limitations", r"(limitations?( of (the|this) study)?|study limitations|strengths and limitations|"
                    r"limitaciones|limitacoes)"),
    ("conclusion", r"(conclusions?( and (recommendations?|perspectives?|future (work|directions)))?|concluding remarks|"
                   r"summary and conclusions?|final (remarks|considerations)|perspectives?|recommendations?|"
                   r"conclusiones?|conclusao|conclusoes|consideracoes finais|schlussfolgerung(en)?|conclusioni|implications|заключение|выводы?|结论|小结)"),
]
# back-matter headings often carry extra words ("Ethical approval and consent to participate",
# "Funding sources and role of the funder"): for these, the opening words are enough
_LENIENT = {"data_availability", "code_availability", "ethics", "consent", "conflicts", "author_contrib",
            "supplementary", "case_report"}
_COMPILED = [(lab, re.compile(_NUM + rx + (r"\b[^.]{0,70}$" if lab in _LENIENT else r"\s*[:\.\-]?\s*$"), re.I))
             for lab, rx in _RULES]

JATS_SEC_TYPE = {
    "intro": "introduction", "introduction": "introduction", "background": "introduction",
    "methods": "methods", "materials|methods": "methods", "materials": "methods", "subjects": "methods",
    "results": "results", "discussion": "discussion", "results|discussion": "results_discussion",
    "conclusions": "conclusion", "conclusion": "conclusion", "cases": "case_report", "case-report": "case_report",
    "data-availability": "data_availability", "data-availability-statement": "data_availability",
    "ethics-statement": "ethics", "ethics": "ethics", "supplementary-material": "supplementary",
    "display-objects": "other", "COI-statement": "conflicts", "coi-statement": "conflicts",
    "author-contributions": "author_contrib", "funding-information": "funding", "funding": "funding",
    "abbreviations": "abbreviations", "acknowledgments": "acknowledgements", "acknowledgements": "acknowledgements",
    "limitations": "limitations",
}
JATS_FN_TYPE = {"conflict": "conflicts", "coi-statement": "conflicts", "financial-disclosure": "funding",
                "supported-by": "funding", "con": "author_contrib", "author-contributions": "author_contrib",
                "data-availability": "data_availability", "ethics-statement": "ethics", "abbr": "abbreviations"}


def clean_heading(h: str) -> str:
    h = strip_accents(S(h)).lower()
    h = re.sub(r"[‐-―]", "-", h)
    return re.sub(r"\s+", " ", h).strip()


def classify(heading: str) -> str | None:
    h = clean_heading(heading)
    if not h or len(h) > 120:
        return None
    for lab, rx in _COMPILED:
        if rx.match(h):
            return lab
    return None


def classify_prefix(line: str) -> str | None:
    """For plain text: a back-matter statement written inline ("Funding: This work was ...")."""
    h = clean_heading(line[:160])
    for lab in ("data_availability", "code_availability", "ethics", "consent", "funding", "conflicts",
                "author_contrib", "acknowledgements", "abbreviations"):
        rx = dict(_RULES)[lab]
        if re.match(_NUM + rx + r"\s*[:\.]\s+\S", h, re.I):
            return lab
    return None


def from_jats(sec_type: str) -> str | None:
    st = S(sec_type).strip()
    return JATS_SEC_TYPE.get(st) or JATS_SEC_TYPE.get(st.lower())


def propagate(sections: list[dict]) -> list[dict]:
    """sections in reading order with 'level' (1 = top) and 'canonical' (None when unknown).
    Unknown subsections take the type of the nearest known ancestor; unknown top-level sections after
    the introduction and before the references stay 'other' (topic chapters of reviews, for example)."""
    stack: list[tuple[int, str]] = []
    for s in sections:
        lvl = int(s.get("level") or 1)
        while stack and stack[-1][0] >= lvl:
            stack.pop()
        if not s.get("canonical"):
            parent = next((c for l, c in reversed(stack) if c), None)
            s["canonical"] = parent or "other"
            s["inherited"] = bool(parent)
        else:
            s["inherited"] = False
        stack.append((lvl, s["canonical"]))
    return sections


def heading_level(heading: str) -> int | None:
    """Level from numbering: '2' -> 1, '2.3' -> 2, '2.3.1' -> 3; None without numbering."""
    m = re.match(r"^\s*(\d+(?:\.\d+)*)[\.\)]?\s+\S", S(heading))
    return m.group(1).count(".") + 1 if m else None
