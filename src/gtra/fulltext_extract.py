"""
Full-text extraction pilot: the same entity extraction as the abstract run (prompt v11, same keys, same
validator), but the LLM reads the title, abstract, keywords and the full METHODS and RESULTS sections (in reading
order), with no character limit and no cap on the number of items returned.
Comparing both answers paper by paper shows what full text adds, field by field.

    FT_VERSION, FT_PROMPT          prompt = v11 + a short note on how to use the full text
    full_text(sections)            Methods + Results text per work_id (sections in reading order), nothing cut
    prepare(sample, sections, documents, keywords)   adds full_text, abstract and keywords to the sample
    message_ft(batch)              TITLE / ABSTRACT / KEYWORDS / METHODS AND RESULTS per record, nothing cut
    validate_ft(o)                 the v11 validator without its item caps
    draw_sample(...)               stratified pilot sample (by parser and study design)
    compare(abs_answers, ft_answers, sample, resolver)   one row per paper x field: items in each answer, common,
                                         gained, lost, refined (names matched on their accepted name)
    summary(cmp)                   per field: share of papers gaining items, mean items before / after, overlap
    review_sheet(...)              Excel sheet for a human check of the gained items (are they correct?)
"""
from __future__ import annotations

import re

import pandas as pd

from . import entities as E
from . import screen_llm as G

# v6 (not run): v5 + species identified by sequencing ARE findings
# v5 (run 2026-12-06): diseases as written, background rules; over-excluded species identified by sequence identity
FT_NOTE_V6 = """

FULL TEXT. After the abstract, each record carries the full METHODS and RESULTS sections of the article, in reading
order. Read all of it and use it for every key: tick species identified (also those only in Methods or Results),
pathogens tested and detected, hosts sampled, every study country and sampling place (district, village, park,
farm), the exact sampling period, lab techniques, molecular targets, control tools and outcomes, and the factors
(drivers) the study tested. List every item; there is no maximum. Report only what THIS study did or found: skip
species, places or results that the text cites from other studies. The evidence span may come from any section.

Methods and Results also name organisms that are only LABORATORY TOOLS or COMPARISONS. Do NOT list these as
pathogens or other_organisms:
- cloning, expression or culture hosts and helper organisms (e.g. Escherichia coli DH5a / BL21, Pichia pastoris,
  Saccharomyces used for expression, M13 helper phage), plasmids and vectors;
- positive or negative control strains, quality-control or reference strains, and test organisms of an
  antimicrobial or toxicity assay (e.g. Staphylococcus aureus ATCC, Candida albicans, Micrococcus luteus), unless
  the study's question is about that organism;
- organisms used only to check a test's specificity (a panel of related species the assay must NOT detect);
- microbes injected into or fed to ticks or cells only to provoke or measure an immune response (e.g. Micrococcus
  luteus, E. coli, Candida albicans challenges), unless the study's question is about that microbe;
- reference sequences from GenBank shown in a phylogenetic tree, and closest BLAST matches, unless the study says
  it detected that organism in its own samples.
A species that THIS study identifies in its own samples by sequencing IS a finding and must be listed, even when the
text words it as a comparison: "our sequences were 100% identical to R. raoultii", "the predominant species
identified was R. africae (n = 15)", "R. helvetica sequences from two females" -> list R. raoultii, R. africae,
R. helvetica. Only the reference sequences themselves (accession numbers, strains from other studies) are left out.
List a pathogen only if this study looked for it or detected it in its own ticks, hosts, people or environment
(positive or negative result). A sentence of background ("R. rickettsii causes Rocky Mountain spotted fever",
"Hyalomma ticks are vectors of CCHF virus") is not a finding of this study. The same holds for tick species: a
species named only as background, as a comparison or as a cited record is not listed. A tick species goes in tick_mentions, never in pathogens.
Microbiome studies: list the taxa the study reports by name (genus or species) as other_organisms (or pathogens if
known pathogens); never list sequence or clone labels (e.g. "uncultured bacterium 7", "OTU 12", "clone A3").
Use 'other' (lab techniques, drivers, outcomes) only when no listed category fits; never 'other > other'.
Diseases: list only disease names WRITTEN in the text; do not derive one from a pathogen name (Babesia detected
does not mean "babesiosis" unless the text says so). Ticks: when the text only says "ticks", do not add an order or
family name (Ixodida, Ixodidae) as a tick mention.
"""
FT_PROMPT_V6 = E.ENTITY_PROMPT_V11 + FT_NOTE_V6

# v7: label, don't exclude. Every organism the text names gets a ROLE and a short QUOTE; the code decides which
# roles count as findings (INCLUDE_ROLES), and keeps the others in detail.excluded_organisms for audit.
FT_VERSION = "gtra-entities-ft-pilot-v8"            # v8 = v7 + specificity panels are lab_tool, not tested_negative
# v7 (regression 2026-12-06): 50/53 checks; specificity-panel species labelled as findings (case E06)
ROLES = ["detected", "tested_negative", "studied", "reference", "lab_tool", "background", "unclear"]
INCLUDE_ROLES = {"detected", "tested_negative", "studied", "unclear"}     # unclear is kept and flagged for review
ROLE_FIELDS = ("tick_mentions", "pathogens", "other_organisms")
FT_NOTE = """

FULL TEXT. After the abstract, each record carries the full METHODS and RESULTS sections of the article, in reading
order (with tables when available). Read all of it and use it for every key: tick species identified (also those
only in Methods or Results), pathogens tested and detected, hosts sampled, every study country and sampling place
(district, village, park, farm), the exact sampling period, lab techniques, molecular targets, control tools and
outcomes, and the factors (drivers) the study tested. List every item; there is no maximum. For places, periods
and the other keys, report only what THIS study did or found, not what it cites from other studies.

ORGANISMS: LABEL, DO NOT LEAVE OUT. In tick_mentions, pathogens and other_organisms, list EVERY organism the
Methods and Results name, and add to each item two keys:
- "role", one of:
  detected        found in THIS study's own ticks, hosts, people or environment (positive result), also when it is
                  identified by sequencing of the study's own samples, even if worded as a comparison ("our
                  sequences were 100% identical to R. raoultii" -> R. raoultii detected; "R. helvetica sequences
                  from two females" -> detected). For ticks: collected, identified or examined by this study.
  tested_negative this study looked for it in its own field, clinical or experimental samples and did not find it.
                  NOT for organisms of a specificity or cross-reactivity panel that a test did not amplify: those
                  are lab_tool.
  studied         the study works with it without a field detection: experimental infection, transmission or
                  vector-competence work, a lab colony, an antigen or vaccine source, a cell line's organism, a
                  model. For ticks: reared, treated, used in a bioassay or experiment.
  reference       only a reference: GenBank sequences or strains from other studies in a tree or alignment, the
                  closest BLAST match when the text does not say the study found that organism.
  lab_tool        only a laboratory tool: cloning or expression host (E. coli DH5a / BL21, Pichia), helper phage,
                  positive or negative control strain, quality-control strain, test organism of an antimicrobial
                  or toxicity assay, organism of a specificity panel the assay must NOT detect, microbe injected or
                  fed only to provoke an immune response (Micrococcus luteus, E. coli, Candida challenges).
  background      named only as general knowledge or as a result of other studies ("R. rickettsii causes Rocky
                  Mountain spotted fever", "Hyalomma ticks are vectors of CCHF virus", "X was reported in Y [12]").
  unclear         you cannot tell from the text.
  When the study's own question is about a control or challenge organism, its role is studied, not lab_tool.
- "quote": the shortest exact span of the text (<= 25 words, copied character for character, no "...") that names
  the organism and shows its role. If the abbreviation is used ("R. raoultii"), quote it as written.
One item per organism and role: the same species can appear twice if it has two roles (e.g. detected in ticks AND
used as a positive control). A tick species goes in tick_mentions, never in pathogens.
Microbiome studies: list the taxa the study reports by name (genus or species), with role detected; never list
sequence or clone labels (e.g. "uncultured bacterium 7", "OTU 12", "clone A3").
Use 'other' (lab techniques, drivers, outcomes) only when no listed category fits; never 'other > other'.
Diseases: list only disease names WRITTEN in the text; do not derive one from a pathogen name (Babesia detected
does not mean "babesiosis" unless the text says so). Ticks: when the text only says "ticks", do not add an order or
family name (Ixodida, Ixodidae) as a tick mention.
Before answering, check: every name, number and quote you return appears in the text; otherwise leave it out.
"""
FT_PROMPT = (E.ENTITY_PROMPT_V11
    .replace('- tick_mentions: every way the studied ticks are named: [{"as_written","en","level"}]',
             '- tick_mentions: every way the ticks are named: [{"as_written","en","level","role","quote"}]')
    .replace('- pathogens: microorganisms detected, studied or tested: [{"as_written","en"}]. Not biocontrol agents, not background.',
             '- pathogens: microorganisms named in Methods and Results: [{"as_written","en","role","quote"}], every role (see\n'
             '  ORGANISMS below). Not biocontrol agents.')
    .replace('- other_organisms: organisms studied that are NOT ticks, pathogens or vertebrate hosts: [{"as_written","en","kind"}]',
             '- other_organisms: organisms that are NOT ticks, pathogens or vertebrate hosts: [{"as_written","en","kind","role","quote"}]')
    + FT_NOTE)

# fields compared (keys of the validated v11 object)
FIELDS = ["tick_mentions", "pathogens", "hosts", "diseases", "other_organisms", "study_countries", "study_places",
          "study_regions", "study_period", "habitat", "control_tools", "actives", "molecular_targets",
          "lab_techniques", "methods", "molecules", "drivers", "study_design"]


SECTION_KINDS = ("methods", "results", "results_discussion", "case_report")   # case_report = the case itself


def full_text(sections: pd.DataFrame, kinds=SECTION_KINDS, objects: pd.DataFrame | None = None) -> pd.Series:
    """Methods + Results text per work_id: '## heading' + text for every section whose canonical label is in
    kinds, in reading order. Nothing is cut. Introduction, Discussion, back matter and the bibliography are not
    sent. objects (tables / figure captions) are added only if passed."""
    s = sections[sections["canonical"].isin(kinds)].sort_values(["work_id", "order"]).copy()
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
            block.append(f"METHODS AND RESULTS:\n{ft}")
        parts.append("\n".join(block))
    return "Extract from each record:\n\n" + "\n\n".join(parts)


def prepare(sample: pd.DataFrame, sections: pd.DataFrame, documents: pd.DataFrame | None = None,
            keywords: pd.DataFrame | None = None, objects: pd.DataFrame | None = None) -> pd.DataFrame:
    """Adds what message_ft sends, nothing cut:
    full_text  Methods + Results sections (full_text());
    abstract   enriched / OpenAlex abstract, else the article's own abstract (documents.abstract);
    kw_author  author keywords (PubMed / Europe PMC, notebook 07), else the article's own keywords."""
    S = sample.drop(columns=["full_text", "methods", "results", "back"], errors="ignore").copy()   # old capped blocks
    S = S.merge(full_text(sections, objects=objects), left_on="oa_id", right_index=True, how="left")
    S["full_text"] = S["full_text"].fillna("")
    if "abstract" not in S:
        S["abstract"] = ""
    S["abstract"] = S["abstract"].fillna("")
    if keywords is not None and "kw_author" in keywords:
        S = S.drop(columns=["kw_author"], errors="ignore").merge(keywords[["oa_id", "kw_author"]], on="oa_id", how="left")
    S["kw_author"] = S["kw_author"].fillna("") if "kw_author" in S else ""
    if documents is not None:
        d = documents.set_index("work_id")
        if "abstract" in d:
            fill = S["oa_id"].map(d["abstract"]).fillna("")
            S["abstract"] = S["abstract"].where(S["abstract"].str.len() >= 100, fill.where(fill.str.len() > 0, S["abstract"]))
        if "keywords" in d:
            k = S["oa_id"].map(d["keywords"]).fillna("").str.replace("|", "; ", regex=False)
            S["kw_author"] = S["kw_author"].where(S["kw_author"].ne(""), k)
    return S


_LABEL_RX = re.compile(r"^(uncultured|unidentified|unclassified)\b.*\d+$|\b(otu|asv|clone|isolate)\s*[a-z]?\d+\b|"
                       r"^(plastid|plasmid) clone$|^m13\w*$", re.I)


_INSTITUTION = re.compile(r"\b(department|university|universidad|universidade|faculty|institute|instituto|laborator|"
                          r"school of|college|hospital|ministry|centre for|center for)\b", re.I)
_TICK_GENUS = re.compile(r"^(ixodes|dermacentor|amblyomma|rhipicephalus|hyalomma|haemaphysalis|ornithodoros|argas|"
                         r"otobius|bothriocroton|carios|boophilus)\s+[a-z]+$", re.I)   # full genus + epithet only
# before 2026-12-06 the pattern also took "A. / R. / D. / H. / I. / O." abbreviations and "Ixodes ... virus" names,
# so A. marginale, R. africae, Rhipicephalus-associated viruses... were moved from pathogens to ticks; clean() repairs it
_OLD_TICK = re.compile(r"^(ixodes|dermacentor|amblyomma|rhipicephalus|hyalomma|haemaphysalis|ornithodoros|argas|"
                       r"otobius|bothriocroton|carios|boophilus|[idarho]\.)\s", re.I)


def clean(o: dict) -> dict:
    """Free clean-up of a full-text answer (also for cached answers): no institutions as places, no tick species
    among pathogens (moved to tick_mentions if missing there). Also puts back pathogens that the older pattern
    wrongly moved to ticks (abbreviated genera A. / R. / D. / H. / I. / O., virus names starting with a tick genus)."""
    if not o:
        return o
    o = dict(o)
    for f in ("study_places", "study_regions"):
        if isinstance(o.get(f), list):
            o[f] = [x for x in o[f] if not _INSTITUTION.search(G.S(x.get("as_written") if isinstance(x, dict) else x))]
    det0 = o.get("detail") or {}
    if isinstance(o.get("pathogens"), list) and isinstance(det0.get("pathogens"), list):   # repair the old bug
        have = set(o["pathogens"])                    # detail.pathogens holds only the kept (included) items
        back = [n for n in dict.fromkeys(G.S(d.get("en") or d.get("as_written")) for d in det0["pathogens"] if isinstance(d, dict))
                if n and n not in have and _OLD_TICK.match(n + " ") and not _TICK_GENUS.match(n)]
        if back:
            o["pathogens"] = o["pathogens"] + back
            det = dict(det0)
            bk = {b.lower() for b in back}
            det["tick_mentions"] = [t for t in det.get("tick_mentions") or [] if not (isinstance(t, dict)
                                    and G.S(t.get("as_written")).lower() in bk)]
            o["detail"] = det
            if isinstance(o.get("tick_taxa"), list):
                o["tick_taxa"] = [t for t in o["tick_taxa"] if G.S(t).lower() not in bk]
    if isinstance(o.get("pathogens"), list):
        ticks = [x for x in o["pathogens"] if _TICK_GENUS.match(G.S(x).strip())]
        o["pathogens"] = [x for x in o["pathogens"] if x not in ticks]
        if ticks:
            det = dict(o.get("detail") or {})
            have = {G.S(t.get("as_written")).lower() for t in det.get("tick_mentions") or [] if isinstance(t, dict)}
            det["tick_mentions"] = list(det.get("tick_mentions") or []) + [
                {"as_written": G.S(t), "level": "species"} for t in ticks if G.S(t).lower() not in have]
            o["detail"] = det
    return o


_ROLE_ALIASES = {"positive": "detected", "found": "detected", "identified": "detected", "collected": "detected",
                 "sequence_match": "detected", "negative": "tested_negative", "not_detected": "tested_negative",
                 "absent": "tested_negative", "control": "lab_tool", "tool": "lab_tool", "specificity": "lab_tool",
                 "cited": "background", "literature": "background", "experimental": "studied", "unknown": "unclear"}


_LAB_ORGANISM = re.compile(r"^(escherichia coli|e\.?\s?coli|micrococcus luteus|m\.\s?luteus|candida albicans|c\.\s?albicans|"
                           r"staphylococcus aureus|s\.\s?aureus|pichia pastoris|p\.\s?pastoris|komagataella|"
                           r"saccharomyces cerevisiae|bacillus subtilis|m13\w*|bl21\b|dh5)", re.I)
_PANEL = re.compile(r"specificit|cross[- ]?reactiv|exclusivity|non[- ]?target|panel of", re.I)


def _role(x) -> str:
    r = re.sub(r"[\s\-]+", "_", G.S(x).strip().lower())
    r = _ROLE_ALIASES.get(r, r)
    return r if r in ROLES else ("unclear" if r else "")


def split_roles(o: dict, include=INCLUDE_ROLES) -> tuple[dict, list[dict]]:
    """v7 answers label every organism with a role and a quote. Returns the answer with only the items whose role
    counts as a finding (include), and one row per organism item: field, as_written, en, role, quote, included.
    Items without a role (answers from v6 and earlier) are kept, with role 'unlabelled'."""
    if not isinstance(o, dict):
        return o, []
    o, rows = dict(o), []
    for f in ROLE_FIELDS:
        if not isinstance(o.get(f), list):
            continue
        keep = []
        for it in o[f]:
            d = it if isinstance(it, dict) else {"as_written": it}
            name = G.S(d.get("as_written") or d.get("en")).strip()
            if not name:
                continue
            role = _role(d.get("role"))
            if role in ("tested_negative", "detected", "unclear") and _PANEL.search(G.S(d.get("quote"))):
                role = "lab_tool"                    # a specificity / cross-reactivity panel, whatever the label
            inc = role in include or role == ""
            rows.append({"field": f, "as_written": name, "en": G.S(d.get("en")).strip(), "role": role or "unlabelled",
                         "quote": G.S(d.get("quote")).strip(), "included": inc})
            if inc:
                keep.append(it)
        o[f] = keep
    return o, rows


def validate_ft(o: dict) -> dict | None:
    """The v11 validator with no cap on the number of items (abstract runs keep their caps); sequence or clone
    labels ('uncultured bacterium 7', 'OTU 12') and 'other > other' drivers are dropped. v7: organisms whose role
    is not a finding (reference, lab_tool, background) are left out of the fields and kept, with every role and
    quote, in detail.organism_roles."""
    o, roles = split_roles(o)
    with E.uncapped():
        out = E.llm_validate_v11(o)
    if out is None:
        return None
    if roles:
        out.setdefault("detail", {})["organism_roles"] = roles
    for f in ("pathogens", "other_organisms"):
        if isinstance(out.get(f), list):
            out[f] = [x for x in out[f] if not _LABEL_RX.search(G.S(x).strip())]
        det = (out.get("detail") or {}).get(f)
        if isinstance(det, list):
            out["detail"][f] = [d for d in det if not _LABEL_RX.search(G.S(d.get("as_written") if isinstance(d, dict) else d))]
    if isinstance(out.get("drivers"), list):
        out["drivers"] = [d for d in out["drivers"] if G.S(d).replace(" ", "") != "other>other"]
    return clean(out)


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
    obj = obj or {}
    v = obj.get(field)
    if v is None:                                          # e.g. tick_mentions lives in obj["detail"]
        v = (obj.get("detail") or {}).get(field)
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


GROUP_WORDS = {"ixodida", "ixodidae", "argasidae", "nuttalliellidae", "acari", "ticks", "tick", "hard ticks",
               "soft ticks", "ixodoidea", "parasitiformes", "tick-borne"}
PATHOGEN_GROUP_WORDS = {"virus", "viruses", "bacteria", "protozoa", "tick-borne pathogens", "pathogens",
                        "tick-borne pathogen", "microorganisms", "piroplasms", "haemoparasites", "hemoparasites",
                        "virus species", "gram-negative bacteria", "bacterial endosymbionts"}
TAXON_FIELDS = {"tick_mentions": "tick_taxa", "pathogens": "pathogens", "other_organisms": "other_organisms"}
PLACE_FIELDS = ("study_places", "study_regions")       # a name moved from places to regions is not lost


def _raw(obj: dict, field: str) -> list[str]:
    obj = obj or {}
    v = obj.get(field)
    if v is None:
        v = (obj.get("detail") or {}).get(field)
    out = []
    for it in v if isinstance(v, (list, tuple)) else ([v] if v else []):
        if isinstance(it, dict):
            it = it.get("as_written") or it.get("en") or it.get("name") or ""
        if G.S(it).strip():
            out.append(G.S(it).strip())
    return out


def canonical(obj: dict, field: str, resolver=None) -> dict[str, str]:
    """{key: genus} for one answer and field. With a resolver (taxa_lexicon.Resolver), tick / pathogen / organism
    names become their accepted name: synonyms, abbreviations ("I. ricinus", resolved with the genera named in the
    same answer) and spelling variants match. genus = the item's genus ('' if unknown or genus-level)."""
    if resolver is None or field not in TAXON_FIELDS:
        return {k: "" for k in _items(obj, field)}
    names = _raw(obj, field)
    text, spans, pos = "", [], 0
    for n in names:
        spans.append((pos, pos + len(n)))
        text += n + "; "
        pos = len(text)
    try:
        ms = resolver.resolve(text, "")
    except Exception:
        ms = []
    out = {}
    for n, (a, b) in zip(names, spans):
        hit = [m for m in ms if a <= m["start"] < b and m.get("name")]
        if not hit:
            try:
                hit = [m for m in resolver.resolve_name(n) if m.get("name")]
            except Exception:
                hit = []
        if hit:
            for m in hit:
                key = _norm(m["name"])
                g = _norm(m.get("genus") or "")
                out[key] = g if g and g != key else ""
        else:
            out[_norm(n)] = ""
    return out


_PLACE_STOP = {"the", "of", "a", "an", "in", "and", "near", "on", "at", "province", "state", "region", "district",
               "county", "municipality", "department", "prefecture", "city", "area", "areas", "rj", "ms", "village",
               "north", "south", "east", "west", "northern", "southern", "eastern", "western", "central", "northeastern",
               "northwestern", "southeastern", "southwestern", "north-eastern", "north-western", "south-eastern",
               "south-western", "coastal", "upper", "lower", "outskirts", "urban", "rural"}


def _toks(x: str) -> set[str]:
    return {t for t in re.findall(r"[\w-]+", _norm(x)) if t not in _PLACE_STOP and len(t) > 1}


def _place_match(x: str, others: set[str]) -> bool:
    """'hokkaido japan' ~ 'hokkaido'; 'japan' ~ 'central japan'; 'municipality of seropedica rj' ~ 'seropedica'."""
    tx = _toks(x)
    return bool(tx) and any((ty := _toks(y)) and (tx <= ty or ty <= tx) for y in others)


def _country_names(obj: dict) -> set[str]:
    """Names (lower case words) of the study countries of an answer (ISO3 codes), for place matching."""
    out = set()
    for c in _items(obj, "study_countries"):
        try:
            import pycountry
            k = pycountry.countries.get(alpha_3=c.upper())
            if k:
                for n in {k.name, getattr(k, "common_name", k.name)}:
                    out |= _toks(n)
        except Exception:
            pass
    return out


def compare(abs_answers: dict, ft_answers: dict, sample: pd.DataFrame | None = None, resolver=None) -> pd.DataFrame:
    """One row per paper x field (only papers with both answers). Names are matched on their accepted name when a
    resolver is given. 'refined' = an abstract item named more precisely in the full text (abstract 'Borrelia',
    full text 'Borrelia burgdorferi'): not counted as lost. 'gained' items that only make an abstract item more
    precise are listed in 'refines'. Places: an item moved between study_places and study_regions is not lost."""
    rows = []
    meta = sample.set_index("oa_id") if sample is not None else None
    for w in sorted(set(abs_answers) & set(ft_answers)):
        A, B = abs_answers[w], ft_answers[w]
        pa = set().union(*(_items(A, f) for f in PLACE_FIELDS))
        pb = set().union(*(_items(B, f) for f in PLACE_FIELDS))
        for f in FIELDS:
            ca, cb = canonical(A, f, resolver), canonical(B, f, resolver)
            a, b = set(ca), set(cb)
            gained, lost = b - a, a - b
            refined = {x for x in lost if any(cb[y] == x for y in b)}            # genus -> species in full text
            if f == "tick_mentions" and b:                                       # "ticks" / Ixodidae -> species
                refined |= {x for x in lost if x in GROUP_WORDS}
            if f == "pathogens" and b:
                refined |= {x for x in lost if x in PATHOGEN_GROUP_WORDS}
            if f == "tick_mentions":                       # "Ixodida" for "ticks" adds no information
                gained = {y for y in gained if y not in GROUP_WORDS}
            refines = {y for y in gained if cb[y] and cb[y] in a}
            generalised = {x for x in lost if ca[x] and ca[x] in b}             # species -> its genus only
            lost = lost - refined
            if f in PLACE_FIELDS:                     # same place written differently, or a finer / coarser name
                countries_b = _country_names(B)
                lost = {x for x in lost if not (x in pb or _place_match(x, pb) or _toks(x) <= countries_b)}
                gained = {y for y in gained if y not in pa}
                refined = {x for x in (a - b) if x not in lost}
            rows.append({"oa_id": w, "field": f, "n_abstract": len(a), "n_fulltext": len(b),
                         "n_common": len(a & b), "gained": sorted(gained), "lost": sorted(lost),
                         "refined": sorted(refined), "refines": sorted(refines), "generalised": sorted(generalised),
                         "parser": G.S(meta["parser"].get(w, "")) if meta is not None and "parser" in meta else ""})
    df = pd.DataFrame(rows, columns=["oa_id", "field", "n_abstract", "n_fulltext", "n_common", "gained", "lost",
                                     "refined", "refines", "generalised", "parser"])
    for c in ("gained", "lost", "refined", "refines"):
        df[f"n_{c}"] = df[c].map(len)
    return df


def is_review(*answers: dict) -> bool:
    """True if any answer gives review_synthesis as a study design (main or secondary)."""
    for o in answers:
        o = o or {}
        if "review_synthesis" in [G.S(x) for x in (o.get("study_designs") or []) + (o.get("study_design") or [])]:
            return True
    return False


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
        "papers_refining": g.apply(lambda x: (x.get("n_refined", 0) > 0).mean(), include_groups=False).round(3),
        "overlap": g.apply(lambda x: (x.n_common.sum() / max(1, (x.n_abstract + x.n_fulltext - x.n_common).sum())),
                           include_groups=False).round(3),
    })
    return s.sort_values("papers_gaining", ascending=False) if not by else s


def _keep_answers(df: pd.DataFrame, path) -> pd.DataFrame:
    """Carry over the 'correct' / 'note' already typed in an earlier sheet (matched on paper, field, item).
    Answered items that are no longer a difference are kept at the end, marked, so no answer is lost."""
    try:
        old = pd.read_excel(path, sheet_name="review", dtype=str).fillna("")
    except Exception:
        return df
    if "correct" not in old:
        return df
    old = old[old["correct"].str.strip().ne("")]
    if old.empty:
        return df
    key = lambda d: list(zip(d["oa_id"].astype(str), d["field"].astype(str), d["item"].astype(str)))
    typed = {k: r for k, r in zip(key(old), old.to_dict("records"))}
    df = df.copy()
    for i, k in zip(df.index, key(df)):
        if k in typed:
            df.loc[i, "correct"] = typed[k].get("correct", "")
            df.loc[i, "note"] = typed[k].get("note", "")
    now = set(key(df))
    extra = old[[k not in now for k in key(old)]]
    if len(extra):
        extra = extra.assign(change=extra["change"].astype(str) + " (no longer a difference)")
        df = pd.concat([df, extra.reindex(columns=df.columns).fillna("")], ignore_index=True)
    return df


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
        ref = set(getattr(r, "refines", []) or [])
        for kind, items in (("gained", r.gained), ("lost", r.lost)):
            for it in items:
                kind_ = "gained (more precise name)" if kind == "gained" and it in ref else kind
                rows.append({"oa_id": r.oa_id, "title": G.S(t.loc[r.oa_id, "oa_title"]) if r.oa_id in t.index else "",
                             "study": ("yes" if bool(getattr(r, "study", True)) else "no (review)"),
                             "parser": r.parser, "field": r.field, "change": kind_, "item": it, "correct": "", "note": ""})
    df = pd.DataFrame(rows, columns=["oa_id", "title", "study", "parser", "field", "change", "item", "correct", "note"])
    df = _keep_answers(df, path)
    with pd.ExcelWriter(path) as xw:
        df.to_excel(xw, sheet_name="review", index=False)
        pd.DataFrame({"how to fill": [
            "correct: yes = this study really reports it (open the paper if needed); no = wrong (cited from other "
            "studies, wrong place, hallucinated); unsure.",
            "gained = found only with full text; lost = found from the abstract but not with full text (names compared "
            "on their accepted name; an abstract genus named as a species in the full text is not counted as lost)."]}
        ).to_excel(xw, sheet_name="instructions", index=False)
    return df


def _gnorm(x: str) -> str:
    import unicodedata
    x = unicodedata.normalize("NFKD", G.S(x)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", x).strip()


def grounding(cmp: pd.DataFrame, texts: dict[str, str], fields=("tick_mentions", "pathogens", "study_places",
              "study_period", "molecular_targets", "diseases", "other_organisms")) -> pd.DataFrame:
    """Share of the items GAINED with full text that are written in the text the model read (title, abstract,
    Methods + Results). Abbreviated genera count ("I. ricinus"); for periods, every year must be in the text.
    Low shares point to inferred or invented items; formatting differences explain part of the rest."""
    T = {w: _gnorm(t) for w, t in texts.items()}
    rows, ex = [], {}
    for f in fields:
        x = cmp[cmp.field == f]
        items = [(w, i) for w, g in zip(x.oa_id, x.gained) for i in g]
        ok = []
        for w, i in items:
            t, n = T.get(w, ""), _gnorm(i)
            hit = bool(n) and n in t
            if not hit and f in ("tick_mentions", "pathogens", "other_organisms") and len(n.split()) >= 2:
                a, *b = n.split()
                hit = f"{a[0]} {' '.join(b)}" in t
            if not hit and f == "study_places":            # "santa maria rio grande do sul": every word in the text
                ws = [x for x in n.split() if len(x) > 2]
                hit = bool(ws) and all(re.search(rf"\b{re.escape(x)}\b", t) for x in ws)
            if not hit and f == "study_period":
                ys = re.findall(r"\d{4}", n)
                hit = bool(ys) and all(y in t for y in ys)
            ok.append(hit)
        rows.append({"field": f, "items_gained": len(items), "in_text": sum(ok),
                     "share_in_text": round(sum(ok) / len(items), 3) if items else None})
        ex[f] = [i for (w, i), o in zip(items, ok) if not o][:15]
    out = pd.DataFrame(rows).set_index("field")
    out["not_in_text_examples"] = [ex[f] for f in out.index]
    return out


def roles_table(answers: dict) -> pd.DataFrame:
    """One row per organism item of v7 answers (detail.organism_roles): oa_id, field, as_written, role, quote,
    included. Answers without roles give no rows."""
    rows = [{"oa_id": w, **r} for w, o in answers.items() for r in ((o or {}).get("detail") or {}).get("organism_roles") or []]
    cols = ["oa_id", "field", "as_written", "en", "role", "quote", "included", "relabelled"]
    return pd.DataFrame(rows, columns=cols)


def _name_in(name: str, t: str) -> bool:
    n = _gnorm(name)
    if not n:
        return False
    if n in t:
        return True
    w = n.split()
    if len(w) >= 2 and f"{w[0][0]} {' '.join(w[1:])}" in t:       # "rickettsia raoultii" -> "r raoultii"
        return True
    return len(w) >= 2 and len(w[0]) <= 2 and bool(re.search(rf"\b{re.escape(w[-1])}\b", t))   # "R. raoultii" vs text


def quote_check(roles: pd.DataFrame, texts: dict[str, str]) -> pd.DataFrame:
    """Checks every v7 quote against the text the model read (title, abstract, Methods + Results), ignoring case,
    spaces and punctuation. Adds: quote_in_text (the quote is really in the text), name_in_quote (the organism is
    named in its quote), name_in_text (the organism is named anywhere in the text)."""
    T = {w: _gnorm(t) for w, t in texts.items()}
    r = roles.copy()
    q = r["quote"].map(_gnorm)
    r["quote_in_text"] = [bool(x) and x in T.get(w, "") for w, x in zip(r.oa_id, q)]
    r["name_in_quote"] = [_name_in(n, x) or _name_in(e, x) for n, e, x in zip(r.as_written, r.en, q)]
    r["name_in_text"] = [_name_in(n, T.get(w, "")) or _name_in(e, T.get(w, "")) for w, n, e in zip(r.oa_id, r.as_written, r.en)]
    return r


def role_summary(checked: pd.DataFrame) -> pd.DataFrame:
    """Per field x role: items, share included, share with a quote really in the text, share named in their quote."""
    if checked.empty:
        return pd.DataFrame()
    g = checked.groupby(["field", "role"])
    return pd.DataFrame({"items": g.size(), "papers": g["oa_id"].nunique(),
                         "quote_in_text": g["quote_in_text"].mean().round(3),
                         "name_in_quote": g["name_in_quote"].mean().round(3),
                         "name_in_text": g["name_in_text"].mean().round(3)})


def role_review_sheet(checked: pd.DataFrame, sample: pd.DataFrame, path, n_papers: int = 40, seed: int = 13) -> pd.DataFrame:
    """Excel sheet to check the v7 roles: for n_papers papers, every organism LEFT OUT (reference, lab_tool,
    background) and every 'unclear' one, with its quote. 'correct' = is the role right? Rerunning keeps answers."""
    x = checked[(~checked.included) | checked.role.eq("unclear")]
    ids = pd.Series(sorted(x.oa_id.unique()))
    ids = set(ids.sample(min(n_papers, len(ids)), random_state=seed)) if len(ids) else set()
    t = sample.set_index("oa_id")
    df = x[x.oa_id.isin(ids)].assign(
        title=lambda d: d.oa_id.map(lambda w: G.S(t.loc[w, "oa_title"]) if w in t.index else ""),
        item=lambda d: d.as_written, change=lambda d: "role " + d.role, correct="", note="")
    df = df[["oa_id", "title", "field", "change", "item", "quote", "quote_in_text", "correct", "note"]].sort_values(["oa_id", "field"])
    df = _keep_answers(df.reset_index(drop=True), path)
    with pd.ExcelWriter(path) as xw:
        df.to_excel(xw, sheet_name="review", index=False)
        pd.DataFrame({"how to fill": [
            "Each row is an organism the model named but labelled as NOT a finding of this study (reference, "
            "lab_tool, background) or as unclear. correct: yes = the role is right (it is not a finding / really "
            "unclear); no = it IS a finding of this study (should be kept), or the role is wrong; unsure."]}
        ).to_excel(xw, sheet_name="instructions", index=False)
    return df


def _sentence_of(quote: str, text: str) -> str:
    """The sentence(s) of text that contain the quote (matched on normalised words), or ''."""
    q = _gnorm(quote).split()
    if not q:
        return ""
    head = " ".join(q[:6])
    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+", G.S(text)):
        if head in _gnorm(sent):
            return sent
    return ""


def reapply_roles(answers: dict, texts: dict[str, str], include=INCLUDE_ROLES) -> dict:
    """Second look at the roles with the text (no LLM): an item labelled tested_negative or unclear whose quote sits
    in a sentence about specificity, cross-reactivity or a panel is relabelled lab_tool and taken out of the
    fields (the model often quotes only "... and H. canis; none was amplified"). Also re-decides inclusion when
    INCLUDE_ROLES changes. Returns new answers; organism_roles keeps every item with its final role."""
    out = {}
    for w, o in answers.items():
        roles = ((o or {}).get("detail") or {}).get("organism_roles")
        if not roles:
            out[w] = o
            continue
        o = {**o, "detail": dict(o["detail"])}
        new, drop = [], {f: set() for f in ROLE_FIELDS}
        for r in roles:
            r = dict(r)
            if r["role"] in ("tested_negative", "unclear") and _PANEL.search(_sentence_of(r["quote"], texts.get(w, ""))):
                r["role"], r["relabelled"] = "lab_tool", "specificity sentence"
            title = G.S(texts.get(w, "")).split("\n", 1)[0].lower()
            if r["role"] in ("studied", "unclear", "tested_negative") and _LAB_ORGANISM.match(r["as_written"].strip()) \
                    and r["as_written"].split()[-1].lower().strip(".") not in title:
                r["role"], r["relabelled"] = "lab_tool", "classic lab organism not named in the title"
            r["included"] = r["role"] in include or r["role"] == "unlabelled"
            new.append(r)
        kept = {f: {_gnorm(x) for r in new if r["included"] and r["field"] == f for x in (r["as_written"], r["en"]) if x}
                for f in ROLE_FIELDS}
        for r in new:
            if not r["included"]:
                drop[r["field"]] |= {_gnorm(x) for x in (r["as_written"], r["en"]) if x and _gnorm(x) not in kept[r["field"]]}
        o["detail"]["organism_roles"] = new
        for f in ROLE_FIELDS:
            if not drop[f]:
                continue
            gone = lambda x: _gnorm(x.get("as_written") if isinstance(x, dict) else x) in drop[f] or \
                (isinstance(x, dict) and _gnorm(x.get("en")) in drop[f])
            for k in ([f, "tick_taxa"] if f == "tick_mentions" else [f]):
                if isinstance(o.get(k), list):
                    o[k] = [x for x in o[k] if not gone(x)]
            if isinstance(o["detail"].get(f), list):
                o["detail"][f] = [x for x in o["detail"][f] if not gone(x)]
        out[w] = o
    return out


def union_pathogens(answers: dict, cross: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Adds to each paper's entity answer the pathogens that only the facts answer has (field prevalence records,
    fulltext_facts.cross_check): the union used in the final tables. Generic words ('pathogens', 'protozoa') are not
    added. Returns the new answers and the list of added items (oa_id, pathogen, records), kept as provenance."""
    gen = re.compile(r"^(tick-?borne )?(pathogens?|protozoa|bacteria|viruses?|microorganisms?|agents?)$", re.I)
    add = cross[~cross.pathogen_in_prevalence.str.strip().str.match(gen)] if len(cross) else cross
    out = dict(answers)
    for w, g in add.groupby("oa_id") if len(add) else []:
        o = dict(out.get(w) or {})
        names = [n for n in g.pathogen_in_prevalence if n not in (o.get("pathogens") or [])]
        if not names:
            continue
        o["pathogens"] = list(o.get("pathogens") or []) + names
        det = dict(o.get("detail") or {})
        det["pathogens"] = list(det.get("pathogens") or []) + [{"as_written": n, "en": n} for n in names]
        det["organism_roles"] = list(det.get("organism_roles") or []) + [
            {"field": "pathogens", "as_written": n, "en": n, "role": "detected", "quote": "", "included": True,
             "relabelled": "added from the facts answer (field prevalence)"} for n in names]
        o["detail"] = det
        out[w] = o
    return out, add.reset_index(drop=True)


def roles_release(answers: dict, public: bool = True) -> pd.DataFrame:
    """organism_roles of every paper as a table for the release; public = without the quotes from the papers."""
    r = roles_table(answers)
    return r.drop(columns=["quote"]) if public else r
