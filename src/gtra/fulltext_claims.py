"""
"First report" and new-taxon claims from the full text: first record of a tick or pathogen in a place, first
detection of a pathogen in a tick species, new host records, new species / genotypes, invasive or established
populations, first human cases, first studies of their kind. These are the early-warning signals of surveillance and
the raw material for tracking range expansion over time.

Cheap by design: the claims are almost always stated in one sentence with a fixed wording ("first record", "for the
first time", "sp. nov.", "novel genotype", "invasive"). A rule-based finder keeps only those sentences (title,
abstract, Introduction, Results, Discussion, Conclusion), and the LLM reads the sentences, not the whole paper, five
papers per call. Papers without a candidate sentence cost nothing.

    CLAIM_SECTIONS                     section kinds read (canonical labels of the full-text store)
    claim_text(sections)               '## <kind>' + text per work_id, for the sections above
    snippets(title, abstract, text)    numbered candidate sentences with their section ([ABSTRACT], [DISCUSSION] ...)
    snippets_from_store(path, ids)     the same, streamed from sections.parquet (full run: no big text in memory)
    CLAIMS_PROMPT, message_claims, validate_claims, CLAIMS_VERSION
    table(answers, sample)             one row per claim (+ paper year)
    checks(t, texts)                   evidence in the text, organism in the evidence, citation marker, hedging
    earlier_in_corpus(t, occ, prev, years, mentions)
                                       for "first record" claims: earlier papers of the corpus that already report the
                                       same tick (occurrences) or pathogen (positive field prevalence) in that country,
                                       or (weaker) name both in their abstract
    public(t)                          no text from the papers (evidence dropped, section kept)
    summary(t), review_sheet(t, path, n_papers)
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from . import screen_llm as G
from . import fulltext_facts as X

CLAIMS_VERSION = "gtra-claims-ft-pilot-v2"            # v2 = v1 + names instead of pronouns, "with" and
                                                      #      "qualifier" on first records
CLAIM_SECTIONS = ("introduction", "methods", "results", "results_discussion", "discussion", "conclusion", "case_report")

TYPES = ["first_record", "first_in_tick", "new_host", "new_taxon", "invasive", "first_human_case", "first_study",
         "other_first"]
KINDS = ["tick", "pathogen", "host", "other"]
SCOPES = ["world", "continent", "country", "region", "locality", "not_stated"]

_NOUNS = (r"records?|reports?|detections?|descriptions?|evidence|findings?|identifications?|isolations?|occurrences?|"
          r"documentations?|confirmations?|cases?|molecular (?:evidence|detection|characteri[sz]ation)|"
          r"observations?|collections?|studies|study|surveys?|investigations?|screenings?|assessments?|analys[ie]s|"
          r"attempts?|(?:reported|recorded|detected|described|found|identified|isolated|documented|observed|noted)")
CUE = re.compile(
    r"\bfirst\s+(?:[\w-]+\s+){0,3}?(?:" + _NOUNS + r")\b|\bfor the first time\b|"
    r"\bnew (?:host|locality|geographic(?:al)?|distribution(?:al)?|country|state|provincial|regional|national|"
    r"records?|species|subspecies|genus|genotypes?|variants?|strains?|tick|pathogen|virus|lineages?)\b|"
    r"\bsp(?:ec)?\.\s?nov\b|\bn\.\s?sp\.|\bgen\.\s?nov\b|\bnov\.\s?sp\b|"
    r"\bnovel (?:[\w-]+\s+){0,2}?(?:species|virus(?:es)?|genotypes?|strains?|variants?|bacteri\w+|rickettsia\w*|"
    r"borrelia\w*|ehrlichia\w*|anaplasma\w*|babesia\w*|theileria\w*|pathogens?|lineages?|clades?|agents?|"
    r"genospecies|sequences?)\b|"
    r"\binvasive\b|\bintroduc(?:ed|tion)\b(?: [\w.-]+){0,4}? (?:into|to|in) (?:the )?(?-i:[A-Z])|\bnewly (?:recorded|reported|detected|established|"
    r"introduced|described|identified|found)\b|\brange expan\w+|\bexpan(?:ded|ding|sion of) (?:its|their) (?:range|"
    r"distribution)\b|\b(?:not|never) (?:been )?previously (?:reported|recorded|known|described|detected|found)\b|"
    r"\bpreviously (?:unreported|unknown|undescribed|unrecorded|undetected)\b|\bestablish(?:ed|ment of) "
    r"(?:a |an |the )?(?:breeding |stable )?populations?\b|\bha(?:s|ve) not been (?:reported|recorded|detected|found|"
    r"described) (?:before|previously|in|from)\b|\bpor primera vez\b|\bpela primeira vez\b|"
    r"\bpour la premi[eè]re fois\b|\bprimer(?:a|o)? (?:registro|reporte|detecci[oó]n|hallazgo|caso)\b|"
    r"\bprimeir[oa] (?:registro|relato|detec[cç][aã]o|caso|ocorr[eê]ncia)\b|"
    r"\bpremi(?:er|[eè]re) (?:signalement|d[ée]tection|mention|cas|description)\b|\bвпервые\b", re.I)
_NOISE = re.compile(r"\bfirst (?:author|day|week|month|year|time point|visit|sampling|collection (?:day|period|site)|"
                    r"round|step|stage|instar|nymphal stage|feeding|generation)\b|\binvasive (?:procedure|method|"
                    r"sampling|technique)s?\b|\bnon-?invasive\b", re.I)
_SECTION = [("abstract", r"abstract|summary|resumo|resumen|r[ée]sum[ée]"), ("introduction", r"intro|background"),
            ("methods", r"method|material|study (?:area|site|design)"), ("results", r"result|finding|case"),
            ("discussion", r"discuss"), ("conclusion", r"conclu|remarks|perspective")]
MAX_SNIPPETS, MAX_CHARS = 15, 450


def _label(heading: str) -> str:
    h = G.S(heading).lower()
    return next((k for k, rx in _SECTION if re.search(rx, h)), "other")


def _sentences(text: str) -> list[str]:
    t = re.sub(r"\s+", " ", G.S(text)).strip()
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ɏЀ-ӿ(\[])", t) if s.strip()]


def claim_text(sections: pd.DataFrame, kinds=CLAIM_SECTIONS) -> pd.Series:
    """'## <canonical kind>' + text per work_id (reading order), for the sections claims are made in."""
    s = sections[sections["canonical"].isin(kinds)].sort_values(["work_id", "order"]).copy()
    s["block"] = "## " + s["canonical"].astype(str) + "\n" + s["text"].fillna("").astype(str)
    return s.groupby("work_id")["block"].agg("\n\n".join).rename("claim_text")


_PRIORITY = {"title": 0, "abstract": 1, "results": 2, "conclusion": 3, "discussion": 4, "case_report": 2,
             "introduction": 6, "methods": 7, "other": 8}


def snippets(title: str, abstract: str, text: str, k: int = MAX_SNIPPETS) -> str:
    """Candidate sentences, numbered, with their section: '[ABSTRACT] To our knowledge, this is the first record of
    ...'. The title is always given when it carries a cue. Empty string when nothing matches."""
    found = []
    if CUE.search(G.S(title)) and not _NOISE.fullmatch(G.S(title)):
        found.append(("title", G.S(title).strip()))
    blocks, cur = [("abstract", G.S(abstract))], "other"
    for part in re.split(r"(?m)^##+\s*", G.S(text)):
        if part.strip():
            head, _, body = part.partition("\n")
            lab = _label(head) if body else "other"
            cur = lab if lab != "other" else cur          # a sub-heading ("2.1 Study area") keeps its section
            blocks.append((cur, body or head))
    for sec, body in blocks:
        for s in _sentences(body):
            if not CUE.search(s):
                continue
            if _NOISE.search(s) and not CUE.search(_NOISE.sub(" ", s)):
                continue
            found.append((sec, s[:MAX_CHARS] + ("..." if len(s) > MAX_CHARS else "")))
    seen, out = set(), []
    for sec, s in sorted(found, key=lambda x: _PRIORITY.get(x[0], 8)):
        key = re.sub(r"\W+", "", s.lower())[:160]
        if key not in seen:
            seen.add(key)
            out.append((sec, s))
    return "\n".join(f"- [{sec.upper()}] {s}" for sec, s in out[:k])


def snippets_from_store(path, ids, abstracts: dict | None = None, titles: dict | None = None,
                        batch_rows: int = 200_000) -> dict[str, str]:
    """{work_id: snippets} streamed from sections.parquet (only the claim sections of the given papers)."""
    import pyarrow.dataset as ds
    ids = set(ids)
    d = ds.dataset(str(path))
    flt = ds.field("canonical").isin(list(CLAIM_SECTIONS)) & ds.field("work_id").isin(list(ids))
    parts: dict[str, list] = {}
    for b in d.to_batches(columns=["work_id", "order", "canonical", "text"], filter=flt, batch_size=batch_rows):
        t = b.to_pandas()
        for w, o, c, x in t.itertuples(index=False):
            if CUE.search(G.S(x)):                     # sections without a cue are not kept
                parts.setdefault(w, []).append((o, c, x))
    abstracts, titles = abstracts or {}, titles or {}
    out = {}
    for w in ids:
        body = "\n\n".join(f"## {c}\n{x}" for o, c, x in sorted(parts.get(w, []), key=lambda z: z[0]))
        s = snippets(titles.get(w, ""), abstracts.get(w, ""), body)
        if s:
            out[w] = s
    return out


CLAIMS_PROMPT = f"""You read candidate sentences from tick research papers and extract claims of NOVELTY for a
global atlas used for tick and tick-borne disease surveillance. Each record has TITLE and numbered SENTENCES, each
with its section in brackets. The sentences were selected by keywords ("first", "new", "novel", "invasive" ...),
so many of them claim nothing: ignore those.

Return ONLY a JSON array, one object per record, same order: {{"i": record number, "claims": [...]}}. claims = []
when the record makes no claim. Each claim is an object with keys:
- "type", one of:
  first_record      a tick or pathogen reported for the first time in a place (country, region, locality, continent)
  first_in_tick     a pathogen detected for the first time in a tick species or genus
  new_host          first record of a tick on a host species, or of a pathogen in a host species
  new_taxon         a new species / subspecies / genus formally described (sp. nov.), or a novel virus, genotype,
                    strain, variant, lineage or genospecies named or reported
  invasive          an invasive or introduced tick or pathogen, an established population, or a range expansion
  first_human_case  first (autochthonous) human case of a tick-borne disease in a place
  first_study       the first study / survey / method of its kind (in a place, host or tick) WITHOUT a new organism
  other_first       any other first about ticks or tick-borne pathogens
- "organism": the organism that is new, AS WRITTEN (the tick, the pathogen, the new species name; for
  first_human_case the disease or pathogen; for first_study what was studied, e.g. "tick-borne pathogens").
  Never a pronoun or a generic word ("it", "this tick", "the virus", "the disease", "ticks"): give the name the
  other sentences or the title use for it; if no sentence names it, leave the claim out.
- "organism_kind": one of {KINDS}.
- "with": the second organism AS WRITTEN or "": the tick in which a pathogen was found (first_in_tick), the host
  (new_host), the tick in which a novel pathogen was found (new_taxon). Also for first_record when the claim is
  limited to a tick or host: "the first report of R. africae in Uganda in Rh. appendiculatus" -> with
  "Rh. appendiculatus" (it is NOT the first R. africae in Uganda).
- "qualifier": other words that limit the claim, AS WRITTEN, or "": e.g. "questing", "established population",
  "autochthonous", "in humans", "adults", "in urban areas", "molecular evidence".
- "place": the place the claim is about AS WRITTEN, or ""; "country": ISO 3166 alpha-3 of that place, or "".
- "scope": one of {SCOPES} (world = first ever / new to science).
- "own": true when THIS study reports it as its own finding ("we report", "this is the first", "here we describe");
  false when the sentence reports an EARLIER study's first ("X was first reported in Turkey in 2002 [12]",
  "since its first detection in 2013").
- "hedged": true when qualified ("to our knowledge", "to the best of our knowledge", "probably", "may be the first").
- "section": the bracketed section of the sentence, lower case.
- "evidence": the sentence, shortened to at most 30 words, copied as written.
Rules: only claims about ticks, tick-borne pathogens or their hosts. Not claims: "first author", "first day",
"first sampling", "first instar", "invasive procedures", "new primers", "new method" (a new method is first_study only
when the paper says it is the first of its kind). One claim per organism x place x type: merge repeats, keep the
clearest sentence (abstract or results first). A claim needs a sentence: never infer one from the title alone unless
the title states it ("First record of ...")."""


def message_claims(batch: list[dict]) -> str:
    parts = []
    for i, r in enumerate(batch, 1):
        s = G.S(r.get("snippets")) or snippets(r.get("oa_title"), r.get("abstract"), r.get("full_text"))
        parts.append(f"{i}. TITLE: {G.S(r.get('oa_title'))}\nSENTENCES:\n{s or '- (none)'}")
    return "Extract the novelty claims of each record:\n\n" + "\n\n".join(parts)


def _country(x) -> str:
    """ISO3 as given, else the country name looked up (pycountry, when installed)."""
    v = X._iso3(x)
    if v or not G.S(x).strip():
        return v
    try:
        import pycountry
        return pycountry.countries.lookup(G.S(x).strip()).alpha_3
    except Exception:
        return ""


def _bool(x) -> bool:
    return x if isinstance(x, bool) else G.S(x).strip().lower() == "true"


_HEDGE = re.compile(r"\bto (?:the best of )?our knowledge\b|\bmay (?:be|represent|constitute) the first\b|"
                    r"\bprobably\b|\blikely (?:the|to be the) first\b|\bpossibly\b|\bseems to be\b", re.I)


def validate_claims(o: dict) -> dict | None:
    if not isinstance(o, dict):
        return None
    out = []
    for c in X._list(o.get("claims")):
        if not isinstance(c, dict) or not G.S(c.get("organism")).strip():
            continue
        ev = G.S(c.get("evidence")).strip()
        out.append({"type": X._enum(c.get("type"), TYPES, "other_first"),
                    "organism": G.S(c.get("organism")).strip(),
                    "organism_kind": X._enum(c.get("organism_kind"), KINDS, "other"),
                    "with": G.S(c.get("with")).strip(), "qualifier": G.S(c.get("qualifier")).strip(),
                    "place": G.S(c.get("place")).strip(),
                    "country": _country(c.get("country")), "scope": X._enum(c.get("scope"), SCOPES, "not_stated"),
                    "own": _bool(c.get("own")), "hedged": _bool(c.get("hedged")) or bool(_HEDGE.search(ev)),
                    "section": G.S(c.get("section")).strip().lower().strip("[]"), "evidence": ev})
    return {"claims": out}


# ---------------------------------------------------------------- tables and checks
COLS = ["oa_id", "n", "type", "organism", "organism_kind", "with", "qualifier", "place", "country", "scope", "own", "hedged",
        "section", "evidence"]


# qualifier categories, whatever the language the paper is written in (the qualifier stays as written)
QUALIFIER_CATEGORIES = [
    ("questing", r"questing|host[- ]seeking|vegetation|flagg|dragg|free[- ]living|en busca|na vegetação|sur la végétation|"
                 r"растительност|флаг|游离"),
    ("established_population", r"establish|populations?\b|breeding|reproduc|coloni[sz]|estableci|estabelecid|популяц|定殖|种群"),
    ("novel_taxon", r"novel (viral |virus )?species|new species|novel (virus|genus|taxon|genotype|species)|undescribed|"
                    r"\bnovel\b|distinct species|\bn\. ?sp\b|\bnov\. ?sp|sp\. ?n\b|first described|newly described|new subspecies|"
                    r"provisionally named|new to science|"
                    r"sp\. nov|new genus|новый вид|nueva especie|nova espécie|新种"),
    ("genome_sequence", r"(mitochondrial|complete|whole|draft)[ -]genome|genome|mitogenome|genetic characteri[sz]|"
                        r"full[- ]length|геном|genoma|基因组"),
    ("co_infection", r"co-?infect|mixed infection|coinfecci|coinfecç|микст|сочетанн|混合感染"),
    ("naturally_infected", r"natural(ly)? infect|natural infection|field[- ]collected|wild[- ]caught|\bwild\b|naturalmente infectad|"
                           r"естественн|自然感染"),
    ("life_stage", r"\b(larva[el]?|nymph(s|al)?|adults?|males?|females?|engorged|unfed|immature|eggs?)\b|личин|нимф|самк|самц|"
                   r"ninfa|larva|adulto|hembra|macho|fêmea|若蜱|幼蜱|成蜱"),
    ("genotype_strain", r"genotyp|genetic (diversity|evidence|variab|structure)|phylogen|strain|variant|lineage|\bST ?\d|haplotyp|clade|genogroup|genospecies|subtyp|"
                        r"генотип|штамм|cepa|linhagem|基因型|株"),
    ("molecular_detection", r"\bPCR\b|qPCR|molecular|sequenc|\bDNA\b|\bRNA\b|ПЦР|ДНК|молекуляр|secuenci|分子|测序"),
    ("serology", r"sero|antibod|ELISA|\bIFA\b|IgG|IgM|антител|серолог|anticuerpo|anticorpo|抗体"),
    ("isolation_culture", r"isolat|cultur|изолят|культур|aislad|isolad|分离"),
    ("morphological_identification", r"morpholog|taxonom|redescri|description|identified|identificad|морфолог|形态"),
    ("autochthonous_local", r"autochthon|locally acquired|local transmission|endemic|native|indigenous|natural foc|природн\w* оч|autóctono|"
                            r"autóctone|местн|эндем|本地"),
    ("imported_travel", r"import|travel|introduc|invasi|invad|exotic|transported|migrat|завез|импорт|инвазив|importad|输入|入侵"),
    ("range_extension", r"range|distribution|northern|southern|eastern|western|northernmost|southernmost|limit|altitude|"
                        r"elevation|latitude|outside|new localit|locality|expansion|spread|northward|southward|poleward|ареал|распростран|границ|"
                        r"distribuci|distribuiç|分布"),
    ("on_host", r"\b(on|from|parasiti[sz]ing|feeding on|infesting|associated with|collected from|removed from|in)\b.{0,30}"
                r"\b(cattle|dogs?|cats?|sheep|goats?|horses?|camels?|birds?|rodents?|deer|hosts?|animals?|livestock|wild\w*|"
                r"mammals?|reptiles?|lizards?|bats?|hedgehogs?|foxes|wolves|pigs?|boars?|buffalo\w*|donkeys?|poultry|"
                r"chickens?|chicks?|songbirds?|squirrels?|reindeer|moose|hares?|rabbits?|tortoises?|snakes?|marsupials?)\b|sobre|em (bovinos|cães)|chez|"
                r"sur (les )?(bovins|chiens)|на (кр|собак|животн|птиц|грызун)|с (кр|собак|животн)|овец|коз\b|кров|寄生|宿主|"
                r"parasiti[sz]ing|parasitism|infestation|primary host|host association|ectopar[aá]sit|\bfeeding\b|blood[- ]?meal|"
                r"\bcanine\b|\bbovine\b|\bfeline\b|\bovine\b|livestock pests?"),
    ("human_case", r"\bhumans?\b|patients?|\bcases?\b|человек|пациент|случа|humano|paciente|\bcaso|病例|患者"),
    ("in_ticks", r"in ticks?|клещ|garrapata|carrapato|tiques|蜱"),
    ("morphological_anomaly", r"abnormalit|anomal|gynandromorph|teratolog|malformation|aberrant|уродств|аномал"),
    ("tentative", r"putative|tentativ|suspect|possible|probable|presumptive|unconfirmed|unknown pathogenicity|"
                  r"предположит|возможн|posible|provável"),
    ("experimental_lab", r"experiment|laborator|in vitro|colony|feeding assay|экспериментал|лаборатор|experimental"),
    ("tick_biology_molecular", r"proteom|transcriptom|functional characteri|activity|salivary|saliva|gene expression|"
                               r"protein|parthenogen|phenotyp|протеом|белок"),
    ("vector_role", r"possible vector|potential vector|vector (competence|role|status)|\bvectors?\b|tick-borne|"
                    r"transmi|переносчик|vetor|vector"),
    ("acaricide_control", r"acaricid|carrapatici|garrapaticid|resistan|organochlor|pyrethroid|amitraz|ivermectin|"
                          r"repellen|control|акарицид|резистент"),
    ("clinical_disease", r"\w+osis\b|\w+iasis\b|disease|fever|syndrome|clinical|outbreak|болезн|заболеван|лихорад|enfermedad|doença"),
    ("abundance", r"dominant|abundan|density|most common|prevalent|predomin|доминир|численност"),
    ("habitat_setting", r"\burban|peri-?urban|rural|forest|farm|pasture|park|garden|household|kennel|nationwide|"
                        r"городск|лес|urbano"),
    ("infection_detection", r"infect|detect|positiv|presence|prevalence|circulat|циркуляц|rates?\b|выявлен|инфицир|зараж|detecci|detecç"),
    ("geographic_scope", r"region|province|state|country|island|area|district|regi[oó]n|estado|país|област|район|"
                         r"страны|кра[йеюя]|республик|округ|территори|\b(in|from) (the )?[A-Z][a-z]{3,}|Africa|Europe|"
                         r"Asia|America|Oceania|Mediterranean|省|地区"),
]


def qualifier_info(q: str) -> tuple[str, str]:
    """(category, script) of a claim qualifier: category from QUALIFIER_CATEGORIES ("other" if none), script =
    latin / cyrillic / cjk / arabic / greek / other (non-English Latin qualifiers stay 'latin')."""
    t = G.S(q)
    if not t:
        return "", ""
    script = ("cyrillic" if re.search(r"[\u0400-\u04FF]", t) else "cjk" if re.search(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", t)
              else "arabic" if re.search(r"[\u0600-\u06FF]", t) else "greek" if re.search(r"[\u0370-\u03FF]", t) else "latin")
    for k, rx in QUALIFIER_CATEGORIES:
        if re.search(rx, t, re.I):
            return k, script
    return "other", script


def table(answers: dict, sample: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = [{"oa_id": w, "n": i + 1, **c} for w, o in answers.items() for i, c in enumerate((o or {}).get("claims") or [])]
    t = pd.DataFrame(rows, columns=COLS)
    qi = [qualifier_info(q) for q in t.qualifier]
    t["qualifier_category"], t["qualifier_script"] = [x[0] for x in qi], [x[1] for x in qi]
    if sample is not None and "oa_year" in sample:
        t = t.merge(sample[["oa_id", "oa_year"]].drop_duplicates("oa_id"), on="oa_id", how="left")
    return t


def _norm(x: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", G.S(x).lower()).strip()


_CITED = re.compile(r"\[\s?\d+(?:[,–-]\s?\d+)*\s?\]|\(\s?[A-Z][\w-]+(?: et al\.?| and [A-Z][\w-]+)?,? (?:19|20)\d\d[a-z]?"
                    r"\s?\)|\bet al\.|\breported by\b|\bwas first (?:reported|recorded|detected|described)\b")


def checks(t: pd.DataFrame, texts: dict) -> pd.DataFrame:
    """evidence_in_text: the evidence words (>= 80% of them, in order-free match) are in the paper's text;
    organism_in_evidence: the organism's epithet / last word is in the evidence; cited_marker: the evidence carries a
    citation ([12], (Smith et al., 2005), "was first reported") -> an 'own' claim with it is suspect."""
    t = t.copy()
    tn = {w: set(_norm(x).split()) for w, x in texts.items()}
    def ev_ok(w, ev):
        words = [x for x in _norm(ev).split() if len(x) > 2]
        return bool(words) and sum(x in tn.get(w, set()) for x in words) / len(words) >= 0.8
    t["evidence_in_text"] = [ev_ok(w, e) for w, e in zip(t.oa_id, t.evidence)]
    t["organism_in_evidence"] = [bool(_norm(o).split()) and _norm(o).split()[-1] in _norm(e)
                                 for o, e in zip(t.organism, t.evidence)]
    t["cited_marker"] = t.evidence.map(lambda e: bool(_CITED.search(G.S(e))))
    own_cue = t.evidence.map(lambda e: bool(_OWN.search(G.S(e))))
    t["own_suspect"] = t.own & t.cited_marker & ~own_cue      # "previously described in X [29], but this is the first ..." is own
    t["organism_unresolved"] = t.organism.map(lambda o: bool(_GENERIC.match(G.S(o).strip())))
    return t


_OWN = re.compile(r"(?i)\b(?:this|the present|our|current) (?:study|work|survey|report|observation|research|investigation|"
                  r"paper|detection|finding|record)\b|\bwe (?:report|describe|present|found|detected|record|show)|\bherein\b|"
                  r"\bhere we\b|\bthis is the first\b")
_GENERIC = re.compile(r"(?i)^(?:it|they|this|these|that|those|the|such)\b(?!\s+[A-Z][a-z]+ [a-z]+)|"
                      r"^(?:ticks?|pathogens?|viruses?|bacteria|species|the disease|disease)$")


def _key(name: str) -> tuple:
    """'I. ricinus' / 'Ixodes ricinus' -> ('i', 'ricinus'); 'CCHFV' -> ('cchfv',)."""
    n = re.sub(r"^(?:Candidatus|Ca\.)\s+", "", G.S(name).strip())
    w = re.findall(r"[A-Za-z]+", n)
    if len(w) >= 2 and w[0][0].isupper() and w[1].islower():
        return (w[0][0].lower(), w[1].lower())
    return (n.lower(),)


def earlier_in_corpus(t: pd.DataFrame, occ: pd.DataFrame | None = None, prev: pd.DataFrame | None = None,
                      years: dict | None = None, mentions: pd.DataFrame | None = None) -> pd.DataFrame:
    """For own first_record claims at country level (scope country / not stated): other papers of the corpus, published EARLIER, that already
    report the same organism in that country.
      earlier_papers    records: occurrences (tick present) or field prevalence with n_positive > 0 (pathogen)
      earlier_mentions  weaker: papers whose abstract-level entities name the organism AND the country
                        (mentions = oa_id, name, country, e.g. from the release of notebook 07)
    A non-empty list does not prove the claim wrong (the place may be finer than the country, or the earlier paper
    may cite a record elsewhere): it is what a reader should check first."""
    t = t.copy()
    years = years or {}

    def index(ws, names, countries):
        d: dict[tuple, set] = {}
        for w, n, c in zip(ws, names, countries):
            if G.S(c):
                d.setdefault((_key(n), G.S(c)), set()).add(w)
        return d

    rec: dict[tuple, set] = {}
    rec_with: dict[tuple, set] = {}                  # (pathogen, tick, country): for claims limited to a tick
    if occ is not None and len(occ):
        o = occ[occ.status.eq("present")] if "status" in occ else occ
        rec = index(o.oa_id, o["scientificName"] if "scientificName" in o else o["species"], o.country.fillna(""))
    if prev is not None and len(prev):
        p = prev[prev.get("setting", pd.Series("field", index=prev.index)).eq("field") & prev.n_positive.fillna(0).gt(0)]
        for k, v in index(p.oa_id, p.pathogen, p.country.fillna("")).items():
            rec.setdefault(k, set()).update(v)
        for w, n, tk, c in zip(p.oa_id, p.pathogen, p.get("tested_organism", pd.Series("", index=p.index)).fillna(""),
                               p.country.fillna("")):
            if c and tk:
                rec_with.setdefault((_key(n), _key(tk), c), set()).add(w)
    men = index(mentions.oa_id, mentions.name, mentions.country.fillna("")) if mentions is not None and len(mentions) else {}

    def earlier(ws):
        return lambda w: " ".join(sorted(x for x in ws if x != w and years.get(w) and years.get(x)
                                         and years[x] < years[w]))

    # only claims at COUNTRY level can be checked with country-level records (a first record for a county or a
    # province says nothing about the rest of the country); a claim limited to a tick ("with") needs the same tick
    wth = t["with"].fillna("") if "with" in t else pd.Series("", index=t.index)
    ok = (t.type.eq("first_record") & t.own & t.country.fillna("").ne("")
          & t.scope.isin(["country", "not_stated"])
          & ~t.get("organism_unresolved", pd.Series(False, index=t.index)).astype(bool))
    t["earlier_papers"] = [earlier(rec_with.get((_key(o), _key(x), c), set()) if x else rec.get((_key(o), c), set()))(w)
                           if k else "" for w, o, x, c, k in zip(t.oa_id, t.organism, wth, t.country, ok)]
    t["earlier_mentions"] = [earlier(men.get((_key(o), c), set()))(w) if k and not x else ""
                             for w, o, x, c, k in zip(t.oa_id, t.organism, wth, t.country, ok)]
    t["earlier_checked"] = ok
    return t


def mentions_from_release(orgs: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    """(oa_id, name, country) for every organism x country named in the same paper (release tables of notebook 07:
    paper_organisms.org_name, paper_places.geo_iso3)."""
    o = orgs[["rec_oa_id", "org_name"]].dropna().drop_duplicates()
    p = places[places.geo_iso3.fillna("").ne("")][["rec_oa_id", "geo_iso3"]].drop_duplicates()
    m = o.merge(p, on="rec_oa_id")
    return m.rename(columns={"rec_oa_id": "oa_id", "org_name": "name", "geo_iso3": "country"})


def public(t: pd.DataFrame) -> pd.DataFrame:
    return t.drop(columns=["evidence"], errors="ignore")


def summary(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return pd.DataFrame()
    g = t.groupby("type")
    s = pd.DataFrame({"claims": g.size(), "papers": g.oa_id.nunique(), "own": g.own.sum(), "hedged": g.hedged.sum()})
    if "evidence_in_text" in t:
        s["evidence_in_text"] = g.evidence_in_text.mean().round(3)
    if "earlier_papers" in t:
        s["earlier_records"] = g.earlier_papers.apply(lambda x: int(x.fillna("").ne("").sum()))
        s["earlier_mentions"] = g.earlier_mentions.apply(lambda x: int(x.fillna("").ne("").sum()))
    return s.sort_values("claims", ascending=False)


def review_sheet(t: pd.DataFrame, path, n_papers: int = 30, seed: int = 13) -> pd.DataFrame:
    """Your check: one row per claim of n_papers papers with claims. Columns 'correct' (yes / no / unsure) and 'fix'. Decisions typed before are kept."""
    path = Path(path)
    ids = pd.Series(t.oa_id.unique()).sample(min(n_papers, t.oa_id.nunique()), random_state=seed)
    cols = ["oa_id", "n", "type", "organism", "with", "qualifier", "place", "country", "scope", "own", "hedged", "section", "evidence"]
    r = t[t.oa_id.isin(ids)][[c for c in cols if c in t]].copy()
    r["correct"], r["fix"] = "", ""
    if path.exists():
        old = pd.read_excel(path).fillna("")
        old = old[old.correct.astype(str).ne("") | old.fix.astype(str).ne("")].set_index(["oa_id", "n"])
        k = r.set_index(["oa_id", "n"]).index
        hit = k.isin(old.index)
        r.loc[hit, ["correct", "fix"]] = old.loc[k[hit], ["correct", "fix"]].to_numpy()
    r.to_excel(path, index=False)
    return r


def references_from_works(works: pd.DataFrame) -> dict[str, set]:
    """oa_id -> set of cited OpenAlex ids (oa_referenced_works: a list, a JSON list or a ';'-joined string)."""
    import json
    out = {}
    for w, v in zip(works.oa_id.map(G.short_id), works.get("oa_referenced_works", pd.Series([None] * len(works)))):
        if v is None or (isinstance(v, float) and v != v):
            out[w] = set()
            continue
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except ValueError:
                v = re.split(r"[;|,\s]+", v)
        out[w] = {G.short_id(x) for x in list(v) if G.S(x).strip()}
    return out


def citation_check(t: pd.DataFrame, refs: dict) -> pd.DataFrame:
    """Does a first-record claim cite the earlier papers of the corpus that already report the organism in that
    country (earlier_in_corpus)? Per claim:
      earlier_cited_records / earlier_cited_mentions   the earlier papers that the claiming paper cites
      citation_status
        not_checked            not an own country-level first record (see earlier_in_corpus)
        no_earlier             nothing earlier in the corpus: the claim stands as far as the corpus can tell
        refs_unknown           earlier papers exist but OpenAlex has no reference list for the claiming paper
        earlier_cited          the paper cites at least one earlier record paper: the authors knew it (often a
                               narrower claim: first molecular detection, first in a host, first in a region)
        earlier_not_cited      earlier record papers exist and none is cited: possibly overlooked prior work
        only_mentions_not_cited  only weaker evidence (abstract mentions), none cited
    """
    t = t.copy()
    rec = t.get("earlier_papers", pd.Series("", index=t.index)).fillna("").str.split()
    men = t.get("earlier_mentions", pd.Series("", index=t.index)).fillna("").str.split()
    chk = t.get("earlier_checked", pd.Series(False, index=t.index)).fillna(False).astype(bool)
    st, cr, cm, nr = [], [], [], []
    for w, r, m, k in zip(t.oa_id, rec, men, chk):
        R = refs.get(w)
        nr.append(len(R) if R is not None else None)
        r, m = set(r or []), set(m or [])
        c_r = sorted(r & R) if R else []
        c_m = sorted(m & R) if R else []
        cr.append(" ".join(c_r)); cm.append(" ".join(c_m))
        if not k:
            st.append("not_checked")
        elif not r and not m:
            st.append("no_earlier")
        elif not R:
            st.append("refs_unknown")
        elif c_r or c_m:
            st.append("earlier_cited")
        elif r:
            st.append("earlier_not_cited")
        else:
            st.append("only_mentions_not_cited")
    t["n_references"] = nr
    t["earlier_cited_records"], t["earlier_cited_mentions"], t["citation_status"] = cr, cm, st
    return t
