"""
GTRA v1.1 enrichment: entities (and relations) from titles + abstracts.  PILOT version.

Facets
  tick_taxa       tick genus / species (dictionary + regex incl. "I. ricinus" abbreviations)
  pathogens       tick-borne bacteria, protozoa, viruses (dictionary + regex)
  hosts           host GROUP: cattle, small_ruminants, dogs, cats, horses, pigs, camels, wild_mammals,
                  rodents, birds, reptiles, humans (dictionary, multilingual keywords)
  diseases        tick-borne diseases + alpha-gal syndrome, tick paralysis (dictionary)
  study_countries country where the work was done (dictionary of country names; NOT author country)
  control_tools   class of tool: pyrethroid, amidine, organophosphate, macrocyclic_lactone,
                  phenylpyrazole, isoxazoline, growth_regulator, spinosyn, repellent, anti_tick_vaccine,
                  biocontrol, botanical (dictionary of active ingredients and keywords)
  methods         controlled list (LLM only)

Layers: "dict" (this file), "pubtator" (PubTator3, records with a PMID), "llm" (structured
extraction with verbatim evidence). The pilot compares the layers against your corrected
list per record and facet, and reports precision and recall per facet and per layer.
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time

import numpy as np
import pandas as pd

from . import lookups as L
from . import screen_llm as G
from . import taxa_lexicon as TX

FACETS = ["tick_taxa", "tick_level", "tick_stage", "tick_material", "likely_vector", "pathogens", "other_organisms",
          "other_kinds", "hosts", "diseases", "study_countries", "study_period", "habitat", "control_tools",
          "control_outcome", "molecular_targets", "lab_techniques", "methods", "study_design", "one_health", "driver_categories", "drivers",
          "study_regions", "geographic_scope", "molecules"]
FACETS_V2 = ["tick_taxa", "tick_level", "likely_vector", "pathogens", "hosts", "diseases", "study_countries",
             "control_tools", "methods"]
ENTITY_VERSION = "gtra-entities-pilot-v1"
ENTITY_VERSION_V2 = "gtra-entities-pilot-v2"
TICK_LEVELS = ["species", "complex", "genus", "family", "unspecified", "none"]

# --------------------------------------------------------------------------- dictionaries
TICK_GENERA = ["Ixodes", "Amblyomma", "Rhipicephalus", "Boophilus", "Dermacentor", "Haemaphysalis", "Hyalomma",
               "Ornithodoros", "Argas", "Otobius", "Carios", "Nuttalliella", "Rhipicentor", "Margaropus",
               "Anomalohimalaya", "Cosmiomma", "Nosomma", "Bothriocroton", "Antricola", "Nothoaspis", "Aponomma",
               "Alectorobius", "Ogadenus", "Africaniella", "Archaeocroton", "Robertsalbia"]
PATHOGEN_GENERA = ["Borrelia", "Borreliella", "Rickettsia", "Anaplasma", "Ehrlichia", "Neoehrlichia", "Babesia",
                   "Theileria", "Coxiella", "Francisella", "Bartonella", "Hepatozoon", "Cytauxzoon", "Midichloria",
                   "Wolbachia", "Arsenophonus", "Spiroplasma", "Rickettsiella", "Cercopithifilaria", "Acanthocheilonema"]
VIRUSES = {  # canonical: regex
    "Crimean-Congo hemorrhagic fever virus": r"\bcchfv?\b|crimean[- ]congo",
    "tick-borne encephalitis virus": r"\btbev\b|tick[- ]borne encephalitis virus",
    "Powassan virus": r"\bpowassan\b",
    "SFTS virus (Dabie bandavirus)": r"\bsftsv\b|severe fever with thrombocytopenia syndrome virus|dabie bandavirus",
    "Heartland virus": r"\bheartland virus\b",
    "Bourbon virus": r"\bbourbon virus\b",
    "Kyasanur Forest disease virus": r"\bkfdv\b|kyasanur forest",
    "Alkhurma hemorrhagic fever virus": r"\balkhurma\b|\balkhumra\b",
    "Omsk hemorrhagic fever virus": r"\bomsk hemorrhagic\b",
    "Louping ill virus": r"\blouping[- ]ill\b",
    "Langat virus": r"\blangat virus\b",
    "Colorado tick fever virus": r"\bcolorado tick fever\b",
    "African swine fever virus": r"\basfv\b|african swine fever virus",
    "Jingmen tick virus": r"\bjingmen tick virus\b",
    "Thogoto virus": r"\bthogoto\b",
    "Nairobi sheep disease virus": r"nairobi sheep disease",
}
DISEASES = {
    "Lyme borreliosis": r"\blyme\b|borreliosis|erythema migrans",
    "tick-borne encephalitis": r"tick[- ]borne encephalitis|\btbe\b|fsme|zeckenenzephalitis|encefalite da carrapato",
    "Crimean-Congo hemorrhagic fever": r"crimean[- ]congo h(a)?emorrhagic fever|\bcchf\b",
    "babesiosis": r"babesios[ie]s|piroplasmos[ie]s|redwater",
    "theileriosis": r"theilerios[ie]s|east coast fever|corridor disease|tropical theileriosis",
    "anaplasmosis": r"anaplasmos[ie]s",
    "ehrlichiosis": r"ehrlichios[ie]s",
    "heartwater": r"heartwater|cowdrios[ie]s",
    "spotted fever rickettsiosis": r"spotted fever|rickettsios[ie]s|mediterranean spotted|african tick[- ]bite fever|boutonneuse",
    "Q fever": r"\bq fever\b|coxiellosis",
    "tularemia": r"tular(a)?emia",
    "relapsing fever": r"relapsing fever",
    "SFTS": r"severe fever with thrombocytopenia|\bsfts\b",
    "Kyasanur Forest disease": r"kyasanur forest disease",
    "alpha-gal syndrome": r"alpha[- ]?gal|α[- ]?gal|red meat allergy|mammalian meat allergy",
    "tick paralysis": r"tick paralysis|tick toxicosis",
    "African swine fever": r"african swine fever",
    "bovine anaplasmosis / tick fever complex": r"tick fever|cattle tick fever|bovine tick[- ]borne",
}
HOSTS = {  # group: regex (English + common Romance/German words)
    "cattle": r"\bcattle\b|\bcows?\b|\bbovine\b|\bbovinos?\b|\bbovins?\b|\bganado\b|\bbulls?\b|\bheifers?\b|\bcalves\b|\bzebu\b|\bbuffal(o|oes)\b|\brinder\b",
    "small_ruminants": r"\bsheep\b|\bewes?\b|\bgoats?\b|\bovine\b|\bcaprine\b|\bovinos\b|\bcaprinos\b|\bsmall ruminants?\b|\blambs?\b",
    "dogs": r"\bdogs?\b|\bcanine\b|\bc[ãa]es\b|\bperros?\b|\bchiens?\b|\bhunde?n?\b",
    "cats": r"\bcats?\b|\bfeline\b|\bgatos?\b|\bchats?\b",
    "horses": r"\bhorses?\b|\bequine\b|\bequinos?\b|\bdonkeys?\b|\bmules?\b",
    "pigs": r"(?<!feral )(?<!wild )\bpigs?\b|(?<!feral )\bswine\b|\bporcine\b",           # domestic pigs only
    "camels": r"\bcamels?\b|\bdromedar(y|ies)\b|\bcamelids?\b|\bllamas?\b|\balpacas?\b",
    "rodents": r"\brodents?\b|\bmice\b|\bmouse\b|\brats?\b|\bvoles?\b|\bsquirrels?\b|\bchipmunks?\b|\bperomyscus\b|\bapodemus\b|\bmyodes\b",
    "wild_mammals": r"\bwild boars?\b|\bferal (pigs?|swine)\b|\bwarthogs?\b|\bjavalis?\b|\bjavaporcos?\b|\bdeer\b|\bwildlife\b|\bwild (animals|mammals|ungulates)\b|\bhedgehogs?\b|\bfox(es)?\b|\bhares?\b|\brabbits?\b|\bbats?\b|\bopossums?\b|\braccoons?\b|\bjackals?\b|\bantelopes?\b|\bgiraffes?\b|\blions?\b",
    "birds": r"\bbirds?\b|\bavian\b|\bpasserines?\b|\bseabirds?\b|\bpoultry\b|\bchickens?\b|\bmigratory birds\b",
    "amphibians": r"\bamphibians?\b|\bfrogs?\b|\btoads?\b",
    "reptiles": r"\breptiles?\b|\blizards?\b|\btortoises?\b|\bturtles?\b|\bsnakes?\b|\bvaranus\b|\biguanas?\b",
    "humans": r"\bpatients?\b|\bhuman (cases?|sera|serum|samples?|blood|subjects|volunteers|participants|population)\b|\bparticipants\b|\brespondents\b|\bchildren\b|\bforestry workers\b|\bhikers\b|\bfarmers\b|\bhunters\b|\bbitten (people|persons)\b",
}
CONTROL = {  # class: regex of actives / keywords
    "pyrethroid": r"pyrethroids?|deltamethrin|cypermethrin|flumethrin|permethrin|cyhalothrin|cyfluthrin|fenvalerate|etofenprox",
    "amidine": r"\bamitraz\b|formamidines?|\bamidines?\b",
    "organophosphate": r"organophosphates?|chlorpyrifos|diazinon|coumaphos|ethion|dichlorvos|chlorfenvinphos|malathion|propetamphos",
    "macrocyclic_lactone": r"macrocyclic lactones?|ivermectin|moxidectin|doramectin|eprinomectin|abamectin|avermectins?",
    "phenylpyrazole": r"\bfipronil\b|phenylpyrazoles?",
    "isoxazoline": r"isoxazolines?|fluralaner|afoxolaner|sarolaner|lotilaner",
    "growth_regulator": r"fluazuron|\bigrs?\b|insect growth regulators?|novaluron",
    "spinosyn": r"spinosad|spinosyns?",
    "carbamate": r"carbamates?|propoxur|carbaryl",
    "repellent": r"repellen(t|ts|cy)|\bdeet\b|picaridin|icaridin|\bir3535\b|\bpmd\b|para-menthane",
    "anti_tick_vaccine": r"\bbm86\b|\bbm95\b|gavac|tickgard|subolesin|akirin|anti[- ]tick vaccines?|tick vaccines?",
    "biocontrol": r"metarhizium|beauveria|entomopathogenic|biological control|biocontrol|nematodes? steinernema|heterorhabditis",
    "botanical": r"essential oils?|plant extracts?|botanical|neem|azadirachta|phytochemicals?",
    "resistance": r"acaricide resistance|resistan(ce|t) to (acaricides?|amitraz|pyrethroids?|deltamethrin|cypermethrin|ivermectin)|\bkdr\b",
}
METHODS = ["field_collection", "morphological_identification", "molecular_detection", "sequencing_or_genomics",
           "omics_transcriptomics_proteomics", "experimental_infection_or_transmission", "laboratory_bioassay",
           "serology", "clinical_or_epidemiological_study", "questionnaire_kap", "modelling_or_mapping",
           "immunology_or_vaccine_trial", "review_or_synthesis", "other"]
_RX = {f: {k: re.compile(v, re.I) for k, v in d.items()} for f, d in
       [("pathogens_virus", VIRUSES), ("diseases", DISEASES), ("hosts", HOSTS), ("control_tools", CONTROL)]}
_EPI_STOP = r"(?!(?:sp|spp|and|in|ticks?|species|from|on|of|for|belongs?|parasiti[sz]es?|soft|hard|infection|infected|dna|rna|genus|is|was|were|are|has|have|which|that|with|by|as|at|to|the|or|nymphs?|larvae|adults?|sensu|complex|group|strains?|isolates?|like|related|specific|based|antigens?|vaccines?|proteins?|cells?|genotypes?|positive|negative|infestations?|populations?|collected|ticks|vectors?|transmitted|detected|identified|samples?|bacteria)\b)"           # English words are not epithets ("Hyalomma belongs", "Amblyomma parasitizes")
_GEN_RX = re.compile(r"\b(" + "|".join(TICK_GENERA) + r")\b(?:\s+\(([A-Z][a-z]+)\))?(?:\s+(" + _EPI_STOP + r"[a-z][a-z]{2,})(?![-\w]))?")
_PATH_RX = re.compile(r"\b(Candidatus\s+)?(" + "|".join(PATHOGEN_GENERA) + r")\b(?:\s+(" + _EPI_STOP + r"[a-z][a-z]{2,})(?![-\w]))?")
_ABBR_RX = re.compile(r"\b([A-Z])\.\s?([a-z][a-z-]{2,})\b")


def _countries():
    try:
        import pycountry
    except ImportError:  # pragma: no cover
        return {}
    names = {}
    for c in pycountry.countries:
        for n in {c.name, getattr(c, "common_name", None), getattr(c, "official_name", None)} - {None}:
            names[n] = c.alpha_3
    names.update({"USA": "USA", "United States": "USA", "U.S.": "USA", "UK": "GBR", "England": "GBR",
                  "Scotland": "GBR", "Wales": "GBR", "Russia": "RUS", "Iran": "IRN", "South Korea": "KOR",
                  "Korea": "KOR", "Taiwan": "TWN", "Vietnam": "VNM", "Laos": "LAO", "Tanzania": "TZA",
                  "Ivory Coast": "CIV", "Côte d'Ivoire": "CIV", "Czech Republic": "CZE", "Bolivia": "BOL",
                  "Venezuela": "VEN", "Syria": "SYR", "Turkey": "TUR", "Türkiye": "TUR", "Moldova": "MDA",
                  "Brasil": "BRA", "México": "MEX", "España": "ESP", "Deutschland": "DEU", "Italia": "ITA",
                  "Kenia": "KEN", "Sénégal": "SEN", "Cameroun": "CMR", "Congo": "COG",
                  "Democratic Republic of the Congo": "COD", "DR Congo": "COD", "DRC": "COD"})
    return names


_COUNTRY = None


def _country_rx():
    global _COUNTRY
    if _COUNTRY is None:
        names = _countries()
        alts = sorted(names, key=len, reverse=True)
        _COUNTRY = (re.compile(r"(?<![\w-])(" + "|".join(re.escape(n) for n in alts) + r")(?![\w-])"), names)
    return _COUNTRY


# --------------------------------------------------------------------------- layer 1: dictionary
_TICK_COMMON = re.compile(r"\b((american|brown|southern|asian|asiatic|tropical) )?(dog|cattle|cow|deer|sheep|camel|fowl|poultry|"
                          r"chicken|pigeon|moose|horse|bush|wood|bont|ear|rabbit|bird|seabird|bat|hedgehog|tortoise|lizard)[- ]ticks?\b",
                          re.I)


def dict_extract(title: str, abstract: str) -> dict[str, list[str]]:
    text = f"{G.S(title)}. {G.S(abstract)}"
    out = {f: set() for f in FACETS if f != "methods"}
    genus_seen = {}
    for m in _GEN_RX.finditer(text):
        g, sub, sp = m.group(1), m.group(2), m.group(3)
        genus_seen[g[0]] = g
        out["tick_taxa"].add(f"{g} {sp}" if sp else g)
    for m in _ABBR_RX.finditer(text):                    # "I. ricinus" -> Ixodes ricinus
        g = genus_seen.get(m.group(1))
        if g:
            out["tick_taxa"].add(f"{g} {m.group(2)}")
    path_seen = {}
    for m in _PATH_RX.finditer(text):
        g, sp = m.group(2), m.group(3)
        path_seen[g[0]] = g
        out["pathogens"].add(f"{g} {sp}" if sp else g)
    for m in _ABBR_RX.finditer(text):
        g = path_seen.get(m.group(1))
        if g and m.group(1) not in genus_seen:
            out["pathogens"].add(f"{g} {m.group(2)}")
    for k, rx in _RX["pathogens_virus"].items():
        if rx.search(text):
            out["pathogens"].add(k)
    host_text = _TICK_COMMON.sub(" ", text)          # "brown dog tick", "cattle tick": not hosts
    for f in ("diseases", "hosts", "control_tools"):
        for k, rx in _RX[f].items():
            if rx.search(host_text if f == "hosts" else text):
                out[f].add(k)
    rx, names = _country_rx()
    for m in rx.finditer(text):
        before, after = text[max(0, m.start() - 12):m.start()], text[m.end():m.end() + 14]
        if re.search(r"(New|Papua New)\s$", before) and m.group(1) in ("Jersey", "Mexico", "Guinea", "Caledonia"):
            continue
        if re.match(r"\s+(cows?|cattle|heifers?|breed|white rabbits?|pigs?|Food and Drug|Department of Agriculture)\b", after, re.I):
            continue
        out["study_countries"].add(names[m.group(1)])
    return {f: sorted(v) for f, v in out.items()}


# --------------------------------------------------------------------------- layer 2: PubTator3
def _pubtator(pmids: list[str]) -> pd.DataFrame:
    sess = L._session()
    rows = []
    for k, ch in enumerate(L._chunks(pmids, 100)):
        j = L._get_json(sess, "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocjson",
                        params={"pmids": ",".join(ch)})
        if j is None:
            L._fail(ch)
            continue
        docs = j.get("PubTator3", j) if isinstance(j, dict) else j
        docs = docs if isinstance(docs, list) else [docs]
        for d in docs:
            pmid = str(d.get("id") or d.get("pmid") or "")
            ann = []
            for p in d.get("passages", []):
                for a in p.get("annotations", []):
                    inf = a.get("infons", {})
                    ann.append({"type": inf.get("type"), "id": inf.get("identifier"), "text": a.get("text")})
            rows.append({"pmid": pmid, "pt_annotations": json.dumps(ann, ensure_ascii=False)})
        time.sleep(0.35)
        if k % 20 == 0:
            print(f"  [pubtator] {min((k + 1) * 100, len(pmids)):,}/{len(pmids):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["pmid", "pt_annotations"])


def pubtator(pmids) -> pd.DataFrame:
    return L.cached("pubtator3", [L.norm_pmid(p) for p in pmids], _pubtator, "pmid", save_every=1000)


TICK_TAXID_ROOTS = None   # filled by normalization when NCBI lineage is available


def pubtator_facets(ann_json: str) -> dict[str, list[str]]:
    """Map PubTator annotations to facets (species split by genus lists; diseases by dictionary)."""
    out = {f: set() for f in FACETS if f != "methods"}
    out["_abbrev"] = set()
    for a in json.loads(ann_json or "[]"):
        t, txt = G.S(a.get("type")), G.S(a.get("text"))
        if t == "Species":
            g = txt.split()[0].capitalize() if txt else ""
            if g in TICK_GENERA:
                out["tick_taxa"].add(txt)
            elif g in PATHOGEN_GENERA or any(rx.search(txt) for rx in _RX["pathogens_virus"].values()):
                out["pathogens"].add(txt)
            elif re.fullmatch(r"[A-Z]\.", g):
                out["_abbrev"].add(txt)                            # resolved per record in run_layers
            else:
                for grp, rx in _RX["hosts"].items():
                    if rx.search(txt):
                        out["hosts"].add(grp)
        elif t == "Disease":
            for k, rx in _RX["diseases"].items():
                if rx.search(txt):
                    out["diseases"].add(k)
        elif t == "Chemical":
            for k, rx in _RX["control_tools"].items():
                if rx.search(txt):
                    out["control_tools"].add(k)
    return {f: sorted(v) for f, v in out.items()}


# --------------------------------------------------------------------------- layer 3: LLM
ENTITY_PROMPT = f"""You extract structured facts from tick research records (title + abstract, any language) for an
atlas used by biologists, public-health agencies, funders and science-of-science researchers.
Extract ONLY what the text states about THIS study. Do not infer, do not use background knowledge.

For each record return:
- tick_taxa: tick genera/species studied, full Latin names (expand "I. ricinus" to "Ixodes ricinus"); include life stage if stated, e.g. "Ixodes ricinus (nymphs)".
- pathogens: microorganisms detected, studied or tested (Latin names or virus names), not the ones only mentioned as background.
- hosts: host GROUPS sampled or studied, from: {", ".join(HOSTS)}.
- diseases: diseases studied (e.g. Lyme borreliosis, theileriosis, Crimean-Congo hemorrhagic fever, alpha-gal syndrome).
- study_countries: ISO 3166 alpha-3 codes of the countries WHERE the study was done or samples came from (not author affiliations).
- study_places: finer places if stated (region, province, park), as written.
- molecules: named proteins, peptides, genes, antigens or other molecules studied (any organism):
  [{{"as_written","en","organism"}}] (e.g. Bm86 -> organism "Rhipicephalus microplus"; OspA -> "Borrelia burgdorferi").
- control_tools: classes from: {", ".join(CONTROL)}; plus the active ingredients named, in "actives".
- methods: from: {", ".join(METHODS)}.
- relations: one object per tick-pathogen-host-place combination the text reports, e.g.
  {{"tick":"Ixodes ricinus","pathogen":"Borrelia afzelii","host":"rodents","country":"SWE","evidence":"verbatim span"}}.
  Use "" for an unknown part. Only include relations that are actually reported.
- evidence: one verbatim span (max 30 words) supporting the most important fact.

Return ONLY a JSON array, one object per record, same order, with keys:
i, tick_taxa, pathogens, hosts, diseases, study_countries, study_places, control_tools, actives, methods, relations, evidence"""


def llm_message(batch: list[dict]) -> str:
    parts = []
    for i, r in enumerate(batch, 1):
        ab = G.S(r.get("abstract")) or G.S(r.get("oa_abstract")) or "[no abstract]"
        parts.append(f"{i}. TITLE: {G.S(r.get('oa_title'))[:500]}\nABSTRACT: {ab[:4000]}")
    return "Extract from each record:\n\n" + "\n\n".join(parts)


_CAPS = threading.local()          # per-thread switch: full-text runs keep every item (see uncapped())


def _cap(items: list, n: int) -> list:
    """Item cap of the abstract validators (30 per list, 20 relations, 10 periods); off inside uncapped()."""
    return items if getattr(_CAPS, "off", False) else items[:n]


class uncapped:
    """with E.uncapped(): validate(o)  -> no item caps, for this thread only."""
    def __enter__(self):
        self.prev = getattr(_CAPS, "off", False); _CAPS.off = True

    def __exit__(self, *a):
        _CAPS.off = self.prev


def _lst(x) -> list[str]:
    if isinstance(x, str):
        x = [x] if x.strip() else []
    return _cap([G.S(v).strip() for v in (x or []) if G.S(v).strip()], 30)


def llm_validate(o: dict) -> dict | None:
    if not isinstance(o, dict):
        return None
    out = {k: _lst(o.get(k)) for k in ["tick_taxa", "pathogens", "hosts", "diseases", "study_countries",
                                        "study_places", "control_tools", "actives", "methods"]}
    out["hosts"] = [h for h in (x.lower().replace(" ", "_") for x in out["hosts"]) if h in HOSTS]
    out["control_tools"] = [c for c in (x.lower().replace(" ", "_") for x in out["control_tools"]) if c in CONTROL]
    out["methods"] = [m for m in (x.lower().replace(" ", "_") for x in out["methods"]) if m in METHODS]
    out["study_countries"] = [c.upper() for c in out["study_countries"] if re.fullmatch(r"[A-Za-z]{3}", c)]
    rel = o.get("relations") if isinstance(o.get("relations"), list) else []
    out["relations"] = [{k: G.S(r.get(k)) for k in ["tick", "pathogen", "host", "country", "evidence"]}
                        for r in rel if isinstance(r, dict)]
    out["relations"] = _cap(out["relations"], 20)
    out["evidence"] = G.S(o.get("evidence"))[:400]
    return out


ENTITY_PROMPT_V2 = f"""You extract structured facts from tick research records (title + abstract, any language) for an
atlas used by biologists, public-health agencies, funders and science-of-science researchers.
Report what the text states about THIS study. Copy names AS WRITTEN; do not translate, correct or update them.

For each record return:
- tick_mentions: every way the studied ticks are named, as written, each with the level the text gives:
  species | complex (e.g. "s.l.", "complex", "group") | genus | family (e.g. "hard ticks", "ixodids") | unspecified (just "ticks").
  e.g. [{{"as_written":"cattle tick","level":"species"}}, {{"as_written":"Ixodidae","level":"family"}}]
- likely_vector: ONLY if no tick species or genus is named: the tick genus or species the context most
  plausibly means (pathogen + host + place), with a short reason. Otherwise []. This is a guess and is stored apart.
- pathogens: microorganisms detected, studied or tested, as written (not background mentions). Not biocontrol agents.
- hosts_written: hosts sampled or studied, as written (e.g. "Nelore cattle", "Apodemus flavicollis", "dogs").
- hosts: host GROUPS from: {", ".join(HOSTS)}.
- diseases: diseases studied, as written.
- study_countries: ISO 3166 alpha-3 codes of the countries WHERE the study was done or samples came from (not author affiliations).
- study_places: finer places if stated, as written.
- molecules: named proteins, peptides, genes, antigens or other molecules studied (any organism):
  [{{"as_written","en","organism"}}] (e.g. Bm86 -> organism "Rhipicephalus microplus"; OspA -> "Borrelia burgdorferi").
- control_tools: classes from: {", ".join(CONTROL)}; plus the active ingredients or agents named, in "actives".
- methods: from: {", ".join(METHODS)}.
- relations: one object per tick-pathogen-host-place combination the text reports, names as written:
  {{"tick":"...","pathogen":"...","host":"...","country":"ISO3","evidence":"verbatim span"}}. "" for an unknown part.
- evidence: one verbatim span (max 30 words) supporting the most important fact.

Return ONLY a JSON array, one object per record, same order, with keys:
i, tick_mentions, likely_vector, pathogens, hosts_written, hosts, diseases, study_countries, study_places, control_tools, actives, methods, relations, evidence"""


def llm_validate_v2(o: dict) -> dict | None:
    out = llm_validate(o)
    if out is None:
        return None
    tm = o.get("tick_mentions") if isinstance(o.get("tick_mentions"), list) else []
    tm = [{"as_written": G.S(t.get("as_written")).strip(), "level": G.S(t.get("level")).strip().lower()}
          for t in tm if isinstance(t, dict) and G.S(t.get("as_written")).strip()]
    tm = _cap(tm, 30)
    for t in tm:
        t["level"] = t["level"] if t["level"] in TICK_LEVELS else "unspecified"
    lv = o.get("likely_vector") if isinstance(o.get("likely_vector"), list) else []
    lv = [{"name": G.S(v.get("name")).strip(), "reason": G.S(v.get("reason"))[:200]} for v in lv
          if isinstance(v, dict) and G.S(v.get("name")).strip()]
    lv = _cap(lv, 5)
    out.update(tick_mentions=tm, tick_taxa=[t["as_written"] for t in tm],
               tick_level=[min((t["level"] for t in tm), key=TICK_LEVELS.index)] if tm else ["none"],
               likely_vector=[v["name"] for v in lv], likely_vector_reason=[v["reason"] for v in lv],
               hosts_written=_lst(o.get("hosts_written")))
    return out


# =========================================================================== v3 facets
ENTITY_VERSION_V3 = "gtra-entities-pilot-v3"
ENTITY_VERSION_V4 = "gtra-entities-pilot-v4"
USE_MESH = False      # MeSH is added by indexers, often from the full text: not evidence of what title/abstract/keywords state
TICK_STAGES = ["eggs", "larvae", "nymphs", "adults", "engorged_females", "males", "not_stated"]
TICK_MATERIAL = ["whole_tick", "eggs", "saliva_salivary_glands", "midgut", "hemolymph", "ovary_reproductive",
                 "cement", "proteins_peptides", "genes_genome_transcriptome", "microbiome", "cell_lines",
                 "extracts_toxins", "other"]
HABITATS = ["forest", "grassland_pasture", "farm_livestock_premises", "urban_periurban", "peri_domestic_household",
            "wildlife_protected_area", "wetland_riparian", "desert_arid", "mountain", "laboratory",
            "clinical_setting", "other"]
CONTROL_OUTCOMES = ["efficacy_reported", "not_effective", "resistance_detected", "susceptible_no_resistance",
                    "repellency_reported", "vaccine_protection", "non_target_toxicity", "residues", "other"]
LAB_TECHNIQUES = ["conventional_pcr", "qpcr", "nested_pcr", "lamp", "reverse_line_blot", "sanger_sequencing",
                  "ngs_metabarcoding", "metagenomics", "whole_genome_sequencing", "rnaseq_transcriptomics",
                  "proteomics", "maldi_tof", "elisa", "ifa", "western_blot", "culture_isolation", "microscopy",
                  "other"]
ONE_HEALTH = ["human", "animal", "environment"]

_STAGE_RX = {
    "eggs": r"\beggs?\b|\bovos?\b|\bhuevos?\b|\bœufs?\b|\beier\b|egg mass|oviposition",
    "larvae": r"\blarva[el]?\b|\blarvas\b|\blarven\b|\blarves\b",
    "nymphs": r"\bnymph(s|al)?\b|\bninfas?\b|\bnymphes?\b|\bnymphen\b",
    "adults": r"\badults?\b|\badultos?\b|\badultes?\b",
    "engorged_females": r"engorged females?|f[êe]meas ingurgitadas|tele[óo]ginas?|hembras (repletas|ingurgitadas)|femelles gorgées",
}
_MATERIAL_RX = {
    "eggs": _STAGE_RX["eggs"],
    "saliva_salivary_glands": r"\bsaliva\b|salivary glands?|sialome|gl[âa]ndulas salivares|gl[áa]ndulas salivales|glandes salivaires",
    "midgut": r"\bmidgut\b|\bgut\b|intestin(e|o|al)",
    "hemolymph": r"ha?emolymph|h[ée]molymphe|hemolinfa",
    "ovary_reproductive": r"\bovar(y|ies|ian)\b|ov[áa]rio|reproductive (tract|organs|system)|spermatophore",
    "cement": r"\bcement\b",
    "proteins_peptides": r"\bproteins?\b|\bpeptides?\b|\bantigens?\b|\bevasins?\b|\bserpins?\b|\blipocalins?\b|\bdefensins?\b|\bbm86\b|\bbm95\b|subolesin|akirin|\bferritin\b|vitellogenin",
    "genes_genome_transcriptome": r"\bgenome\b|transcriptom|proteom|gene expression|rna-?seq|mitogenome|mitochondrial genome|\bgenes?\b",
    "microbiome": r"microbiom|microbiota|bacterial communit|\b(endo)?symbionts?\b",
    "cell_lines": r"cell lines?|\bISE6\b|\bIDE8\b|\bBME26\b|IRE/CTVM|\bISE18\b",
    "extracts_toxins": r"tick extracts?|tick toxins?|holocyclotoxin|paralysis toxin",
}
_HABITAT_RX = {
    "forest": r"\bforests?\b|woodlands?|florestas?|bosques?|for[êe]ts?|\bw[äa]lder?\b",
    "grassland_pasture": r"pastures?|grasslands?|meadows?|savann?ah?s?|pastagens?|pastizal(es)?|prairies?|rangelands?",
    "farm_livestock_premises": r"\bfarms?\b|\branch(es)?\b|dairy farms?|feedlots?|\bbarns?\b|kraals?|fazendas?|livestock (holdings|premises)",
    "urban_periurban": r"\burban\b|peri-?urban|\bcit(y|ies)\b|urban parks?|gardens?",
    "peri_domestic_household": r"households?|\bhouses?\b|(?<!-)\bdwellings?\b|peri-?domestic|kennels?",
    "wildlife_protected_area": r"national parks?|nature reserves?|game reserves?|protected areas?|wildlife (parks?|sanctuar)",
    "wetland_riparian": r"wetlands?|riparian|\bmarsh(es)?\b|swamps?",
    "desert_arid": r"\bdeserts?\b|\barid\b|semi-?arid",
    "mountain": r"(?<!rocky )\bmountains?\b(?! spotted)|montane|highlands?",
    "laboratory": r"laboratory (colony|colonies|conditions|reared|strain)|under laboratory|in vitro",
    "clinical_setting": r"hospitals?|\bclinics?\b|emergency department|outpatient",
}
_OUTCOME_RX = {
    "resistance_detected": r"resistan(ce|t)\b(?!.{0,15}\b(not|no)\b)",
    "efficacy_reported": r"efficac(y|ious)|\bmortality\b|\beffective\b|% (control|reduction|inhibition)",
    "repellency_reported": r"repellen(cy|t)",
    "vaccine_protection": r"vaccin\w*.{0,60}protect|protect\w*.{0,60}vaccin",
    "susceptible_no_resistance": r"\bsusceptib(le|ility)\b",
    "non_target_toxicity": r"non-?target|ecotoxic",
    "residues": r"\bresidues?\b",
}
_MARKERS = [  # canonical, regex
    ("16S rRNA", r"\b16S(\s?rRNA|\s?rDNA)?\b"), ("12S rRNA", r"\b12S(\s?rRNA|\s?rDNA)?\b"),
    ("18S rRNA", r"\b18S(\s?rRNA|\s?rDNA)?\b"), ("28S rRNA", r"\b28S(\s?rRNA)?\b"),
    ("COI", r"\bCOI\b|\bCO1\b|\bcox1\b|\bCOX1\b|cytochrome (c )?oxidase (subunit )?(I|1)\b"),
    ("ITS2", r"\bITS-?2\b"), ("ITS1", r"\bITS-?1\b"), ("gltA", r"\bgltA\b|citrate \(?si\)?-?\s?synthase"), ("ompA", r"\br?ompA\b"),
    ("ompB", r"\br?ompB\b"), ("sca4", r"\bsca4\b"), ("htrA/17-kDa", r"\bhtrA\b|17[- ]kDa"), ("groEL", r"\bgroEL\b"),
    ("msp", r"\bmsp[1-5][a-z]?\b"), ("flaB", r"\bflaB?\b"), ("ospA", r"\bospA\b"), ("ospC", r"\bospC\b"),
    ("glpQ", r"\bglpQ\b"), ("IGS", r"\bIGS\b|5S-23S"), ("IS1111", r"\bIS1111\b"), ("p44/msp2", r"\bp44\b"),
    ("ankA", r"\bankA\b"), ("rpoB", r"\brpoB\b"), ("cytb", r"\bcyt ?b\b|cytochrome b\b"),
]
_TECH_RX = {
    "qpcr": r"\bqPCR\b|real-?time PCR|quantitative PCR|RT-qPCR", "nested_pcr": r"nested PCR|semi-?nested",
    "conventional_pcr": r"\bPCR\b", "lamp": r"\bLAMP\b|loop-mediated", "reverse_line_blot": r"reverse line blot|\bRLB\b",
    "sanger_sequencing": r"\bsequenc(ed|ing)\b|Sanger", "ngs_metabarcoding": r"metabarcod|amplicon sequencing|next-?generation sequencing|\bNGS\b|high-throughput sequencing",
    "metagenomics": r"metagenom", "whole_genome_sequencing": r"whole[- ]genome sequenc", "rnaseq_transcriptomics": r"RNA-?seq|transcriptom",
    "proteomics": r"proteom|mass spectrometry", "maldi_tof": r"MALDI", "elisa": r"\bELISA\b", "ifa": r"\bIFA\b|\bIFAT\b|immunofluorescen",
    "western_blot": r"western blot|immunoblot", "culture_isolation": r"\bisolat(ed|ion)\b|\bcultur(ed|e)\b", "microscopy": r"microscop|blood smears?",
}
_RX3 = {k: {kk: re.compile(vv, re.I) for kk, vv in d.items()} for k, d in
        [("tick_stage", _STAGE_RX), ("tick_material", _MATERIAL_RX), ("habitat", _HABITAT_RX),
         ("control_outcome", _OUTCOME_RX), ("lab_techniques", _TECH_RX)]}
_MARKER_RX = [(k, re.compile(v, re.I if not re.search(r"[A-Z]{2}", k) else 0)) for k, v in _MARKERS]
_PERIOD_RX = re.compile(r"\b((?:19|20)\d\d)\s*(?:-|–|—|to|and|until|a|à|y|e|bis)\s*((?:19|20)\d\d)\b")


def norm_marker(x: str) -> str:
    for k, rx in _MARKER_RX:
        if rx.search(G.S(x)):
            return k
    return G.S(x).strip()


def dict_extract_v3(title: str, abstract: str, d: dict | None = None) -> dict[str, list[str]]:
    """Cheap layer for the v3 facets (plus one_health derived from the other facets)."""
    text = f"{G.S(title)}. {G.S(abstract)}"
    out = {}
    for f in ("tick_stage", "tick_material", "habitat", "control_outcome", "lab_techniques"):
        out[f] = sorted(k for k, rx in _RX3[f].items() if rx.search(text))
    if "conventional_pcr" in out["lab_techniques"] and {"qpcr", "nested_pcr"} & set(out["lab_techniques"]) \
            and not re.search(r"conventional PCR|\bPCR\b(?! *-)", re.sub(r"(real-?time|nested|quantitative) PCR", "", text, flags=re.I)):
        out["lab_techniques"].remove("conventional_pcr")
    out["molecular_targets"] = sorted({k for k, rx in _MARKER_RX if rx.search(text)})
    out["study_period"] = sorted({f"{a}-{b}" for a, b in _PERIOD_RX.findall(text) if a <= b and int(b) - int(a) <= 40})
    d = d or {}
    oh = set()
    if "humans" in d.get("hosts", []) or re.search(r"\bpatients?\b|human cases?|seroprevalence in (humans|people)", text, re.I):
        oh.add("human")
    if set(d.get("hosts", [])) - {"humans"}:
        oh.add("animal")
    if re.search(r"vegetation|flagging|dragging|climate|temperature|humidity|habitat|landscape|environment(al)?\b", text, re.I) \
            or set(out["habitat"]) - {"laboratory", "clinical_setting"}:
        oh.add("environment")
    out["one_health"] = sorted(oh)
    return out


ENTITY_PROMPT_V3 = f"""You extract structured facts from tick research records for an atlas used by biologists,
public-health agencies, funders and science-of-science researchers. Each record gives a TITLE, maybe an ABSTRACT,
and maybe KEYWORDS (by the authors) and MeSH (by PubMed indexers). Texts can be in any language.
Report only what is stated about THIS study. Copy names AS WRITTEN (original language) and give an English
version in "en" (same text if already English; Latin names stay Latin). Never invent a species.

Return for each record:
- tick_mentions: every way the studied ticks are named: [{{"as_written","en","level"}}], level one of
  species | complex | genus | family | unspecified ("ticks").
- tick_stage: life stages studied, from: {", ".join(TICK_STAGES)}.
- tick_material: what part or product of the tick is studied: [{{"category","as_written","en"}}], category from:
  {", ".join(TICK_MATERIAL)} (e.g. ticks' eggs -> eggs; salivary gland transcriptome -> saliva_salivary_glands AND
  genes_genome_transcriptome; Bm86 -> proteins_peptides with as_written "Bm86").
- likely_vector: ONLY if no tick species or genus is named: [{{"name","reason"}}] the genus/species the context most
  plausibly means. Otherwise []. This is a guess, stored apart.
- pathogens: microorganisms detected, studied or tested: [{{"as_written","en"}}]. Not biocontrol agents, not background.
- other_organisms: organisms studied that are NOT ticks, pathogens or vertebrate hosts: [{{"as_written","en","kind"}}],
  kind from: mite, flea, louse, mosquito, sand_fly, biting_midge, black_fly, tsetse_fly, ked_louse_fly, other_fly,
  true_bug, bee_wasp_ant, other_insect, spider, scorpion, other_arthropod, free_living_worm (earthworms, free-living nematodes,
  planarians), helminth (parasitic worms: filariae, roundworms, hookworms, flukes, tapeworms), biocontrol_fungus, biocontrol_nematode, biocontrol_other,
  plant_source (plant used for an extract or essential oil), other.
  Group names count too ("aphids", "earthworms", "wasps"): give them with their kind.
- hosts_written: hosts sampled or studied: [{{"as_written","en"}}]; hosts: groups from: {", ".join(HOSTS)}.
- diseases: diseases studied: [{{"as_written","en"}}].
- study_countries: ISO 3166 alpha-3 codes WHERE the study was done or samples came from (not affiliations).
- study_places: finer places: [{{"as_written","en"}}].
- study_period: {{"start": year or null, "end": year or null, "as_written": "..."}} = when samples/data were collected
  (not the publication year). {{}} if not stated.
- habitat: settings where ticks/hosts/samples came from, from: {", ".join(HABITATS)}.
- molecules: named proteins, peptides, genes, antigens or other molecules studied (any organism):
  [{{"as_written","en","organism"}}] (e.g. Bm86 -> organism "Rhipicephalus microplus"; OspA -> "Borrelia burgdorferi").
- control_tools: classes from: {", ".join(CONTROL)}; actives: [{{"as_written","en"}}] active ingredients or agents.
- control_outcome: [{{"outcome","tool_or_active","value_as_written"}}], outcome from: {", ".join(CONTROL_OUTCOMES)}.
- molecular_targets: genes/markers used, as written (e.g. "16S rRNA", "COI", "gltA", "ompA", "msp4").
- lab_techniques: from: {", ".join(LAB_TECHNIQUES)}.
- methods: from: {", ".join(METHODS)}.
- one_health: sectors the study covers, from: human, animal, environment.
- relations: one object per tick-pathogen-host-place combination reported, names as written:
  {{"tick","pathogen","host","country","evidence"}} ("" for unknown parts; evidence = verbatim span).
- evidence: one verbatim span (max 30 words) supporting the most important fact.

Return ONLY a JSON array, one object per record, same order, with keys:
i, tick_mentions, tick_stage, tick_material, likely_vector, pathogens, other_organisms, hosts_written, hosts, diseases,
study_countries, study_places, study_period, habitat, control_tools, actives, control_outcome, molecular_targets,
lab_techniques, methods, one_health, molecules, relations, evidence"""


def llm_message_v3(batch: list[dict]) -> str:
    parts = []
    for i, r in enumerate(batch, 1):
        ab = G.S(r.get("abstract")) or G.S(r.get("oa_abstract")) or "[no abstract]"
        kw = G.S(r.get("kw_author"))
        mesh = G.S(r.get("kw_mesh")) if USE_MESH else ""
        parts.append(f"{i}. TITLE: {G.S(r.get('oa_title'))[:500]}\nABSTRACT: {ab[:4000]}"
                     + (f"\nKEYWORDS: {kw[:600]}" if kw else "") + (f"\nMeSH: {mesh[:800]}" if mesh else ""))
    return "Extract from each record:\n\n" + "\n\n".join(parts)


def _objs(x, keys) -> list[dict]:
    out = []
    for v in (x if isinstance(x, list) else []):
        if isinstance(v, str) and v.strip():
            v = {keys[0]: v}
        if isinstance(v, dict):
            o = {k: G.S(v.get(k)).strip() for k in keys}
            if any(o.values()):
                out.append(o)
    return _cap(out, 30)


def _ctl(x, allowed) -> list[str]:
    return sorted({v for v in (G.S(i).strip().lower().replace(" ", "_") for i in (x if isinstance(x, list) else [x] if x else []))
                   if v in allowed})


def llm_validate_v3(o: dict) -> dict | None:
    if not isinstance(o, dict):
        return None
    out = llm_validate({k: (v if k == "relations" or not (isinstance(v, list) and v and isinstance(v[0], dict)) else
                            [G.S(i.get("en") or i.get("as_written")) for i in v if isinstance(i, dict)])
                        for k, v in o.items()})
    if out is None:
        return None
    tm = _objs(o.get("tick_mentions"), ["as_written", "en", "level"])
    for t in tm:
        t["level"] = t["level"].lower() if t["level"].lower() in TICK_LEVELS else "unspecified"
    lv = _objs(o.get("likely_vector"), ["name", "reason"])
    mat = _objs(o.get("tick_material"), ["category", "as_written", "en"])
    for m in mat:
        m["category"] = m["category"].lower().replace(" ", "_")
    mat = [m for m in mat if m["category"] in TICK_MATERIAL]
    oth = _objs(o.get("other_organisms"), ["as_written", "en", "kind"])
    per = o.get("study_period") if isinstance(o.get("study_period"), dict) else {}
    def yr(v):
        m = re.search(r"(1[89]|20)\d\d", G.S(v))
        return int(m.group(0)) if m else None
    per = {"start": yr(per.get("start")), "end": yr(per.get("end")), "as_written": G.S(per.get("as_written"))[:120]}
    if per["start"] and not per["end"]:
        per["end"] = per["start"]
    co = _objs(o.get("control_outcome"), ["outcome", "tool_or_active", "value_as_written"])
    for c in co:
        c["outcome"] = c["outcome"].lower().replace(" ", "_")
    co = [c for c in co if c["outcome"] in CONTROL_OUTCOMES]
    detail = {
        "tick_mentions": tm, "likely_vector": lv, "tick_material": mat, "other_organisms": oth,
        "hosts_written": _objs(o.get("hosts_written"), ["as_written", "en"]),
        "diseases": _objs(o.get("diseases"), ["as_written", "en"]),
        "study_places": _objs(o.get("study_places"), ["as_written", "en"]),
        "actives": _objs(o.get("actives"), ["as_written", "en"]), "study_period": per, "control_outcome": co,
        "pathogens": _objs(o.get("pathogens"), ["as_written", "en"])}
    out.update(
        tick_taxa=[t["as_written"] for t in tm],
        pathogens=[p["en"] or p["as_written"] for p in detail["pathogens"]],
        tick_level=[min((t["level"] for t in tm), key=TICK_LEVELS.index)] if tm else ["none"],
        tick_stage=_ctl(o.get("tick_stage"), TICK_STAGES), tick_material=sorted({m["category"] for m in mat}),
        likely_vector=[v["name"] for v in lv], other_organisms=[x["as_written"] for x in oth],
        other_kinds=sorted({x["kind"].lower() for x in oth if x["kind"]}),
        diseases=[x["en"] or x["as_written"] for x in detail["diseases"]],
        study_period=[f"{per['start']}-{per['end']}" if per["start"] != per["end"] else str(per["start"])] if per["start"] else [],
        habitat=_ctl(o.get("habitat"), HABITATS), control_outcome=sorted({c["outcome"] for c in co}),
        molecular_targets=sorted({norm_marker(x) for x in _lst(o.get("molecular_targets"))}),
        lab_techniques=_ctl(o.get("lab_techniques"), LAB_TECHNIQUES), one_health=_ctl(o.get("one_health"), ONE_HEALTH),
        detail=detail)
    return out



# =========================================================================== v4: drivers / factors
DRIVER_CATEGORIES = [
    "temperature", "humidity_precipitation", "climate_change_general", "season_phenology", "altitude_latitude",
    "land_use_land_cover", "vegetation_habitat", "landscape_fragmentation", "urbanization",
    "host_density_wildlife", "livestock_management", "animal_movement_trade_travel", "migratory_birds",
    "human_behaviour_occupation", "socioeconomic_access", "acaricide_use_practices", "resistance_genes_mutations",
    "tick_genetics_population", "pathogen_genetics_strain", "host_immunity_genetics", "coinfection_microbiome",
    "surveillance_control_programs", "other"]
DRIVER_OUTCOMES = [
    "tick_abundance_density", "tick_activity_questing", "tick_distribution_spread", "tick_survival_development",
    "host_infestation", "pathogen_prevalence_infection", "transmission_vector_competence", "virulence_severity",
    "disease_incidence_outbreak", "acaricide_resistance", "control_failure_success", "other"]
DRIVER_DIRECTIONS = ["increase", "decrease", "no_effect", "mixed_nonlinear", "not_stated"]
DRIVER_EVIDENCE = ["measured_association", "experiment", "model_projection", "discussed_hypothesis"]
_DRIVER_RX = {
    "temperature": r"\btemperatures?\b|\bwarm(ing|er)?\b|\bheat\b|degree[- ]days|thermal",
    "humidity_precipitation": r"humidity|saturation deficit|rainfall|precipitation|\bdrought|\bmoisture|vapou?r pressure",
    "climate_general": r"climate change|climatic change|global warming|climat(e|ic) (conditions|factors|variables)",
    "season_phenology": r"\bseason(al|ality|s)?\b|phenology",
    "altitude_latitude": r"altitud|elevation|latitud|northward|upslope",
    "land_use_land_cover": r"land[- ]use|land cover|deforestation|reforestation|agricultur(al)? (expansion|land)",
    "vegetation_habitat": r"vegetation|leaf litter|\bndvi\b|habitat (type|suitability|quality)|undergrowth",
    "landscape_fragmentation": r"fragmentation|landscape (structure|configuration|heterogeneity)|edge effect",
    "urbanization": r"urbani[sz]ation|urban (expansion|green)|peri-?urban",
    "host_density_wildlife": r"(deer|host|rodent|wildlife) (density|abundance|populations?)|reservoir hosts?",
    "livestock_management": r"grazing|stocking (rate|density)|husbandry|management practices|pasture rotation",
    "animal_movement_trade_travel": r"animal movements?|livestock (trade|movement)|transhumance|\btravel(l)?(ed|ing|ers)?\b|importation|imported",
    "migratory_birds": r"migratory birds?|bird migration",
    "human_behaviour_occupation": r"occupational|outdoor (activit|work|recreation)|behavio(u)?r(al)? (factors|risk)|knowledge, attitudes",
    "socioeconomic_access": r"socio-?economic|poverty|\bincome\b|access to (care|health)",
    "acaricide_use_practices": r"(misuse|overuse|improper|under-?dos\w*)|acaricide (use|application|practices)|treatment frequency",
    "resistance_genes_mutations": r"\bkdr\b|\bmutations?\b|\bSNPs?\b|polymorphisms?|sodium channel|carboxylesterase|cytochrome P450|octopamine",
    "pathogen_genetics_strain": r"\bgenotypes?\b|\bstrains?\b|\blineages?\b|reassortant|virulence (factors|genes)",
    "host_immunity_genetics": r"\bbreeds?\b|host resistance|\bimmunity\b|immune response|bos indicus|\bzebu\b",
    "coinfection_microbiome": r"co-?infection|microbiome|microbiota|endosymbiont",
    "control_interventions_programs": r"control program(me)?s?|surveillance (system|program)|eradication",
}
_RX4 = {k: re.compile(v, re.I) for k, v in _DRIVER_RX.items()}


def dict_drivers(title: str, abstract: str) -> list[str]:
    text = f"{G.S(title)}. {G.S(abstract)}"
    return sorted(k for k, rx in _RX4.items() if rx.search(text))


_DRIVER_PROMPT = f"""- drivers: factors the record links to ticks or tick-borne disease (spread, abundance, activity, resistance,
  epidemics, virulence, infection...). One object per factor-outcome link:
  {{"factor_category","factor_as_written","factor_en","outcome","direction","evidence_type"}}
  factor_category from: {", ".join(DRIVER_CATEGORIES)};
  outcome from: {", ".join(DRIVER_OUTCOMES)};
  direction = effect of MORE of the factor on the outcome, from: {", ".join(DRIVER_DIRECTIONS)};
  evidence_type from: {", ".join(DRIVER_EVIDENCE)} (measured_association = tested on data in this study;
  experiment = manipulated; model_projection = simulated or projected; discussed_hypothesis = only discussed or suggested).
  Example: warmer temperatures increased R. sanguineus activity in a model ->
  {{"factor_category":"temperature","factor_as_written":"increased temperatures","factor_en":"increased temperatures",
  "outcome":"tick_activity_questing","direction":"increase","evidence_type":"model_projection"}}.
"""
ENTITY_PROMPT_V4 = (ENTITY_PROMPT_V3
                    .replace("and maybe KEYWORDS (by the authors) and MeSH (by PubMed indexers).",
                             "and maybe KEYWORDS (by the authors).")
                    .replace("- evidence: one verbatim span", _DRIVER_PROMPT + "- evidence: one verbatim span")
                    .replace("one_health, relations, evidence", "one_health, drivers, relations, evidence")
                    .replace("one_health, molecules, relations, evidence", "one_health, molecules, drivers, relations, evidence"))


def llm_validate_v4(o: dict) -> dict | None:
    out = llm_validate_v3(o)
    if out is None:
        return None
    ok = []
    for d in _objs(o.get("drivers"), ["factor_category", "factor_as_written", "factor_en", "outcome", "direction",
                                      "evidence_type"]):
        for k, allowed, default in (("factor_category", DRIVER_CATEGORIES, "other"),
                                    ("outcome", DRIVER_OUTCOMES, "other"),
                                    ("direction", DRIVER_DIRECTIONS, "not_stated"),
                                    ("evidence_type", DRIVER_EVIDENCE, "discussed_hypothesis")):
            v = d[k].lower().replace(" ", "_").replace("-", "_")
            d[k] = v if v in allowed else default
        if d["factor_as_written"] or d["factor_en"]:
            ok.append(d)
    out["detail"]["drivers"] = ok
    out["driver_categories"] = sorted({d["factor_category"] for d in ok})
    out["drivers"] = sorted({f"{d['factor_category']} > {d['outcome']}" for d in ok})
    return out




# =========================================================================== v5: driver categories completed
ENTITY_VERSION_V5 = "gtra-entities-pilot-v5"
DRIVER_CATEGORIES_V5 = [
    # climate and place
    "temperature", "humidity_precipitation", "climate_general", "season_phenology", "altitude_latitude", "soil_geology",
    # land and ecosystem
    "land_use_land_cover", "vegetation_habitat", "landscape_fragmentation", "urbanization", "biodiversity",
    "natural_enemies",
    # hosts and people
    "host_density_wildlife", "host_species_community", "host_traits_age_sex_condition", "host_immunity_genetics",
    "livestock_management", "animal_movement_trade_travel", "migratory_birds", "human_behaviour_occupation",
    "socioeconomic_access",
    # ticks and pathogens
    "tick_traits_life_stage", "tick_population_density", "tick_genetics_population", "pathogen_genetics_strain",
    "coinfection_microbiome", "molecular_mechanism",
    # control
    "acaricide_use_practices", "resistance_genes_mutations", "control_interventions_programs",
    "other"]
_DRIVER_ALIAS = {"climate_change_general": "climate_general", "surveillance_control_programs": "control_interventions_programs"}
_VAGUE_FACTOR = re.compile(r"^(the |other |diverse |various |several |different |some )*(ecological|environmental|biotic|"
                           r"abiotic|nutritional)?\s*(factors?|conditions?|effects?|variables?)$|^each population$|"
                           r"^(the )?(different )?(survey |study )?sites?$|^biology of ticks$|^species$|^host$|^colou?rs?$",
                           re.I)
_REMAP = [  # (regex on factor text, category) for answers filed as "other"
    (r"\bclimat", "climate_general"),
    (r"\b(age|aged|sex|female|male|body condition|condition(ed)? animals|weight of (the )?host|years? of age)", "host_traits_age_sex_condition"),
    (r"\b(breed|zebu|bos indicus|crossbred|local breeds?)\b", "host_immunity_genetics"),
    (r"\bhost species\b|\bspecies of host|host community|host range", "host_species_community"),
    (r"\b(nymphs?|larvae|adults?|developmental stage|life stage|tick genus|initial weight|engorgement)\b", "tick_traits_life_stage"),
    (r"density of the previous|number of active|tick presence|tick (density|abundance|burden)", "tick_population_density"),
    (r"\bsoils?\b|alfisol|inceptisol|geolog|hydraulic|physiographic|litholog", "soil_geology"),
    (r"\bants?\b|predat|nematod|entomopathogen|fung(i|us)|parasitoid", "natural_enemies"),
    (r"biodiversity|species richness|dilution effect", "biodiversity"),
    (r"rnai|dsrna|knock-?down|silenc|\bgene\b|\bprotein|glycan|transcript|interferon|adjuvant|proteins?$", "molecular_mechanism"),
    (r"vaccin|treatment|control (measure|program)|intervention|electromagnetic|ultra-high-frequency", "control_interventions_programs"),
    (r"climat", "climate_general"),
    (r"anthropogenic|human activit|population explosion|population growth", "human_behaviour_occupation"),
    (r"region|province|ecoregion|zone\b", "altitude_latitude"),
]
_REMAP = [(re.compile(a, re.I), b) for a, b in _REMAP]


DRIVER_LINK_TYPES = ["driver", "intervention", "mechanism"]


def driver_link_type(d: dict) -> str:
    """User decision 2026-12-02: control products/programmes and their efficacy -> "intervention" (also in the control
    facet); gene knockdown, proteins, immune molecules -> "mechanism". Both stay in the JSON, marked; the flat driver
    columns keep only ecological/epidemiological factors ("driver")."""
    c = d.get("factor_category", "")
    if c == "control_interventions_programs":
        return "intervention"
    if c == "molecular_mechanism":
        return "mechanism"
    return "driver"


def normalize_drivers(drivers: list[dict]) -> list[dict]:
    """Map old/unknown categories, re-file "other" by keywords, drop vague factors. Works on v4 and v5 answers."""
    out = []
    for d in drivers or []:
        d = dict(d)
        text = (G.S(d.get("factor_en")) or G.S(d.get("factor_as_written"))).strip()
        if not text or _VAGUE_FACTOR.match(text):
            continue
        c = _DRIVER_ALIAS.get(d.get("factor_category"), d.get("factor_category"))
        if c not in DRIVER_CATEGORIES_V5 or c == "other":
            c = next((cat for rx, cat in _REMAP if rx.search(text)), "other")
        d["factor_category"] = c
        d["link_type"] = driver_link_type(d)
        out.append(d)
    return out


ENTITY_PROMPT_V5 = (ENTITY_PROMPT_V4
                    .replace(f"factor_category from: {', '.join(DRIVER_CATEGORIES)};",
                             f"factor_category from: {', '.join(DRIVER_CATEGORIES_V5)};")
                    .replace("  Example: warmer temperatures",
                             "  Only specific factors: skip vague ones (\"ecological factors\", \"environmental conditions\", \"each population\",\n"
                             "  \"the study sites\"). Host age/sex/body condition -> host_traits_age_sex_condition; tick stage/size ->\n"
                             "  tick_traits_life_stage; gene knockdown, proteins, immune molecules -> molecular_mechanism.\n"
                             "  Example: warmer temperatures"))


def llm_validate_v5(o: dict) -> dict | None:
    out = llm_validate_v3(o)
    if out is None:
        return None
    ok = []
    for d in _objs(o.get("drivers"), ["factor_category", "factor_as_written", "factor_en", "outcome", "direction",
                                      "evidence_type"]):
        for k, allowed, default in (("factor_category", DRIVER_CATEGORIES_V5 + list(_DRIVER_ALIAS), "other"),
                                    ("outcome", DRIVER_OUTCOMES, "other"),
                                    ("direction", DRIVER_DIRECTIONS, "not_stated"),
                                    ("evidence_type", DRIVER_EVIDENCE, "discussed_hypothesis")):
            v = d[k].lower().replace(" ", "_").replace("-", "_")
            d[k] = v if v in allowed else default
        ok.append(d)
    ok = normalize_drivers(ok)
    out["detail"]["drivers"] = ok
    out["driver_categories"] = sorted({d["factor_category"] for d in ok})
    out["drivers"] = sorted({f"{d['factor_category']} > {d['outcome']}" for d in ok})
    return out



# =========================================================================== v6: regions, scope, several periods
ENTITY_VERSION_V6 = "gtra-entities-pilot-v7"     # v7: more organism kinds; group names kept
SCOPES = ["local", "national", "multi_country", "regional", "global", "not_applicable"]
REGION_TYPES = ["continent", "un_subregion", "biogeographic", "economic_political", "named_area", "global"]
_REGIONS_PROMPT = f"""- study_regions: areas larger than one country (or crossing borders) where the study was done or that its data
  cover, when stated: [{{"as_written","en","type"}}], type from: {", ".join(REGION_TYPES)}
  (e.g. "Western Palearctic" -> biogeographic; "sub-Saharan Africa" -> un_subregion; "Southeastern Europe" -> named_area;
  "worldwide" -> global). Give them EVEN IF no country is named. Not regions only used as background.
- geographic_scope: one of {", ".join(SCOPES)} (local = one site/city/province; national = one country;
  multi_country = several named countries; regional = a supra-national region; global = worldwide;
  not_applicable = lab or theory without a place).
"""
ENTITY_PROMPT_V6 = (ENTITY_PROMPT_V5
                    .replace("- study_period: {\"start\": year or null, \"end\": year or null, \"as_written\": \"...\"} = when samples/data were collected\n  (not the publication year). {} if not stated.",
                             "- study_period: LIST of periods when samples/data were collected (not the publication year):\n"
                             "  [{\"start\": year or null, \"end\": year or null, \"as_written\": \"...\"}]; one object per separate period\n"
                             "  (e.g. a 1999-2000 survey repeated in 2008-2009 -> two objects). [] if not stated.")
                    .replace("- study_places: finer places: [{\"as_written\",\"en\"}].",
                             "- study_places: finer places: [{\"as_written\",\"en\"}].\n" + _REGIONS_PROMPT.rstrip("\n"))
                    .replace("study_countries, study_places, study_period,", "study_countries, study_places, study_regions, geographic_scope, study_period,"))


ENTITY_VERSION_V8 = "gtra-entities-pilot-v8"     # v8: wider drivers, clean regions, vertebrate kind, microbes in pathogens
ENTITY_PROMPT_V8 = (ENTITY_PROMPT_V6
    .replace("  Only specific factors: skip vague ones (",
             "  Include every factor the record reports or tests as changing tick abundance, activity, survival,\n"
             "  feeding, development, distribution or habitat suitability, infection, transmission, resistance or disease\n"
             "  risk: also in lab experiments (temperature, humidity) and distribution models (climate variables,\n"
             "  scenarios). \"climatic conditions\" counts (climate_general).\n"
             "  Only specific factors: skip vague ones (")
    .replace("Give them EVEN IF no country is named. Not regions only used as background.",
             "Give them EVEN IF no country is named. Not regions only used as background.\n"
             "  Only geographic areas: not events or conditions (\"sub-Saharan drought\" is a driver, not a region);\n"
             "  \"worldwide\" / \"different parts of the world\" -> geographic_scope global, not a region.")
    .replace("plant_source (plant used for an extract or essential oil), other.",
             "plant_source (plant used for an extract or essential oil), plant (any other plant, e.g. an invasive shrub\n"
             "  as tick habitat), vertebrate (vertebrates studied that are\n"
             "  not tick hosts here, e.g. predators in a food web), other. Bacteria, viruses, protozoa and other microbes\n"
             "  ALWAYS go in pathogens (also symbionts and lab strains such as E. coli BL21), never here. Parasitic\n"
             "  worms (Dirofilaria, filariae...) go here as helminth, not in pathogens.")
    .replace("plausibly means. Otherwise []. This is a guess, stored apart.",
             "plausibly means. Otherwise []. This is a guess, stored apart. A common name that identifies a species\n"
             "  (\"winter tick\", \"brown dog tick\", \"cattle tick\") is a tick_mention, not a likely_vector."))


# v9 (2026-12-02): the closing "keys" line of v5-v8 no longer listed "drivers" (the v4 replace stopped matching when
# molecules were added), so the model mostly skipped drivers. Fixed here and checked by a test.
ENTITY_VERSION_V9 = "gtra-entities-pilot-v9"
ENTITY_PROMPT_V9 = ENTITY_PROMPT_V8.replace("lab_techniques, methods, one_health, molecules, relations, evidence",
                                            "lab_techniques, methods, one_health, molecules, drivers, relations, evidence")
llm_validate_v9 = None   # set below (same checks as v6/v8)


STUDY_DESIGNS = ["field_survey", "clinical", "lab_experiment", "control_trial", "molecular_genomic",
                 "taxonomy_morphology", "modelling_mapping", "questionnaire_kap", "review_synthesis",
                 "method_development", "other"]
_DESIGN_PROMPT = (
    "- study_design: the ONE main design of the study, from: " + ", ".join(STUDY_DESIGNS) + ".\n"
    "  field_survey = ticks/hosts/pathogens collected or observed in the field; clinical = human or animal patients\n"
    "  (case reports, case series, cohorts, surveillance, seroprevalence); lab_experiment = controlled lab work;\n"
    "  control_trial = test of an acaricide, repellent, vaccine or biocontrol agent; molecular_genomic = molecular,\n"
    "  genomic, transcriptomic or proteomic characterization as the main aim; taxonomy_morphology = species\n"
    "  description, keys, systematics; modelling_mapping = distribution/risk/population models, GIS, projections;\n"
    "  questionnaire_kap = knowledge/attitude/practice or farmer surveys; review_synthesis = review, meta-analysis,\n"
    "  checklist, bibliometrics; method_development = a new diagnostic, sampling or rearing method; other.\n"
    "- study_designs: every design used (includes study_design), same values.\n")
# v10 (2026-12-02): study design (data dictionary v0.1, clinical_case + clinical_epidemiological merged)
ENTITY_VERSION_V10 = "gtra-entities-pilot-v10"
ENTITY_PROMPT_V10 = (ENTITY_PROMPT_V9
    .replace("- one_health: sectors the study covers", _DESIGN_PROMPT + "- one_health: sectors the study covers", 1)
    .replace("lab_techniques, methods, one_health, molecules, drivers, relations, evidence",
             "lab_techniques, methods, study_design, study_designs, one_health, molecules, drivers, relations, evidence"))


def _designs(o: dict) -> tuple[str, list[str]]:
    main = G.S(o.get("study_design")).strip().lower()
    if main.startswith("clinical"):
        main = "clinical"
    allv = [G.S(x).strip().lower() for x in (o.get("study_designs") or [])]
    allv = ["clinical" if x.startswith("clinical") else x for x in allv]
    allv = [x for x in allv if x in STUDY_DESIGNS]
    main = main if main in STUDY_DESIGNS else (allv[0] if allv else "")
    if main and main not in allv:
        allv = [main] + allv
    return main, sorted(set(allv), key=allv.index)


def llm_validate_v10(o: dict) -> dict | None:
    out = llm_validate_v6(o)
    if out is None:
        return None
    main, allv = _designs(o)
    out["study_design"] = [main] if main else []
    out["study_designs"] = allv
    return out


# v11 (2026-12-02): study design judged from the title when there is no abstract; "unclear" when the title gives no
# hint; "other" = editorials, opinion, proceedings; new design social_science (user decision).
STUDY_DESIGNS_V11 = STUDY_DESIGNS[:-1] + ["social_science", "other", "unclear"]
ENTITY_VERSION_V11 = "gtra-entities-pilot-v11"
ENTITY_PROMPT_V11 = (ENTITY_PROMPT_V10
    .replace("- study_design: the ONE main design of the study, from: " + ", ".join(STUDY_DESIGNS) + ".\n",
             "- study_design: the ONE main design of the study, from: " + ", ".join(STUDY_DESIGNS_V11) + ".\n")
    .replace("  checklist, bibliometrics; method_development = a new diagnostic, sampling or rearing method; other.\n",
             "  checklist, bibliometrics; method_development = a new diagnostic, sampling or rearing method;\n"
             "  social_science = qualitative, policy, anthropology, history or economics study; other = editorial,\n"
             "  opinion, news, proceedings volume. With no abstract, judge the design from the title when it makes it\n"
             "  clear (\"Survey of ticks on goats in X\" -> field_survey; \"Ticks, vectors of zoonoses\" -> review_synthesis;\n"
             "  \"X infecting tick Y in place Z\" -> field_survey). Use unclear ONLY when the title gives no hint.\n"))


def llm_validate_v11(o: dict) -> dict | None:
    out = llm_validate_v6(o)
    if out is None:
        return None
    main = G.S(o.get("study_design")).strip().lower()
    allv = [G.S(x).strip().lower() for x in (o.get("study_designs") or [])]
    fix = lambda x: "clinical" if x.startswith("clinical") else x
    main, allv = fix(main), [fix(x) for x in allv if fix(x) in STUDY_DESIGNS_V11]
    main = main if main in STUDY_DESIGNS_V11 else (allv[0] if allv else "unclear")
    allv = [main] + [x for x in allv if x != main]
    if len(allv) > 1:                                  # unclear / other only alone
        allv = [x for x in allv if x not in ("unclear",)] or ["unclear"]
    out["study_design"] = [main]
    out["study_designs"] = list(dict.fromkeys(allv))
    return out


def _periods(x) -> list[dict]:
    items = x if isinstance(x, list) else [x] if isinstance(x, dict) else []
    out = []
    for p in items:
        if not isinstance(p, dict):
            continue
        def yr(v):
            m = re.search(r"(1[89]|20)\d\d", G.S(v))
            return int(m.group(0)) if m else None
        a, b = yr(p.get("start")), yr(p.get("end"))
        if a and not b:
            b = a
        if a and b and a > b:
            a, b = b, a
        if a:
            out.append({"start": a, "end": b, "as_written": G.S(p.get("as_written"))[:120]})
    return _cap(out, 10)


def llm_validate_v6(o: dict) -> dict | None:
    o = dict(o) if isinstance(o, dict) else o
    if not isinstance(o, dict):
        return None
    pers = _periods(o.get("study_period"))
    o["study_period"] = pers[0] if pers else {}          # v3 validator expects one object
    out = llm_validate_v5(o)
    if out is None:
        return None
    regs = _objs(o.get("study_regions"), ["as_written", "en", "type"])
    for r in regs:
        r["type"] = r["type"].lower().replace(" ", "_") if r["type"].lower().replace(" ", "_") in REGION_TYPES else "named_area"
    sc = G.S(o.get("geographic_scope")).strip().lower().replace(" ", "_").replace("-", "_")
    out["detail"]["molecules"] = _objs(o.get("molecules"), ["as_written", "en", "organism"])
    out["molecules"] = sorted({m["en"] or m["as_written"] for m in out["detail"]["molecules"]})
    out["detail"]["study_periods"] = pers
    out["detail"]["study_regions"] = regs
    out["study_period"] = sorted({f"{p['start']}-{p['end']}" if p["start"] != p["end"] else str(p["start"]) for p in pers})
    out["study_regions"] = sorted({(r["en"] or r["as_written"]) for r in regs})
    regs, sc = clean_regions(regs, sc if sc in SCOPES else "")
    out["detail"]["study_regions"] = regs
    out["study_regions"] = sorted({(r["en"] or r["as_written"]) for r in regs})
    out["geographic_scope"] = [sc] if sc in SCOPES else []
    return out


llm_validate_v8 = llm_validate_v6        # same checks; v8 changes the prompt
llm_validate_v9 = llm_validate_v6


_WORLD_RX = re.compile(r"^(the )?(whole )?(world(wide)?|global(ly)?|different parts of the world|all over the world|"
                       r"several continents|many countries)$", re.I)
_NOT_REGION_RX = re.compile(r"\b(drought|outbreak|epidemic|pandemic|season|climate|warming)\b", re.I)


def clean_regions(regs: list[dict], scope: str = "") -> tuple[list[dict], str]:
    """Regions are geographic areas: "worldwide" -> scope global (not a region); events ("sub-Saharan drought")
    are dropped from regions (they are drivers)."""
    out, world = [], False
    for r in regs or []:
        t = G.S(r.get("en") or r.get("as_written")).strip()
        if _WORLD_RX.match(t):
            world = True
            continue
        if _NOT_REGION_RX.search(t):
            continue
        out.append(r)
    if world and not out and scope in ("", "not_applicable", "regional"):
        scope = "global"
    return out, scope


def region_info(countries: list[str]) -> dict:
    """UN sub-regions and continents of the study countries (country_converter; empty if not installed)."""
    cs = [c for c in (countries or []) if re.fullmatch(r"[A-Z]{3}", G.S(c))]
    if not cs:
        return {"un_subregions": [], "continents": []}
    try:
        import country_converter as coco
        cc = coco.CountryConverter()
        sub = cc.convert(cs, src="ISO3", to="UNregion", not_found=None)
        con = cc.convert(cs, src="ISO3", to="continent", not_found=None)
        sub, con = ([sub] if isinstance(sub, str) else sub), ([con] if isinstance(con, str) else con)
        return {"un_subregions": sorted({x for x in sub if x}), "continents": sorted({x for x in con if x})}
    except Exception:
        return {"un_subregions": [], "continents": []}


# --------------------------------------------------------------------------- normalization
def _ncbi_taxid(names: list[str], api_key=None) -> pd.DataFrame:
    sess = L._session()
    rows = []
    for k, n in enumerate(names):
        p = {"db": "taxonomy", "term": f'"{n}"[Scientific Name] OR "{n}"[All Names]', "retmode": "json",
             "tool": "gtra", "email": L.EMAIL}
        if api_key:
            p["api_key"] = api_key
        j = L._get_json(sess, "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", params=p)
        if j is None:
            L._fail([n])
        ids = (j or {}).get("esearchresult", {}).get("idlist", []) if isinstance(j, dict) else []
        rows.append({"name": n, "taxid": ids[0] if len(ids) == 1 else ("" if not ids else "ambiguous:" + ",".join(ids[:3]))})
        time.sleep(0.11 if api_key else 0.35)
        if k % 200 == 0:
            print(f"  [ncbi taxonomy] {k + 1:,}/{len(names):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["name", "taxid"])


def ncbi_taxid(names, api_key=None) -> pd.DataFrame:
    """Exact-name lookup in NCBI Taxonomy (cached). Ambiguous names are kept for review."""
    return L.cached("ncbi_taxonomy", list(dict.fromkeys(G.S(n) for n in names)), lambda ks: _ncbi_taxid(ks, api_key), "name")


_BIOCONTROL = re.compile(r"^(metarhizium|beauveria|isaria|cordyceps|lecanicillium|verticillium|paecilomyces|purpureocillium|"
                         r"steinernema|heterorhabditis|bacillus thuringiensis|trichoderma)\b", re.I)
_SYNONYM_GENUS = {"Boophilus": "Rhipicephalus"}
_DROP_TAIL = re.compile(r"\b(sensu lato|lato sensu|sensu stricto|s\.\s*l\.?|s\.\s*s\.?|l\.\s*s\.?|complex|group|"
                        r"species|spp?\.?|genotypes?|agents?|isolates?|strains?|infections?|dna|rna|\d+s)\b.*$", re.I)


def norm_item(facet: str, x: str) -> str:
    x = G.S(x).strip()
    if facet in ("tick_taxa", "pathogens"):
        x = re.sub(r"\s*\([^)]*\)", " ", x)                     # subgenus, life stage, notes in brackets
        x = re.sub(r"^(novel|new|a|an|the)\s+", "", x, flags=re.I)
        cand = bool(re.match(r"candidatus\s+", x, re.I))
        x = re.sub(r"^candidatus\s+", "", x, flags=re.I)
        x = _DROP_TAIL.sub("", x).strip(" .,;-")
        parts = [p for p in x.split() if p]
        if not parts:
            return ""
        if len(parts) == 1 and re.fullmatch(r"[A-Z0-9-]{2,}", parts[0]):          # acronyms (TBEV, CCHFV) stay
            return parts[0]
        if re.fullmatch(r"[A-Za-z]{2,}", parts[0]) and (len(parts) == 1 or re.fullmatch(r"[a-z][a-z-]{2,}", parts[1].lower())):
            g = parts[0].capitalize()
            g = _SYNONYM_GENUS.get(g, g) if facet == "tick_taxa" else g
            out = g if len(parts) == 1 else f"{g} {parts[1].lower()}"     # binomial; subspecies dropped
            return ("Candidatus " + out) if cand else out
        x = " ".join(parts)
        if facet == "pathogens":                                   # virus names: map to the dictionary form
            for k, rx in _RX["pathogens_virus"].items():
                if rx.search(x):
                    return k
        return x[:1].upper() + x[1:]
    if facet == "diseases":
        for k, rx in _RX["diseases"].items():
            if rx.search(x):
                return k.lower()
        if re.fullmatch(r"lyme disease", x, re.I):
            return "lyme borreliosis"
    return x.lower() if facet != "study_countries" else x.upper()


def expand_abbrev(items, known_genera) -> list[str]:
    """'R. microplus' -> 'Rhipicephalus microplus' when one known genus starts with that letter."""
    out = []
    for it in items:
        m = re.match(r"^([A-Z])\.\s?([a-z][a-z-]+)(.*)$", G.S(it).strip())
        if m:
            g = [k for k in known_genera if k[0] == m.group(1)]
            if len(set(g)) == 1:
                it = f"{g[0]} {m.group(2)}{m.group(3)}"
        out.append(it)
    return out


def tidy(facet: str, items) -> list[str]:
    """Normalize, drop empties, and drop a bare genus when a species of that genus is also listed."""
    xs = {norm_item(facet, i) for i in items if G.S(i).strip()} - {""}
    if facet in ("tick_taxa", "pathogens"):
        species_genera = {x.split()[0] for x in xs if len(x.split()) >= 2}
        xs = {x for x in xs if not (len(x.split()) == 1 and x in species_genera)}
    return sorted(xs)


# --------------------------------------------------------------------------- pilot
def draw_pilot(scr: pd.DataFrame, n: int = 300, seed: int = 20261129) -> pd.DataFrame:
    """Included real studies, stratified by screening class x abstract present (sqrt allocation)."""
    d = scr[scr["count_as_study"].fillna(False).astype(bool)].copy()
    d["_has_abs"] = d["abstract"].fillna("").str.len() >= 100
    d["_stratum"] = d["gtra_class"].astype(str) + "|" + np.where(d["_has_abs"], "abs", "no_abs")
    sizes = d["_stratum"].value_counts()
    alloc = (np.sqrt(sizes) / np.sqrt(sizes).sum() * n).round().astype(int).clip(lower=3).clip(upper=sizes)
    while alloc.sum() > n:
        alloc[alloc.idxmax()] -= 1
    s = pd.concat([d[d["_stratum"] == k].sample(v, random_state=seed) for k, v in alloc.items() if v > 0])
    s = s.sample(frac=1, random_state=seed)
    s["_weight"] = s["_stratum"].map(sizes / alloc)
    s["record_no"] = range(1, len(s) + 1)
    return s.reset_index(drop=True)


def _dict_level(d: dict, text: str) -> str:
    names = d.get("tick_taxa", [])
    if any(len(x.split()) >= 2 for x in names):
        return "species"
    if names:
        return "genus"
    return "unspecified" if re.search(r"\bticks?\b|\bzecken?\b|carrapat|garrapat|\btiques?\b", text, re.I) else "none"



_GROUP_PATH = re.compile(r"^((human|animal|zoonotic|tick-borne|bacterial|viral|other|novel|several|various|potential)\s+)*"
                         r"(viruses?|bacteria|bacterium|spirochetes?|microorganisms?|pathogens?|protozoa|parasites?|"
                         r"microbes?|endosymbionts?|symbionts?|rickettsiae|piroplasms?|hemoparasites?|haemoparasites?|"
                         r"agents?)$", re.I)
_STAGE_WORD = re.compile(r"^(eggs?|larva[el]?|larvas|nymphs?|adults?|males?|females?|engorged females?)$", re.I)


def clean_llm_name(x: str, facet: str = "tick_taxa") -> str:
    """Tidy an LLM name before resolving: subgenus in brackets, capitals/hyphens, and misspelt genus
    ("Heamaphysalis", "Amlyomma", "ORNITHODOROS-DENMARKI", "Hya. (Hya.) dromedarii")."""
    import unicodedata
    x = unicodedata.normalize("NFKC", G.S(x))
    x = re.sub(r"[\u200b-\u200f\u2060\ufeff\u00ad]", "", x).strip()        # invisible characters
    x = re.sub(r"\s*\([A-Z][a-z]{0,12}\.?\)\s*", " ", x)                 # (Boophilus), (Hya.), (B.)
    lw = re.fullmatch(r"([a-z]+)((?: [a-z][a-z-]+)?)", x.strip())                 # "borrelia", "ixodes ricinus"
    if lw and lw.group(1).capitalize() in set(PATHOGEN_GENERA) | set(TICK_GENERA) | {"Borreliella", "Boophilus"}:
        x = lw.group(1).capitalize() + lw.group(2)
    m = re.fullmatch(r"([A-Za-z]{2,6}) virus", x.strip())                       # "Cchf virus" -> "CCHFV"
    if m and facet == "pathogens":
        x = m.group(1).upper() + "V"
    if re.fullmatch(r"[A-Z][a-z]{2,5}v", x) and facet == "pathogens":          # "Tbev" -> "TBEV"
        x = x.upper()
    m = re.fullmatch(r"([A-Z][a-z]{0,2}\.|[A-Z][a-z]+)\s+([A-Z])([a-z-]{2,})", x.strip())   # "Rh. Microplus"
    if m:
        x = f"{m.group(1)} {m.group(2).lower()}{m.group(3)}"
    m = re.fullmatch(r"([A-Z][a-z]+?)(ticks?)", x.strip())                       # "Ixodesticks"
    if m and m.group(1) in TICK_GENERA:
        x = m.group(1)
    x = re.sub(r"\s+(spp?\.?|s\.\s?l\.|sensu lato)$", "", x)
    if re.fullmatch(r"[A-Z]{3,}[- ][A-Z]{3,}", x):                  # ORNITHODOROS-DENMARKI (not acronyms like TBEV)
        x = x.replace("-", " ").lower().capitalize()
    parts = x.split()
    pool = TICK_GENERA + ["Boophilus"] if facet in ("tick_taxa", "likely_vector") else PATHOGEN_GENERA
    if len(parts) == 1 and len(parts[0]) >= 12 and parts[0][:1].isupper():    # "Boophilusdecoloratus"
        try:
            from rapidfuzz import fuzz
            best = max(((fuzz.ratio(parts[0][:len(g)].lower(), g.lower()), g) for g in pool), default=(0, ""))
            if best[0] >= 85 and len(parts[0]) - len(best[1]) >= 4:
                g = best[1]
                parts = [g, parts[0][len(g):].lower()]
                if len(parts[1]) > 8 and parts[1][: len(parts[1]) // 2] == parts[1][len(parts[1]) // 2:]:
                    parts[1] = parts[1][: len(parts[1]) // 2]              # "evertsievertsi" -> "evertsi"
        except ImportError:
            pass
    if parts and len(parts[0]) >= 5 and parts[0][:1].isupper() and not parts[0].endswith("."):
        try:
            from rapidfuzz import process, fuzz
            if parts[0] not in pool:
                hit = process.extractOne(parts[0], pool, scorer=fuzz.ratio, score_cutoff=85)
                if hit:
                    parts[0] = hit[0]
        except ImportError:
            pass
    if len(parts) >= 2 and parts[1].endswith("rixinus"):
        parts[1] = "ricinus"
    return " ".join(parts)


def _kw_text(r) -> str:
    parts = [G.S(getattr(r, "kw_author", ""))] + ([G.S(getattr(r, "kw_mesh", ""))] if USE_MESH else [])
    return "; ".join(x for x in parts if x).replace("|", "; ").replace("*", "")


def run_layers(sample: pd.DataFrame, llm: dict[str, dict] | None, resolver=None, facets=None) -> tuple[pd.DataFrame, dict]:
    """Long table: record x facet x layer -> normalized items; plus {(record_no, facet): how-named text}.
    Layers: dict (word lists), pubtator, lexicon (resolver on title+abstract), keywords (resolver + word lists on
    author keywords and MeSH), llm (names as written, resolved with the same resolver)."""
    from . import taxa_lexicon as T
    facets = facets or FACETS
    rows, detail = [], {}
    for r in sample.itertuples():
        text = f"{G.S(r.oa_title)} {G.S(r.abstract)}"
        d = dict_extract(r.oa_title, r.abstract)
        d["tick_level"] = [_dict_level(d, text)]
        d.update(dict_extract_v3(r.oa_title, r.abstract, d))
        d["driver_categories"] = [c for c in dict_drivers(r.oa_title, r.abstract)
                                  if driver_link_type({"factor_category": c}) == "driver"]
        p = pubtator_facets(getattr(r, "pt_annotations", None)) if G.S(getattr(r, "pt_annotations", "")) else None
        lo = (llm or {}).get(G.short_id(r.oa_id))
        lo = {k: list(v) for k, v in lo.items() if isinstance(v, list)} if lo is not None else None
        known = {"tick_taxa": [g for g in TICK_GENERA if re.search(rf"\b{g}\b", text)],
                 "pathogens": [g for g in PATHOGEN_GENERA if re.search(rf"\b{g}\b", text)]}
        if p is not None:
            for ab in p.pop("_abbrev", []):
                for f in ("tick_taxa", "pathogens"):
                    e = expand_abbrev([ab], known[f])[0]
                    if e != ab:
                        p[f].append(e)
        if lo is not None and "detail" in (llm or {}).get(G.short_id(r.oa_id), {}):
            dd = normalize_drivers((llm or {})[G.short_id(r.oa_id)]["detail"].get("drivers", []))
            dd = [x for x in dd if x.get("link_type", "driver") == "driver"]
            lo["driver_categories"] = sorted({x["factor_category"] for x in dd})
            lo["drivers"] = sorted({f"{x['factor_category']} > {x['outcome']}" for x in dd})
        if lo is not None:
            bio = [x for x in lo.get("pathogens", []) if _BIOCONTROL.match(G.S(x))]
            lo["pathogens"] = [x for x in lo.get("pathogens", []) if x not in bio]
            if bio:
                lo["other_organisms"] = lo.get("other_organisms", []) + bio
                if "biocontrol" not in lo.get("control_tools", []):
                    lo["control_tools"] = lo.get("control_tools", []) + ["biocontrol"]
        lex = kwl = None
        kwt = _kw_text(r)
        if resolver is not None:
            cc = (lo or {}).get("study_countries") or d.get("study_countries") or []
            year = int(r.oa_year) if pd.notna(getattr(r, "oa_year", None)) else None
            resolver.for_paper(G.short_id(r.oa_id))  # codes curated for this paper apply; those of other papers do not
            ms = resolver.resolve(r.oa_title, r.abstract, year, cc)
            sm = T.summarize(ms)
            lex = {"tick_taxa": sm["tick_taxa"], "pathogens": sm["pathogens"], "hosts": sm["hosts"],
                   "tick_level": [sm["tick_level"]], "other_organisms": sm["other_organisms"],
                   "other_kinds": sm["other_kinds"]}
            for f in ("tick_taxa", "pathogens", "hosts", "other_organisms"):
                det = [f"{m['as_written']} -> {m['name'] or m.get('kind') or '?'} ({m['level']}, {m['method']})"
                       + (f" [or: {m['candidates']}]" if m['method'].endswith('ambiguous') else "")
                       for m in ms if m["facet"] == f]
                if det:
                    detail[(r.record_no, f)] = "; ".join(dict.fromkeys(det))[:1500]
            if kwt:
                km = resolver.resolve(kwt, "", year, cc)
                ks = T.summarize(km)
                kd = dict_extract("", kwt)
                for f in ("tick_taxa", "pathogens", "other_organisms"):   # MeSH genus already covered by a species in the text
                    sp_gen = {x.split()[0] for x in sm[f] if len(x.split()) > 1}
                    ks[f] = [x for x in ks[f] if not (len(x.split()) == 1 and x in sp_gen)]
                kwl = {"tick_taxa": ks["tick_taxa"], "pathogens": ks["pathogens"], "hosts": ks["hosts"],
                       "other_organisms": ks["other_organisms"], "other_kinds": ks["other_kinds"],
                       "study_countries": kd["study_countries"], "diseases": kd["diseases"],
                       "control_tools": kd["control_tools"]}
            if lo is not None:                       # LLM names as written -> same resolver
                det0 = (llm or {}).get(G.short_id(r.oa_id), {}).get("detail", {})
                pairs = {"tick_taxa": [(t["as_written"], t.get("en", "")) for t in det0.get("tick_mentions", [])],
                         "pathogens": [(t["as_written"], t.get("en", "")) for t in det0.get("pathogens", [])],
                         "other_organisms": [(t["as_written"], t.get("en", "")) for t in det0.get("other_organisms", [])
                                             if t.get("kind") != "plant_source"]}
                for f in ("tick_taxa", "pathogens", "likely_vector", "other_organisms"):
                    res = []
                    tf = {"pathogens": "pathogens", "other_organisms": "other_organisms"}.get(f, "tick_taxa")
                    for x, en in (pairs.get(f) or [(v, "") for v in lo.get(f, [])]):
                        if (tf == "pathogens" and (_GROUP_PATH.match(G.S(x).strip()) or _GROUP_PATH.match(G.S(en).strip()))) \
                                or _STAGE_WORD.match(G.S(x).strip()):
                            continue
                        x = clean_llm_name(x, tf)
                        mm0 = resolver.resolve_name(x, year, cc)
                        if any(m["facet"] == "ignore" for m in mm0):
                            continue
                        mm = [m for m in mm0 if m["facet"] == tf]
                        if not mm and en and en != x:
                            x2 = clean_llm_name(en, tf)
                            mm = [m for m in resolver.resolve_name(x2, year, cc) if m["facet"] == tf]
                            x = x2 if mm else x
                        named = [m["name"] for m in mm if m["name"] and m["level"] in ("species", "complex", "genus")]
                        if named:
                            res += named
                        elif mm and tf == "other_organisms":     # a group with a kind (Nematoda, worms): kept
                            res += [m["name"] for m in mm if m["name"]][:1]
                        elif not mm and not re.search(r"\bticks?\b|\bmites?\b|acari", x, re.I):
                            res.append(x)                 # unknown to the lexicon: keep as written
                    lo[f] = res
                hw = [m["host_group"] for x in lo.get("hosts_written", []) for m in resolver.resolve_name(x, year, cc)
                      if m["facet"] == "hosts" and m["host_group"]]
                lo["hosts"] = sorted(set(lo.get("hosts", [])) | set(hw))
        no_dict = {"likely_vector", "other_organisms", "other_kinds", "methods", "drivers", "study_design"}
        for f in facets:
            layers = {"dict": d.get(f, []) if f not in no_dict and (f in d or f in ("tick_taxa", "pathogens", "hosts",
                                                                                     "diseases", "study_countries", "control_tools"))
                      else None,
                      "pubtator": (p or {}).get(f, []) if p is not None and f in ("tick_taxa", "pathogens", "hosts", "diseases", "control_tools") else None,
                      "lexicon": lex.get(f, []) if lex is not None and f in lex else None,
                      "keywords": kwl.get(f, []) if kwl is not None and f in kwl else None,
                      "llm": (lo or {}).get(f, []) if lo is not None and (f in lo or f in FACETS_V2) else None}
            for lay, items in layers.items():
                if items is None:
                    continue
                if f in known and lay not in ("lexicon", "keywords"):
                    items = expand_abbrev(items, known[f])
                if f in ("tick_level",):
                    its = sorted({G.S(x).strip().lower() for x in items if G.S(x).strip()})
                elif f == "tick_stage" and len(set(items) - {"not_stated"}) > 0:
                    its = sorted(set(items) - {"not_stated"})
                elif f == "molecular_targets":
                    its = sorted({norm_marker(x) for x in items if G.S(x).strip()})
                elif lay in ("lexicon", "keywords") or f in ("study_period", "study_countries", "drivers", "driver_categories"):
                    its = sorted({G.S(x) for x in items if G.S(x)})
                else:
                    its = tidy({"likely_vector": "tick_taxa", "other_organisms": "pathogens"}.get(f, f), items)
                rows.append({"record_no": r.record_no, "oa_id": r.oa_id, "facet": f, "layer": lay, "items": its})
    return pd.DataFrame(rows), detail


# --------------------------------------------------------------------------- JSON for the main dataset
_STAGE_NORM = [(re.compile(r"^eggs?$", re.I), "eggs"), (re.compile(r"^larva", re.I), "larvae"),
               (re.compile(r"^nymph", re.I), "nymphs"), (re.compile(r"^engorged", re.I), "engorged_females"),
               (re.compile(r"^adults?$", re.I), "adults"), (re.compile(r"^males?$", re.I), "males"),
               (re.compile(r"^females?$", re.I), "adults")]


def _stage_of(x: str) -> str:
    return next((v for rx, v in _STAGE_NORM if rx.search(G.S(x).strip())), "")


def record_json(row, llm_obj: dict | None, mentions: list[dict], kw_mentions: list[dict] | None,
                dict_obj: dict, lexicon_version: str = "", resolver=None, countries=None, extractor: str = "") -> dict:
    """Everything known about one record, with names as written + resolved, level, method and source.
    PRIVATE version (keeps verbatim evidence spans). Use public_json() for anything shared."""
    lo = llm_obj or {}
    det = lo.get("detail", {})
    # Pilot review (2026-12-02): word-list items the LLM did not report were mostly background mentions or parsing
    # errors (~15-20% right). With an LLM answer, categorical facets come from the LLM only; the word lists are a
    # fallback for records WITHOUT any LLM answer.
    dict_obj = dict_obj if not lo else {k: v for k, v in (dict_obj or {}).items() if k in ("molecular_targets",)}

    moved = {"molecule": {}, "stage": set(), "place": {}}      # not organisms, but information: moved, never dropped
    moved_org = {}            # organisms the LLM put in the wrong list (e.g. a mite among ticks): moved to the right one

    def _move(m_or_name, facet_to, src, written=""):
        if facet_to == "stage":
            st = _stage_of(m_or_name) or _stage_of(written)
            if st:
                moved["stage"].add(st)
        elif facet_to in ("molecule", "place"):
            e = moved[facet_to].setdefault(m_or_name, {"name": m_or_name, "as_written": [], "sources": []})
            e["as_written"] = sorted(set(e["as_written"]) | ({written} if written else set()))
            e["sources"] = sorted(set(e["sources"]) | {src})

    for src, ms in (("text", mentions), ("keywords", kw_mentions or [])):
        for m in ms:
            if m["facet"] in ("molecule", "stage", "place"):
                _move(m["name"] or m["as_written"], m["facet"], src, m["as_written"])

    def taxa(facet, llm_names):
        out = {}
        for src, ms in (("text", mentions), ("keywords", kw_mentions or [])):
            for m in ms:
                if m["facet"] != facet or m["level"] in ("family", "unspecified") and not m.get("kind"):
                    continue                        # group words set the level, they are not taxa
                if not m["name"] and not m.get("kind") and not m["method"].endswith("ambiguous"):
                    continue
                key = m["name"] or (m.get("kind") and f"[{m['kind']}]") or f"? {m['as_written']}"
                e = out.setdefault(key, {"name": m["name"], "accepted_name": m.get("accepted_name", ""),
                                         "taxid": m["taxid"], "level": m["level"],
                                         "kind": m.get("kind", ""), "host_group": m.get("host_group", ""),
                                         "as_written": [], "methods": [], "sources": [], "candidates": m["candidates"],
                                         "note": m.get("note", "")})
                if not e["name"] and e.get("kind"):
                    e["name"] = m["as_written"].strip()[:1].upper() + m["as_written"].strip()[1:]
                e["as_written"] = sorted(set(e["as_written"]) | {m["as_written"]})
                e["methods"] = sorted(set(e["methods"]) | {m["method"]})
                e["sources"] = sorted(set(e["sources"]) | {src})
        year = int(row.oa_year) if pd.notna(getattr(row, "oa_year", None)) else None
        for n in llm_names:                         # LLM names as written -> same resolver, merged with the text
            n, en, lkind = (tuple(n) + ("", ""))[:3] if isinstance(n, tuple) else (n, "", "")
            if _STAGE_WORD.match(n.strip()):
                _move(n, "stage", "llm", n)
                continue
            if facet == "pathogens" and (_GROUP_PATH.match(n.strip()) or _GROUP_PATH.match(G.S(en).strip())):
                continue
            nc = clean_llm_name(n, facet)
            mv = [m for m in (resolver.resolve_name(nc, None, countries) if resolver else [])
                  if m["facet"] in ("molecule", "stage", "place")]
            if mv:
                for m in mv:
                    _move(m["name"] or m["as_written"], m["facet"], "llm", n)
                continue
            allm = resolver.resolve_name(nc, year, countries) if resolver else []
            if any(m["facet"] == "ignore" for m in allm):
                continue                            # you decided this is not a name ("three genera")
            ms = [m for m in allm if m["facet"] == facet]
            if not ms and en and en != n and resolver:
                allm = resolver.resolve_name(clean_llm_name(en, facet), year, countries)
                ms = [m for m in allm if m["facet"] == facet]
            other = [m for m in allm if m["facet"] in ("tick_taxa", "pathogens", "other_organisms", "hosts")
                     and m["facet"] != facet and (m["name"] or m.get("kind"))]
            if not ms and other:             # known as another kind of organism: moved to that list, never kept here
                for m in other:
                    moved_org.setdefault(m["facet"], []).append(dict(m, as_written=n))
                continue
            named = [m for m in ms if m["name"] and m["level"] in ("species", "complex", "genus")]
            if facet == "other_organisms" and not named and (ms or lkind):
                # a group of organisms ("worms", "aphids") is information: kept with its kind
                kd = next((m.get("kind") for m in ms if m.get("kind")), "") or lkind
                key = next((k for k, v in out.items() if v.get("kind") == kd and not v.get("taxid")), None) \
                    or (en or n)
                e = out.setdefault(key, {"name": en or n, "taxid": None, "level": "unspecified", "kind": kd,
                                         "host_group": "", "as_written": [], "methods": ["group_word"], "sources": [],
                                         "candidates": "", "note": "group of organisms"})
                e["as_written"] = sorted(set(e["as_written"]) | {n})
                e["sources"] = sorted(set(e["sources"]) | {"llm"})
                continue
            if not named and (ms or re.search(r"\bticks?\b|\bmites?\b|acari", n, re.I)):
                continue                            # group word: informs the level, not a taxon
            for m in named or [None]:
                key = m["name"] if m else n
                e = out.setdefault(key, {"name": key, "accepted_name": (m or {}).get("accepted_name", ""),
                                         "taxid": m["taxid"] if m else None, "level": m["level"] if m else "",
                                         "kind": (m or {}).get("kind", ""), "host_group": (m or {}).get("host_group", ""),
                                         "as_written": [], "methods": [], "sources": [], "candidates": "",
                                         "note": "" if m else "not in lexicon (kept as written by the LLM)"})
                if not m and en and en != n:
                    e["name"], e["note"] = en, f"not in lexicon; English from the LLM (written: {n})"
                if not e.get("kind") and lkind:
                    e["kind"] = lkind                # the lexicon has no kind: the LLM estimate is kept
                e["as_written"] = sorted(set(e["as_written"]) | {n})
                e["sources"] = sorted(set(e["sources"]) | {"llm"})
        vals = list(out.values())
        sp = {}                                   # a bare genus folds into its species (any source)
        for e in vals:
            if e["name"] and len(e["name"].split()) > 1:
                sp.setdefault(e["name"].split()[0], []).append(e)
        keep = []
        for e in vals:
            g = e["name"]
            if g and len(g.split()) == 1 and g in sp:
                for t in sp[g]:
                    t["sources"] = sorted(set(t["sources"]) | set(e["sources"]))
                    t["as_written"] = sorted(set(t["as_written"]) | set(e["as_written"]))
                continue
            keep.append(e)
        for e in keep:          # studied = the LLM reports it; mentioned = only found in the text (often background)
            e["role"] = ("studied" if "llm" in e["sources"] else "mentioned") if lo else "found"
        return keep

    tick_levels = [m["level"] for m in list(mentions) + list(kw_mentions or []) if m["facet"] == "tick_taxa"] \
        + lo.get("tick_level", [])
    j = {
        "schema": "gtra-entities-2", "extractor": extractor or lo.get("_version") or (ENTITY_VERSION_V6 if "molecules" in det or "study_regions" in det
                                                     else ENTITY_VERSION_V4 if "drivers" in det else ENTITY_VERSION_V3), "lexicon": lexicon_version,
        "language": G.S(getattr(row, "oa_language", "")),
        "inputs": {"title": bool(G.S(row.oa_title)), "abstract": len(G.S(row.abstract)) >= 100,
                   "author_keywords": bool(G.S(getattr(row, "kw_author", ""))), "mesh_used": USE_MESH and bool(G.S(getattr(row, "kw_mesh", "")))},
        "ticks": {
            "level": min(tick_levels, key=lambda x: TICK_LEVELS.index(x) if x in TICK_LEVELS else 9) if tick_levels else "none",
            "taxa": taxa("tick_taxa", [(t["as_written"], t.get("en", "")) for t in det.get("tick_mentions", [])] or lo.get("tick_taxa", [])),
            "groups_mentioned": sorted({m["name"] for m in mentions if m["facet"] == "tick_taxa" and m["level"] in ("family", "unspecified") and m["name"]}),
            "stages": (lambda st: sorted(st - {"not_stated"}) if st - {"not_stated"} else ["not_stated"] if st else [])(
                set(lo.get("tick_stage", [])) or set(dict_obj.get("tick_stage", []))),
            "material": det.get("tick_material", []) or [{"category": c} for c in dict_obj.get("tick_material", [])],
            "likely_vector": [dict(v, genus=G.S(v.get("name")).split()[0] if G.S(v.get("name")) else "",
                                   status="inferred, not stated") for v in det.get("likely_vector", [])]},
        "pathogens": [dict(t, group=pathogen_group(t["name"], t.get("taxid"), t.get("kind", "")))
                      for t in taxa("pathogens", [(p["as_written"], p.get("en", "")) for p in det.get("pathogens", [])]
                                    or lo.get("pathogens", []))],
        "other_organisms": taxa("other_organisms", [(x["as_written"], x.get("en", ""), G.S(x.get("kind")).lower())
                                                     for x in det.get("other_organisms", [])
                                                     if x.get("kind") != "plant_source"] or lo.get("other_organisms", [])) + [
            {"name": x.get("en") or x["as_written"], "kind": x.get("kind", ""), "as_written": [x["as_written"]],
             "sources": ["llm"]} for x in det.get("other_organisms", []) if x.get("kind") == "plant_source"],
        "hosts": {"groups": sorted(set(lo.get("hosts", [])) if lo else
                                   {m["host_group"] for m in mentions if m["facet"] == "hosts" and m["host_group"]}),
                  "taxa": taxa("hosts", [(x["as_written"], x.get("en", "")) for x in det.get("hosts_written", [])]),
                  "as_written": det.get("hosts_written", [])},
        "diseases": det.get("diseases", []) or [{"en": x} for x in dict_obj.get("diseases", [])],
        "geography": (lambda cs, rg: {"countries": cs, "places": det.get("study_places", []),
                                      "regions": rg[0], **region_info(cs),
                                      "scope": rg[1]})(
            sorted(set(lo.get("study_countries", [])) or set(dict_obj.get("study_countries", []))),
            clean_regions(det.get("study_regions", []), (lo.get("geographic_scope") or [""])[0])),
        "study_period": det.get("study_period") or {},
        "study_periods": det.get("study_periods") or ([det["study_period"]] if det.get("study_period") else []),
        "habitat": sorted(set(lo.get("habitat", [])) or set(dict_obj.get("habitat", []))),
        "control": {"tools": sorted(set(lo.get("control_tools", [])) | set(dict_obj.get("control_tools", []))),
                    "actives": det.get("actives", []), "outcomes": det.get("control_outcome", [])},
        "molecular": {"targets": sorted({norm_marker(x) for x in set(lo.get("molecular_targets", [])) | set(dict_obj.get("molecular_targets", []))}),
                      "techniques": sorted(set(lo.get("lab_techniques", [])) or set(dict_obj.get("lab_techniques", [])))},
        "methods": lo.get("methods", []),
        "study_design": (lo.get("study_design") or [""])[0],
        "study_designs": lo.get("study_designs", []),
        "one_health": sorted(set(lo.get("one_health", [])) or set(dict_obj.get("one_health", []))),
        "drivers": normalize_drivers(det.get("drivers", [])),
        "molecules": [{"name": G.S(x.get("en") or x.get("as_written")), "as_written": [G.S(x.get("as_written"))],
                       "organism": G.S(x.get("organism")), "sources": ["llm"]}
                      for x in det.get("molecules", []) if G.S(x.get("as_written"))],
        "relations": lo.get("relations", []),
        "evidence": lo.get("evidence", ""),
    }
    for f, ms in moved_org.items():
        target = {"tick_taxa": j["ticks"]["taxa"], "pathogens": j["pathogens"], "other_organisms": j["other_organisms"],
                  "hosts": j["hosts"]["taxa"]}[f]
        names = {t.get("name") for t in target}
        for m in ms:
            key = m["name"] or f"[{m.get('kind')}]"
            if key in names:
                continue
            names.add(key)
            target.append({"name": m["name"], "taxid": m["taxid"], "level": m["level"], "kind": m.get("kind", ""),
                           "host_group": m.get("host_group", ""), "as_written": [m["as_written"]], "methods": [m["method"]],
                           "sources": ["llm"], "candidates": "", "role": "studied",
                           "note": "moved: the LLM listed it under another facet"})
            if f == "hosts" and m.get("host_group"):
                j["hosts"]["groups"] = sorted(set(j["hosts"]["groups"]) | {m["host_group"]})
    raw = [o for o in j["other_organisms"] if o.get("kind") == "plant_source" and "methods" not in o]   # LLM-only rows
    found = [t for t in j["other_organisms"] if "methods" in t]
    for o in raw:                             # the LLM plant source + the same plant found by name: one entry
        o["role"] = "studied"
        w = {G.S(o["name"]).lower()} | {G.S(x).lower() for x in o.get("as_written", [])}
        ow = " ".join(w)
        twin = [t for t in found if t.get("kind") in ("", None, "plant_source") and
                (({G.S(t["name"]).lower()} | {G.S(x).lower() for x in t.get("as_written", [])}) & w
                 or G.S(t["name"]).lower() in ow or any(G.S(x).lower() in ow for x in t.get("as_written", [])))]
        for t in twin:
            t["kind"] = "plant_source"
            t["sources"] = sorted(set(t.get("sources", [])) | {"llm"})
            t["role"] = "studied"
        if twin:
            j["other_organisms"].remove(o)
    keep_p = []                               # parasitic worms are not microbes: moved to other organisms
    for t in j["pathogens"]:
        if HELMINTH_RX.search(G.S(t.get("name"))):
            j["other_organisms"].append(dict(t, kind="helminth", note="moved from pathogens (parasitic worm)"))
            j["other_organisms"][-1].pop("group", None)
        else:
            keep_p.append(t)
    j["pathogens"] = keep_p
    keep_h, grp = [], set(j["hosts"]["groups"])       # host words the LLM wrote ("rodents", "febrile patients"):
    for t in j["hosts"]["taxa"]:                      # a group word adds its group; a named species stays a taxon
        if TX.GENERIC_HOST_RX.match(G.S(t.get("name"))) and not t.get("taxid"):
            g = next((g for g, rx in HOSTS.items() if re.search(rx, G.S(t.get("name")), re.I)), "")
            if g:
                grp.add(g)
            continue                                  # "Animal", "Livestock": the paper's groups already say it
        if t.get("taxid") or re.fullmatch(r"[A-Z][a-z]+( [a-z-]+){0,2}( sp+\.)?", G.S(t.get("name"))):
            if not t.get("taxid") and not t.get("host_group"):     # "Holstein cows", "Fulbe ewes": a breed
                g = next((g for g, rx in HOSTS.items() if re.search(rx, G.S(t.get("name")), re.I)), "")
                if g:
                    t["host_group"], t["level"], t["note"] = g, "breed", "breed or local name"
                    grp.add(g)
            keep_h.append(t)
            continue
        g = next((g for g, rx in HOSTS.items() if re.search(rx, G.S(t.get("name")), re.I)), "")
        if not g and re.search(r"\b(people|persons|residents|campers|soldiers|workers|cases)\b", G.S(t.get("name")), re.I):
            g = "humans"
        if g:
            grp.add(g)
    j["hosts"]["taxa"], j["hosts"]["groups"] = keep_h, sorted(grp)
    named_ticks = [t for t in j["ticks"]["taxa"] if t.get("role") == "studied" and t.get("level") in
                   ("species", "complex", "genus") and t.get("confirmed_tick", True)]
    if named_ticks:                           # a guess is only for records where no tick is named
        j["ticks"]["likely_vector"] = []
    for t in j["ticks"]["taxa"]:              # a tick name kept as written must at least have a tick genus
        if "not in lexicon" in (t.get("note") or ""):
            g = clean_llm_name(t["name"]).split()[0] if t["name"] else ""
            t["confirmed_tick"] = g in TICK_GENERA + ["Boophilus"] or bool(re.fullmatch(r"[A-Z][a-z]{0,2}\.", g))
    have = {m["name"].lower() for m in j["molecules"]}
    j["molecules"] += [dict(v, organism="") for k, v in moved["molecule"].items() if k.lower() not in have]
    j["ticks"]["stages"] = sorted((set(j["ticks"]["stages"]) - {"not_stated"}) | moved["stage"]) or j["ticks"]["stages"]
    j["geography"]["places"] = j["geography"].get("places", []) + [
        {"as_written": (v["as_written"] or [k])[0], "en": k, "source": "moved"} for k, v in moved["place"].items()]
    return j


def public_json(j: dict) -> dict:
    """Shareable version: no verbatim text spans from abstracts (evidence, relation evidence, value_as_written)."""
    import copy
    k = copy.deepcopy(j)
    k.pop("evidence", None)
    for r in k.get("relations", []):
        r.pop("evidence", None)
    for o in k.get("control", {}).get("outcomes", []):
        o.pop("value_as_written", None)
    for d in k.get("drivers", []):
        d.pop("factor_as_written", None)      # keep the English wording only
    k.get("study_period", {}).pop("as_written", None)
    for p in k.get("study_periods", []):
        p.pop("as_written", None)
    return k


def flat_columns(j: dict) -> dict:
    """A few flat columns for filtering, next to the JSON column."""
    jn = lambda xs: "|".join(sorted({x for x in xs if x}))
    sp = j.get("study_period") or {}
    return {
        "ent_tick_level": j["ticks"]["level"],
        "ent_tick_taxa": jn(t["name"] for t in j["ticks"]["taxa"] if t["name"] and t.get("role") != "mentioned"
                            and t.get("confirmed_tick", True)),
        "ent_tick_stages": jn(j["ticks"]["stages"]),
        "ent_tick_material": jn(m.get("category", "") for m in j["ticks"]["material"]),
        "ent_pathogens": jn(t["name"] for t in j["pathogens"] if t["name"] and t.get("role") != "mentioned"),
        "ent_pathogens_tick_borne": jn(t["name"] for t in j["pathogens"] if t["name"] and t.get("group") == "tick_borne"
                                      and t.get("role") != "mentioned"),
        "ent_other_kinds": jn(t.get("kind", "") for t in j["other_organisms"] if t.get("role") != "mentioned"),
        "ent_host_groups": jn(j["hosts"]["groups"]),
        "ent_countries": jn(j["geography"]["countries"]),
        "ent_study_start": min([p["start"] for p in j.get("study_periods", []) if p.get("start")] or [sp.get("start")]),
        "ent_study_end": max([p["end"] for p in j.get("study_periods", []) if p.get("end")] or [sp.get("end")],
                             key=lambda x: x or 0),
        "ent_regions": jn(r.get("en") or r.get("as_written", "") for r in j["geography"].get("regions", [])),
        "ent_un_subregions": jn(j["geography"].get("un_subregions", [])),
        "ent_continents": jn(j["geography"].get("continents", [])),
        "ent_scope": j["geography"].get("scope", ""),
        "ent_habitat": jn(j["habitat"]),
        "ent_control_tools": jn(j["control"]["tools"]),
        "ent_control_outcomes": jn(o.get("outcome", "") for o in j["control"]["outcomes"]),
        "ent_molecular_targets": jn(j["molecular"]["targets"]),
        "ent_study_design": j.get("study_design", ""),
        "ent_study_designs": jn(j.get("study_designs", [])),
        "ent_one_health": jn(j["one_health"]),
        "ent_molecules": jn(m.get("name", "") for m in j.get("molecules", [])),
        "ent_driver_categories": jn(d.get("factor_category", "") for d in j.get("drivers", [])
                                    if d.get("link_type", "driver") == "driver"),
        "ent_drivers": jn(f"{d.get('factor_category')}>{d.get('outcome')}:{d.get('direction')}" for d in j.get("drivers", [])
                          if d.get("link_type", "driver") == "driver"),
        "ent_intervention_links": jn(f"{d.get('factor_en')}>{d.get('outcome')}:{d.get('direction')}"
                                     for d in j.get("drivers", []) if d.get("link_type") == "intervention"),
        "ent_mechanism_links": jn(f"{d.get('factor_en')}>{d.get('outcome')}:{d.get('direction')}"
                                  for d in j.get("drivers", []) if d.get("link_type") == "mechanism"),
    }


def write_pilot_sheet(sample: pd.DataFrame, layers: pd.DataFrame, path, detail: dict | None = None) -> None:
    """One row per record x facet. 'candidates' = union of all layers (tagged); 'gold' starts as
    that union: delete wrong items, add missing ones (separate with ';')."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "coding"
    ws.append(["record_no", "oa_id", "facet", "title", "abstract", "candidates (layer tags)", "gold  (edit me; ';' separated)", "memo",
               "how it is named in the text (lexicon)", "checked (x)"])
    grey = PatternFill("solid", fgColor="F2F2F2")
    for r in sample.itertuples():
        sub = layers[layers["record_no"] == r.record_no]
        for k, f in enumerate(FACETS):
            items = {}
            for x in sub[sub["facet"] == f].itertuples():
                for it in x.items:
                    items.setdefault(it, []).append(x.layer)
            cand = "; ".join(f"{it} [{','.join(sorted(v))}]" for it, v in sorted(items.items()))
            gold = "; ".join(sorted(items))
            if f == "tick_level":                     # one value: start from the finest level any layer found
                gold = min(items, key=lambda x: TICK_LEVELS.index(x) if x in TICK_LEVELS else 9) if items else "none"
            ws.append([int(r.record_no), r.oa_id, f, G.S(r.oa_title) if k == 0 else "",
                       (G.S(r.abstract)[:3500] + (f"\n\nAUTHOR KEYWORDS: {_kw_text(r)[:800]}" if _kw_text(r) else ""))
                       if k == 0 else "", cand, gold, "",
                       (detail or {}).get((r.record_no, f), ""), ""])
            if r.record_no % 2 == 0:
                for c in ws[ws.max_row]:
                    c.fill = grey
    for i, w in enumerate([8, 13, 15, 40, 80, 45, 45, 25, 60, 9], 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    for c in ws[1]:
        c.font = Font(bold=True)
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "F2"
    key = wb.create_sheet("key_do_not_open")
    key.append(["record_no", "oa_id", "_stratum", "_weight"])
    for _, r in sample.iterrows():
        key.append([int(r["record_no"]), r["oa_id"], r["_stratum"], float(r["_weight"])])
    key.sheet_state = "hidden"
    leg = wb.create_sheet("lists")
    from .taxa_lexicon import OTHER_KINDS
    lists = {"hosts (groups)": list(HOSTS), "control_tools": list(CONTROL), "methods": METHODS, "study_design": STUDY_DESIGNS_V11,
             "tick_level": TICK_LEVELS, "tick_stage": TICK_STAGES, "tick_material": TICK_MATERIAL,
             "other_kinds": sorted(set(OTHER_KINDS) | {"other_arthropod", "other_insect", "bee_wasp_ant", "worm", "helminth",
                                                        "biocontrol_other", "plant_source", "other"}),
             "habitat": HABITATS, "control_outcome": CONTROL_OUTCOMES, "lab_techniques": LAB_TECHNIQUES,
             "one_health": ONE_HEALTH, "driver_categories": DRIVER_CATEGORIES_V5, "driver outcomes": DRIVER_OUTCOMES,
             "driver direction": DRIVER_DIRECTIONS, "driver evidence": DRIVER_EVIDENCE,
             "geographic_scope": SCOPES, "region types": REGION_TYPES}
    leg.append(list(lists))
    for row in range(max(len(v) for v in lists.values())):
        leg.append([v[row] if row < len(v) else "" for v in lists.values()])
    leg.append([])
    leg.append(["likely_vector = a GUESS from context, only when the text names no tick; keep it only if you agree"])
    wb.save(path)


def score_pilot(path, layers: pd.DataFrame, only_edited: bool = True) -> pd.DataFrame:
    """Precision / recall / F1 per facet and layer against your gold lists (micro-averaged over items).
    only_edited=True (default): score only rows you checked: an 'x' in "checked", a changed gold cell, or a memo.
    Code in parts; untouched rows never count."""
    c = pd.read_excel(path, sheet_name="coding").fillna("")
    c["gold_set"] = c.iloc[:, 6].map(lambda s: {x.strip() for x in str(s).split(";") if x.strip()})
    if only_edited:
        cand = c.iloc[:, 5].map(lambda s: {re.sub(r"\s*\[[^\]]*\]$", "", x).strip() for x in str(s).split(";") if x.strip()})
        chk = c.iloc[:, 9].astype(str).str.strip().ne("") if c.shape[1] > 9 else False
        keep = (c["gold_set"] != cand) | c.iloc[:, 7].astype(str).str.strip().ne("") | chk
        lvl = c["facet"].eq("tick_level")              # tick_level gold is pre-filled with the finest candidate
        pre = cand.map(lambda xs: min(xs, key=lambda x: TICK_LEVELS.index(x) if x in TICK_LEVELS else 9) if xs else "none")
        keep = keep & ~lvl | lvl & (chk | c.iloc[:, 7].astype(str).str.strip().ne("") |
                                     c.iloc[:, 6].astype(str).str.strip().ne(pre))
        c = c[keep]
        print(f"scoring {len(c)} checked rows in {c['record_no'].nunique()} records")
    rows = []
    for (f, lay), g in layers.groupby(["facet", "layer"]):
        m = g.merge(c[["record_no", "facet", "gold_set"]], on=["record_no", "facet"])
        if m.empty:
            continue
        nf = "tick_taxa" if f == "likely_vector" else f
        norm = lambda s: {norm_item(nf, x) for x in s} - {""}
        tp = sum(len(norm(a) & norm(b)) for a, b in zip(m["items"], m["gold_set"]))
        fp = sum(len(norm(a) - norm(b)) for a, b in zip(m["items"], m["gold_set"]))
        fn = sum(len(norm(b) - norm(a)) for a, b in zip(m["items"], m["gold_set"]))
        p = tp / (tp + fp) if tp + fp else np.nan
        r = tp / (tp + fn) if tp + fn else np.nan
        rows.append({"facet": f, "layer": lay, "records": m["record_no"].nunique(), "gold_items": tp + fn,
                     "precision": round(p, 3), "recall": round(r, 3),
                     "f1": round(2 * p * r / (p + r), 3) if p + r else np.nan})
    if not rows:
        print("nothing coded yet (only_edited=True found no edited row)")
        return pd.DataFrame(columns=["facet", "layer", "records", "gold_items", "precision", "recall", "f1"])
    out = pd.DataFrame(rows).sort_values(["facet", "layer"])
    print(out.to_string(index=False))
    return out


# --------------------------------------------------------------------------- curation of unresolved names
_DIVISION_FACET = [  # NCBI esummary "division" -> facet
    (r"bacteria|proteobacteria|firmicutes|actinobacteria|bacteroidetes|spirochetes|chlamydiae|tenericutes|"
     r"cyanobacteria|viruses|phages|apicomplexans|kinetoplastids|protists|other eukaryotes|"
     r"fungi|euglenozoans", "pathogens"),
    (r"nematodes|flatworms|annelids", "other_organisms"),
    (r"mammals|rodents|primates|birds|reptiles|amphibians|vertebrates", "hosts"),
    (r"insects|arachnids|crustaceans|invertebrates|plants", "other_organisms"),
]


def _facet_from_ncbi(div: str, sci: str) -> str:
    g = G.S(sci).split()[0] if G.S(sci) else ""
    if g in TICK_GENERA:
        return "tick_taxa"
    for rx, f in _DIVISION_FACET:
        if re.search(rx, G.S(div), re.I):
            return f
    return ""


# Tick-borne microbes GBIF misclassifies (homonyms: "Theileria" also names an animal genus) or leaves without a
# kingdom ("Babesia", "Coxiella", "Cytauxzoon"): always pathogens.
GBIF_PATHOGEN_GENERA = {"Theileria", "Babesia", "Cytauxzoon", "Hepatozoon", "Rangelia", "Hemolivia", "Coxiella",
                        "Francisella", "Bartonella", "Anaplasma", "Ehrlichia", "Rickettsia", "Borrelia", "Borreliella",
                        "Neoehrlichia", "Candidatus Neoehrlichia", "Midichloria", "Wolbachia", "Rickettsiella",
                        "Arsenophonus", "Spiroplasma", "Leishmania", "Trypanosoma"}


def _facet_from_gbif(r) -> str:
    """Same facets as _facet_from_ncbi, from the GBIF classification ('' when GBIF gives no kingdom: ambiguous)."""
    g = lambda c: G.S(r.get(c) if isinstance(r, dict) else getattr(r, c, ""))
    name = g("gbif_name") or g("canonical")
    genus = g("genus") or (name.split()[0] if name else "")
    if g("order") == "Ixodida" or genus in TICK_GENERA:
        return "tick_taxa"
    if genus in GBIF_PATHOGEN_GENERA:
        return "pathogens"
    if not g("kingdom"):
        return ""
    if g("kingdom") in ("Bacteria", "Archaea", "Viruses", "Protozoa", "Chromista", "Fungi") or \
            g("phylum") in ("Apicomplexa", "Euglenozoa"):
        return "pathogens"
    if g("phylum") == "Chordata":
        return "hosts"
    if g("kingdom") in ("Animalia", "Plantae"):
        return "other_organisms"
    return ""


_GBIF_RANK = {"species": "species", "subspecies": "species", "variety": "species", "form": "species", "genus": "genus",
              "family": "family"}


def gbif_exact(r, name: str) -> bool:
    """A GBIF hit good enough to accept without you: exact match of the name itself, accepted or synonym (not
    doubtful), at species / genus rank."""
    g = lambda c: G.S(r.get(c) if isinstance(r, dict) else getattr(r, c, ""))
    return (g("match_type") == "EXACT" and g("canonical").lower() == G.S(name).lower() and g("gbif_name") != ""
            and g("status") not in ("DOUBTFUL", "") and g("rank") in _GBIF_RANK and _facet_from_gbif(r) != "")


def unresolved_names(layers: pd.DataFrame, resolver, facets=("tick_taxa", "pathogens", "other_organisms")) -> pd.DataFrame:
    """Every name (any layer, or your gold list) that the resolver still cannot place, after automatic cleaning."""
    rows = []
    for (f, _), g in layers[layers["facet"].isin(facets)].groupby(["facet", "layer"]):
        for items in g["items"]:
            for x in items:
                rows.append((f, G.S(x)))
    seen, out = set(), []
    for f, x in rows:
        if (f, x) in seen or not x:
            continue
        seen.add((f, x))
        if (f == "pathogens" and _GROUP_PATH.match(x)) or _STAGE_WORD.match(x):
            continue
        c = clean_llm_name(x, f)
        ms = [m for m in resolver.resolve_name(c) if m["facet"] in (f, "tick_taxa", "pathogens", "other_organisms", "hosts",
                                                                     "ignore", "molecule", "stage", "place")
              and (m["name"] or m.get("kind") or m["facet"] == "ignore")]
        if not ms and not any(m["facet"] == "ignore" for m in resolver.resolve_name(c)):
            out.append({"facet": f, "found_as": x, "cleaned": c, "need": "name", "known_as": ""})
        elif f == "other_organisms":           # known organism, but no kind yet -> the LLM estimates it (stored once)
            oo = [m for m in ms if m["facet"] == "other_organisms" and m["name"]]
            if oo and not any(m.get("kind") for m in oo):
                out.append({"facet": f, "found_as": x, "cleaned": c, "need": "kind", "known_as": oo[0]["name"]})
    return pd.DataFrame(out, columns=["facet", "found_as", "cleaned", "need", "known_as"])


def curation_queue(unres: pd.DataFrame, ncbi: pd.DataFrame, gbif: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per unresolved name with an automatic suggestion. You only fill `decision`:
    accept (use the suggestion) | edit (your own name/facet in the edit columns) | ignore (not a taxon) | skip.
    Names NCBI does not know are looked up in GBIF (`gbif`, from lookups.gbif_names): an exact GBIF match in the
    right facet is accepted automatically; a close (fuzzy) match is only suggested."""
    q = unres.merge(ncbi.rename(columns={"query": "cleaned"}), on="cleaned", how="left").fillna("")
    if "alternatives" not in q:
        q["alternatives"] = ""
    for i, r in q.iterrows():                       # homonyms (Bacillus: bacteria vs stick insects): pick the facet's one
        alts = [a.split("|") for a in G.S(r["alternatives"]).split(";") if a.count("|") == 3]
        fit = [a for a in alts if _facet_from_ncbi(a[1], a[0]) == r["facet"] and a[0].lower() == G.S(r["cleaned"]).lower()]
        fit.sort(key=lambda a: a[2] in ("subgenus", "no rank", "clade"))
        if fit:
            q.loc[i, ["sci_name", "division", "rank", "taxid"]] = fit[0]
            q.loc[i, "n_hits"] = len(fit)
    q["suggested_facet"] = [_facet_from_ncbi(d, n) if t else "" for d, n, t in zip(q["division"], q["sci_name"], q["taxid"])]
    q["suggested_name"] = q["sci_name"]
    q["suggested_level"] = q["rank"].map(lambda r: {"species": "species", "subspecies": "species", "isolate": "species",
                                                     "no rank": "species", "genus": "genus", "family": "family"}.get(r, r))
    q["source"] = np.where(q["taxid"].astype(str).ne(""), "ncbi_online", "none")
    nh = pd.to_numeric(q["n_hits"], errors="coerce").fillna(0)
    q["auto_accept"] = q["source"].eq("ncbi_online") & nh.eq(1) & q["suggested_facet"].eq(q["facet"]) & \
        q["sci_name"].str.lower().eq(q["cleaned"].str.lower())
    q["gbif_key"] = ""
    if gbif is not None and len(gbif):
        gb = gbif.drop_duplicates("query").set_index("query")
        for i, r in q[q["source"].eq("none")].iterrows():
            if r["cleaned"] not in gb.index:
                continue
            h = gb.loc[r["cleaned"]].to_dict()
            ok_exact = gbif_exact(h, r["cleaned"])
            ok_close = (G.S(h.get("match_type")) == "FUZZY" and int(h.get("confidence") or 0) >= 90
                        and G.S(h.get("rank")) in _GBIF_RANK and G.S(h.get("gbif_name")) != "")
            if not (ok_exact or ok_close):
                continue
            fct = _facet_from_gbif(h)
            q.loc[i, ["suggested_name", "suggested_facet", "suggested_level", "gbif_key", "rank"]] = [
                h["gbif_name"], fct, _GBIF_RANK.get(G.S(h.get("rank")), "species"), G.S(h.get("gbif_key")), h.get("rank")]
            q.loc[i, "source"] = "gbif" if ok_exact else "gbif_fuzzy"
            q.loc[i, "auto_accept"] = bool(ok_exact and fct == r["facet"])
    if "need" not in q:
        q["need"], q["known_as"] = "name", ""
    kind_only = q["need"].eq("kind")              # the name is known; only its kind is missing
    q.loc[kind_only, "auto_accept"] = False
    q.loc[q["need"].eq("host_group"), "auto_accept"] = False
    q.loc[kind_only, ["suggested_name", "suggested_facet", "source"]] = \
        q.loc[kind_only, ["known_as"]].assign(f="other_organisms", s="lexicon").values
    q["decision"] = np.where(q["auto_accept"], "accept", "")
    for c in ("edit_name", "edit_facet", "edit_level", "edit_kind", "note"):
        q[c] = ""
    cols = ["facet", "found_as", "cleaned", "need", "suggested_name", "suggested_facet", "suggested_level", "division", "taxid",
            "gbif_key", "n_hits", "source", "auto_accept", "decision", "edit_name", "edit_facet", "edit_level", "edit_kind", "note"]
    return q[cols].sort_values(["auto_accept", "facet", "cleaned"], ascending=[True, True, True]).reset_index(drop=True)


def apply_curation(queue: pd.DataFrame, additions_path) -> pd.DataFrame:
    """Append accepted / edited / ignored rows to a curated-additions CSV (read by Resolver(additions=[...]))."""
    from .taxa_lexicon import ADDITION_COLS
    from pathlib import Path
    q = queue.fillna("")
    if "ok" in q and "proposal_action" in q:      # ok = y / n typed in the sheet, decision left empty
        q = ok_to_decision(q).fillna("")
    new = []
    for r in q.itertuples():
        dec = G.S(r.decision).strip().lower()
        for term in {G.S(r.found_as), G.S(r.cleaned)} - {""}:
            if dec == "accept" and r.suggested_name:
                tb = {"yes": "tick_borne", "tick_associated": "tick_associated_virus" if "virus" in G.S(r.suggested_name).lower()
                      else "tick_symbiont", "no": "other_microbe"}.get(G.S(getattr(r, "llm_tick_borne", "")), "")
                src = G.S(getattr(r, "source", ""))
                gk = G.S(getattr(r, "gbif_key", ""))
                new.append({"term": term, "facet": r.suggested_facet or r.facet, "name": r.suggested_name,
                            "level": r.suggested_level, "kind": G.S(getattr(r, "edit_kind", "")) or tb,
                            "taxid": "" if src.startswith("gbif") else G.S(r.taxid),
                            "accepted_name": "",         # the accepted name IS the name here (an authority match)
                            "note": f"gbif:{gk}" if src.startswith("gbif") else "ncbi_online"})
            elif dec == "edit" and (r.edit_name or r.edit_facet):
                tb = {"yes": "tick_borne", "tick_associated": "tick_associated_virus" if "virus" in G.S(r.edit_name).lower()
                      else "tick_symbiont", "no": "other_microbe"}.get(G.S(getattr(r, "llm_tick_borne", "")), "")
                fct = r.edit_facet or r.facet
                kd = (r.edit_kind if r.edit_kind in PATHOGEN_GROUPS else tb) if fct == "pathogens" else \
                    "" if fct == "tick_taxa" else (r.edit_kind or tb)
                new.append({"term": term, "facet": fct, "name": r.edit_name or r.cleaned,
                            # a code belongs to the paper that defined it, never to the whole literature
                            "papers": G.S(getattr(r, "papers", "")) if TX.needs_paper_scope(term, r.edit_name or r.cleaned) else "",
                            "accepted_name": G.S(getattr(r, "edit_accepted_name", "")),   # the authority's name today
                            "level": r.edit_level or TX.level_from_name(r.edit_name or r.cleaned, default="species"),
                            "kind": kd,
                            "taxid": G.S(getattr(r, "edit_taxid", "")),      # found by verify_edits (NCBI / GBIF)
                            "note": G.S(r.note) or "edited"})
            elif dec == "move":
                new.append({"term": term, "facet": r.edit_facet or "molecule", "name": r.edit_name or r.cleaned,
                            "level": "", "kind": r.edit_kind, "taxid": "", "note": G.S(r.note) or "moved"})
            elif dec == "ignore":
                new.append({"term": term, "facet": "ignore", "name": "", "level": "", "kind": "", "taxid": "",
                            "note": G.S(r.note) or "not a taxon"})
    p = Path(additions_path)
    old = pd.read_csv(p, dtype=str).fillna("") if p.exists() else pd.DataFrame(columns=ADDITION_COLS)
    out = pd.concat([old, pd.DataFrame(new, columns=ADDITION_COLS)]).drop_duplicates(["term", "facet"], keep="last")
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p, index=False)
    print(f"{len(new)} rows added -> {p} ({len(out)} in total)")
    return out


# --------------------------------------------------------------------------- LLM help for unresolved names
NAMES_VERSION = "gtra-names-v4"     # v4: host group for breeds / local host names
ORGANISM_KINDS = ["mite", "flea", "louse", "mosquito", "sand_fly", "biting_midge", "black_fly", "tsetse_fly",
                  "ked_louse_fly", "other_fly", "true_bug", "bee_wasp_ant", "other_insect", "spider", "scorpion",
                  "other_arthropod", "free_living_worm", "helminth", "biocontrol_fungus", "biocontrol_nematode", "biocontrol_other",
                  "plant_source", "plant", "vertebrate", "bacteria", "virus", "protozoa", "fungus", "other"]
NAME_KINDS = ["tick", "pathogen_or_microbe", "other_organism", "host", "protein_or_gene", "group_word", "life_stage",
              "place", "not_a_name", "unknown"]
NAMES_PROMPT = f"""You help clean organism names extracted from tick research records. For each item you get the name
as found, the facet it was filed under, and the TITLE of a record where it appears.
Return for each item:
- kind: one of {", ".join(NAME_KINDS)} (protein_or_gene = a molecule, gene or antigen such as Bm86, IRS3, OspA)
- corrected_name: the full, correctly spelled scientific name (Latin binomial or official virus name). Expand
  abbreviations using the title ("H. dromaderii" -> "Hyalomma dromedarii"); complete names that were cut short
  ("Severe fever" -> "Severe fever with thrombocytopenia syndrome virus") ONLY if the title makes it clear.
  "" if you are not sure. Never invent a species.
- level: species | complex | genus | family | unspecified
- tick_borne: "yes" (known tick-borne or tick-transmitted), "tick_associated" (found in ticks, role unknown: tick
  viruses, symbionts), "no" (not transmitted by ticks), or "" if not a microorganism.
- organism_kind: your best estimate of what kind of organism it is IN THIS RECORD (use the title: "Nematoda" among the
  endoparasites of a bird -> helminth; "Nematoda" in a soil-fauna study -> free_living_worm), also for group names ("aphids" -> other_insect,
  "earthworms" -> free_living_worm, "wasps" -> bee_wasp_ant), from: {", ".join(ORGANISM_KINDS)}; "" if not an organism.
  Vertebrates (birds, coyotes, fish...) -> vertebrate. Microbes -> bacteria / virus / protozoa / fungus.
- host_group: for a vertebrate host (also a breed or local name), its group from: {", ".join(HOSTS)}; "" otherwise.
  A breed or local name gets the species as corrected_name when it is clear ("Nelore" -> "Bos indicus",
  "Holstein cows" -> "Bos taurus", "Collies" -> "Canis lupus familiaris", "Fulbe ewes" -> "Ovis aries").
- en: English form of the name if it is in another language ("klíšťata" -> "ticks", "blechy" -> "fleas").
- reason: max 20 words.
Group names of organisms are information: classify them (kind group_word) but always give organism_kind.
Return ONLY a JSON array, one object per item, same order, with keys: i, kind, corrected_name, level, tick_borne,
organism_kind, host_group, en, reason"""


def names_message(batch: list[dict]) -> str:
    return "Items:\n\n" + "\n".join(
        f"{i}. NAME: {G.S(r.get('found_as'))} | FACET: {G.S(r.get('facet'))} | TITLE: {G.S(r.get('context_title'))[:300]}"
        for i, r in enumerate(batch, 1))


def names_validate(o: dict) -> dict | None:
    if not isinstance(o, dict):
        return None
    k = G.S(o.get("kind")).strip().lower()
    tb = G.S(o.get("tick_borne")).strip().lower()
    lv = G.S(o.get("level")).strip().lower()
    ok = G.S(o.get("organism_kind")).strip().lower().replace(" ", "_")
    return {"kind": k if k in NAME_KINDS else "unknown", "corrected_name": G.S(o.get("corrected_name")).strip()[:150],
            "level": lv if lv in TICK_LEVELS else "", "tick_borne": tb if tb in ("yes", "tick_associated", "no") else "",
            "organism_kind": ok if ok in ORGANISM_KINDS else "", "en": G.S(o.get("en")).strip()[:100],
            "host_group": hg if (hg := G.S(o.get("host_group")).strip().lower()) in HOSTS else "",
            "reason": G.S(o.get("reason"))[:200]}


def names_from_records(records: list[dict], sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full-corpus names step, from the record JSON (no layer comparison needed):
    - names kept as written because no list knows them (note "not in lexicon") -> need = name;
    - other organisms known by name but without a kind -> need = kind;
    - host breeds / local names without a group -> need = host_group (hosts_without_group).
    Returns (rows for curation_queue, pseudo layer rows for name_contexts)."""
    rno = dict(zip(sample["oa_id"].map(G.short_id), sample["record_no"])) if "record_no" in sample else {}
    rows, lay, seen = [], [], set()
    for j in records:
        oid = G.short_id(j["oa_id"])
        for facet, taxa in (("tick_taxa", j["ticks"]["taxa"]), ("pathogens", j["pathogens"]),
                            ("other_organisms", j["other_organisms"])):
            for t in taxa:
                if t.get("role") == "mentioned":
                    continue
                n = G.S((t.get("as_written") or [t.get("name")])[0]) if "not in lexicon" in G.S(t.get("note")) \
                    else G.S(t.get("name"))
                need = "name" if "not in lexicon" in G.S(t.get("note")) else \
                    "kind" if facet == "other_organisms" and not t.get("kind") and t.get("name") else ""
                if not need or not n:
                    continue
                lay.append({"record_no": rno.get(oid), "oa_id": j["oa_id"], "facet": facet, "layer": "llm", "items": [n]})
                if (facet, n) not in seen:
                    seen.add((facet, n))
                    rows.append({"facet": facet, "found_as": n, "cleaned": clean_llm_name(n, facet), "need": need,
                                 "known_as": t.get("name", "") if need == "kind" else ""})
    hu, hl = hosts_without_group(records, sample)
    return (pd.concat([pd.DataFrame(rows, columns=["facet", "found_as", "cleaned", "need", "known_as"]), hu],
                      ignore_index=True),
            pd.concat([pd.DataFrame(lay, columns=["record_no", "oa_id", "facet", "layer", "items"]), hl],
                      ignore_index=True))


def hosts_without_group(records: list[dict], sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Host names kept from the LLM but with no group ("Nelore", "Gyr", "Collies") -> rows for the names step
    (need = host_group), plus pseudo layer rows so name_contexts finds a title for each."""
    rno = dict(zip(sample["oa_id"].map(G.short_id), sample["record_no"])) if "record_no" in sample else {}
    rows, lay, seen = [], [], set()
    for j in records:
        for t in j.get("hosts", {}).get("taxa", []):
            n = G.S(t.get("name"))
            if n and not t.get("host_group") and t.get("role") != "mentioned" and not TX.GENERIC_HOST_RX.match(n):
                lay.append({"record_no": rno.get(G.short_id(j["oa_id"])), "oa_id": j["oa_id"], "facet": "hosts",
                            "layer": "llm", "items": [n]})
                if n not in seen:
                    seen.add(n)
                    rows.append({"facet": "hosts", "found_as": n, "cleaned": n, "need": "host_group", "known_as": ""})
    return (pd.DataFrame(rows, columns=["facet", "found_as", "cleaned", "need", "known_as"]),
            pd.DataFrame(lay, columns=["record_no", "oa_id", "facet", "layer", "items"]))


def name_contexts(unres: pd.DataFrame, layers: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """Add one record title where each unresolved name appears (for the LLM)."""
    import hashlib
    titles = sample.set_index("record_no")["oa_title"].to_dict() if "record_no" in sample else {}
    where = {}
    for r in layers.itertuples():
        for x in r.items:
            where.setdefault((r.facet, G.S(x)), r.record_no)
    u = unres.copy()
    u["context_title"] = [G.S(titles.get(where.get((f, x)), "")) for f, x in zip(u["facet"], u["found_as"])]
    u["oa_id"] = ["N" + hashlib.md5(f"{f}|{x}".encode()).hexdigest()[:12] for f, x in zip(u["facet"], u["found_as"])]
    return u


_MICROBE_KINDS = ("bacteria", "virus", "protozoa", "fungus")
_KIND_FACET = {"tick": "tick_taxa", "pathogen_or_microbe": "pathogens", "other_organism": "other_organisms",
               "host": "hosts"}


def add_llm_suggestions(queue: pd.DataFrame, unres_ctx: pd.DataFrame, llm_names: dict, resolver,
                        ncbi_fn=None, gbif_fn=None) -> pd.DataFrame:
    """Merge LLM suggestions into the review list. The LLM proposes; the lexicon, NCBI or GBIF (exact match, right
    facet) must confirm the corrected name before it is accepted automatically. Proteins/genes, group words, stages and places -> 'ignore' proposed
    (proteins are kept in tick_material by the extraction, not as organisms)."""
    q = queue.copy()
    key = dict(zip(zip(unres_ctx["facet"], unres_ctx["found_as"]), unres_ctx["oa_id"]))
    for c in ("llm_kind", "llm_name", "llm_tick_borne", "llm_reason", "verified_by"):
        q[c] = ""
    to_check = []
    for i, r in q.iterrows():
        o = llm_names.get(key.get((r["facet"], r["found_as"]), ""), {})
        if not o:
            continue
        q.loc[i, ["llm_kind", "llm_name", "llm_tick_borne", "llm_reason"]] = [o["kind"], o["corrected_name"],
                                                                              o["tick_borne"], o["reason"]]
        if o.get("organism_kind") and not q.loc[i, "edit_kind"]:
            q.loc[i, "edit_kind"] = o["organism_kind"]
        if o.get("organism_kind") in _MICROBE_KINDS and r["facet"] == "other_organisms" and not r["decision"]:
            o = dict(o, kind="pathogen_or_microbe")   # a microbe is never an "other organism"
        if r["decision"]:
            continue
        if G.S(r.get("need")) == "host_group":   # a breed / local host name: group (+ species when clear)
            if o.get("host_group"):
                sp = clean_llm_name(o.get("corrected_name"), "hosts") if o.get("corrected_name") else ""
                ms = [m for m in resolver.resolve_name(sp) if m["facet"] == "hosts" and m["name"]] if sp else []
                q.loc[i, ["decision", "edit_name", "edit_facet", "edit_level", "edit_kind"]] = [
                    "edit", ms[0]["name"] if ms else r["cleaned"], "hosts", ms[0]["level"] if ms else "breed",
                    o["host_group"]]
                q.loc[i, ["verified_by", "note"]] = ["lexicon" if ms else "llm_kind",
                                                     f"host group by the LLM{' + species confirmed' if ms else ''}: "
                                                     f"{o['reason']}"]
            continue
        if G.S(r.get("need")) == "kind":         # known name, kind estimated by the LLM from the record title
            if o.get("organism_kind"):
                mic = o["organism_kind"] in _MICROBE_KINDS
                q.loc[i, ["decision", "edit_name", "edit_facet", "edit_level", "edit_kind"]] = [
                    "edit", r["suggested_name"] or r["cleaned"], "pathogens" if mic else "other_organisms",
                    o.get("level") or "unspecified", "" if mic else o["organism_kind"]]
                q.loc[i, ["verified_by", "note"]] = ["llm_kind", f"kind estimated by the LLM: {o['reason']}"]
            continue
        if o["kind"] == "group_word" and o.get("organism_kind") and r["facet"] in ("other_organisms", "pathogens"):
            # a group of organisms is information: keep it, with its estimated kind ("aphids" -> other_insect)
            gf = "pathogens" if o["organism_kind"] in _MICROBE_KINDS else r["facet"]
            q.loc[i, ["decision", "edit_name", "edit_facet", "edit_level", "edit_kind"]] = [
                "edit", o.get("en") or r["cleaned"], gf, "unspecified", "" if gf == "pathogens" else o["organism_kind"]]
            q.loc[i, ["verified_by", "note"]] = ["llm_kind", f"group of organisms ({o['organism_kind']}) kept"]
            continue
        move = {"protein_or_gene": "molecule", "life_stage": "stage", "place": "place"}.get(o["kind"])
        if move == "stage" and r["facet"] == "tick_taxa" and o.get("corrected_name"):
            # "lone star nymphs": a stage of a named tick -> the tick is kept (the stage comes from the text)
            ms = [m for m in resolver.resolve_name(clean_llm_name(o["corrected_name"], "tick_taxa"))
                  if m["facet"] == "tick_taxa" and m["level"] in ("species", "complex", "genus")]
            if ms:
                q.loc[i, ["decision", "edit_name", "edit_facet", "edit_level", "edit_kind"]] = [
                    "edit", ms[0]["name"], "tick_taxa", ms[0]["level"], ""]
                q.loc[i, ["verified_by", "note"]] = ["lexicon", "stage of a named tick: tick kept"]
                continue
        if r["facet"] == "tick_taxa" and o["kind"] in ("group_word", "not_a_name"):
            fam = [m for m in resolver.resolve_name(r["cleaned"]) if m["facet"] == "tick_taxa" and m["level"] == "family"]
            if fam:       # "ARGASIDEA", "ixodideans": a tick family word, kept as the family
                q.loc[i, ["decision", "edit_name", "edit_facet", "edit_level", "edit_kind"]] = [
                    "edit", fam[0]["name"], "tick_taxa", "family", ""]
                q.loc[i, ["verified_by", "note"]] = ["lexicon", "tick family word"]
                continue
        if move:          # not an organism, but information: moved to its own field, never dropped
            q.loc[i, ["decision", "edit_name", "edit_facet", "edit_level"]] = [
                "move", o.get("en") or o.get("corrected_name") or r["cleaned"], move, ""]
            q.loc[i, ["verified_by", "note"]] = ["llm_kind", f"moved to {move}s"]
            q.loc[i, "decided_by"] = "llm"
            continue
        if o["kind"] in ("group_word", "not_a_name"):
            q.loc[i, "decision"], q.loc[i, "note"] = "ignore", f"LLM: {o['kind']} (no organism to keep)"
            q.loc[i, ["verified_by", "decided_by"]] = ["llm_kind", "llm"]
            continue
        f = _KIND_FACET.get(o["kind"], r["facet"])
        if o["corrected_name"]:
            ms = [m for m in resolver.resolve_name(clean_llm_name(o["corrected_name"], f)) if m["facet"] == f and m["name"]]
            if ms:
                q.loc[i, ["decision", "edit_name", "edit_facet", "edit_level"]] = ["edit", ms[0]["name"], f, ms[0]["level"]]
                q.loc[i, ["verified_by", "note"]] = ["lexicon", f"LLM correction confirmed by lexicon: {o['reason']}"]
                if f != "other_organisms" or ms[0].get("kind"):
                    q.loc[i, "edit_kind"] = ms[0].get("kind", "") if f == "other_organisms" else ""
            else:
                to_check.append((i, o["corrected_name"], f, o["level"]))
    if to_check and ncbi_fn is not None:                   # corrected names unknown to the lexicon -> NCBI exact
        nc = ncbi_fn([n for _, n, _, _ in to_check]).set_index("query")
        for i, n, f, lv in to_check:
            if n in nc.index and G.S(nc.loc[n, "taxid"]) and G.S(nc.loc[n, "sci_name"]).lower() == n.lower():
                q.loc[i, ["decision", "edit_name", "edit_facet", "edit_level"]] = ["edit", nc.loc[n, "sci_name"], f,
                                                                                   lv or "species"]
                q.loc[i, ["verified_by", "note"]] = ["ncbi_online", "LLM correction confirmed by NCBI"]
                lk = [m.get("kind") for m in resolver.resolve_name(nc.loc[n, "sci_name"]) if m["facet"] == f]
                if f != "other_organisms":
                    q.loc[i, "edit_kind"] = ""
                elif lk and lk[0]:
                    q.loc[i, "edit_kind"] = lk[0]          # NCBI lineage (lexicon) wins over the LLM estimate
    left = [t for t in to_check if not G.S(q.loc[t[0], "decision"])]
    if left and gbif_fn is not None:                       # still unconfirmed -> GBIF Backbone, exact match only
        gb = gbif_fn([n for _, n, _, _ in left]).drop_duplicates("query").set_index("query")
        for i, n, f, lv in left:
            if n not in gb.index:
                continue
            h = gb.loc[n].to_dict()
            if gbif_exact(h, n) and _facet_from_gbif(h) == f:
                q.loc[i, ["decision", "edit_name", "edit_facet", "edit_level"]] = [
                    "edit", h["gbif_name"], f, _GBIF_RANK.get(G.S(h.get("rank")), lv or "species")]
                q.loc[i, ["verified_by", "note"]] = ["gbif", f"LLM correction confirmed by GBIF (key {G.S(h.get('gbif_key'))})"]
                if "gbif_key" in q:
                    q.loc[i, "gbif_key"] = G.S(h.get("gbif_key"))
                if f != "other_organisms":
                    q.loc[i, "edit_kind"] = ""
    return q


# --------------------------------------------------------------------------- one-click validation of the review list
_YES = {"y", "yes", "ok", "x", "oui", "o", "1", "true", "✓"}
_UNSURE = {"/", "?", "??", "-", "--", "na", "n/a", "unsure", "unknown", "to check", "a verifier", "à vérifier"}
# a typed answer that is not an organism: a disease, a sign, or a place -> the row stays open, with a note
_NOT_ORGANISM = re.compile(r"(?i)^(east coast fever|hemorrhagic fever|haemorrhagic fever|tick-borne encephalitis|"
                           r"nairobi sheep disease|hfrs\b|causative agent|.*\bdisease$|.*\bsyndrome$|.*\bfever$|"
                           r".*\bborrelioses$|.*\bencephalitis$|heartworm)")
# any letter (Chāngpíng, Jiànchuān), digits, and the punctuation that occurs in virus and strain names
# A reviewer often answers by copying the paper's own legend ("AMP: Amphistome, MON: Moniezia, COC: Coccidia"),
# so one cell defines several codes. Each row takes the name its own code points to.
_LEGEND_PAIR = re.compile(r"\b([A-Za-z][A-Za-z0-9.\-]{0,9})\s*[:=]\s*([A-Z][A-Za-z.\- ]{2,40}?)(?=\s*[,;]\s*[A-Za-z][A-Za-z0-9.\-]{0,9}\s*[:=]|\s*[,;]?\s*$)")

# A disease is not an organism. These are the ones the review keeps meeting; the pathogen is filed, the disease is not.
DISEASE_TO_PATHOGEN = {
    "east coast fever": ("Theileria parva", "species"),
    "ecf": ("Theileria parva", "species"),
    "nairobi sheep disease": ("Nairobi sheep disease virus", "species"),
    "nsd": ("Nairobi sheep disease virus", "species"),
    "heartworm": ("Dirofilaria immitis", "species"),
    "tick-borne encephalitis": ("Tick-borne encephalitis virus", "species"),
    "hemorrhagic fever with renal syndrome": ("Orthohantavirus", "genus"),
    "haemorrhagic fever with renal syndrome": ("Orthohantavirus", "genus"),
    "hfrs": ("Orthohantavirus", "genus"),
    "ixodid tick-borne borrelioses": ("Borrelia burgdorferi sensu lato", "complex"),
    "itbb": ("Borrelia burgdorferi sensu lato", "complex"),
    "lyme disease": ("Borrelia burgdorferi sensu lato", "complex"),
    "lyme borreliosis": ("Borrelia burgdorferi sensu lato", "complex"),
    "q fever": ("Coxiella burnetii", "species"),
    "crimean-congo hemorrhagic fever": ("Crimean-Congo hemorrhagic fever virus", "species"),
}

# Answers that are not organisms at all: material, a measured variable, a place, a local name.
_NOT_A_TAXON = [
    (re.compile(r"(?i)\b(vero|bhk|hela|l929|c6/36|ide8|isе6|cell line|cells)\b"), "cell line or lab material"),
    (re.compile(r"(?i)\b(count|score|index|rate|prevalence|burden|load|measure|variable|number of)\b"), "a measured variable"),
    (re.compile(r"(?i)^(local name|vernacular|common name in|nom local)"), "a local name, not a scientific name"),
]

_LOOKS_LIKE_NAME = re.compile(r"^[^\W\d_][\w \.,'()\-/\u2010-\u2015]{2,}$", re.UNICODE)


def legend_names(ok: str) -> dict:
    """"AMP: Amphistome, MON: Moniezia, ..." -> {"amp": "Amphistome", "mon": "Moniezia", ...}."""
    out = {}
    txt = G.S(ok)
    if txt.count(":") + txt.count("=") < 1:
        return out
    for code, name in _LEGEND_PAIR.findall(txt):
        nm = name.strip(" .,;")
        if nm and len(code) <= 10:
            out[code.strip(" .").lower()] = nm
    return out


def not_a_taxon(ok: str) -> str:
    """Why a typed answer is not an organism (cell line, variable, local name), or "" when it looks like one."""
    for rx, why in _NOT_A_TAXON:
        if rx.search(G.S(ok)):
            return why
    return ""


# What a reviewer types is often the phrase around the name, not the name: an authority ("Dermacentor taiwanensis
# Sugimoto (DT)"), a strain ("B. burgdorferi strain CA4"), a sequence title ("Babesia SP1 18S ribosomal RNA gene"),
# or a whole sentence from the paper. The name is taken out of it; a sentence is refused.
_AUTHORITY = re.compile(r"\s+(?:[A-ZÀ-Þ][a-zà-ÿ]{2,}(?:\s+(?:and|&|et)\s+[A-ZÀ-Þ][a-zà-ÿ]{2,})?),?\s*\d{4}$")
_TRAIL_CODE = re.compile(r"\s*[\(\[][^)\]]{1,15}[\)\]]\s*,?\s*$")
# subsp., var. and f. are part of a name and are kept; a strain or isolate code is not
_STRAIN_TAIL = re.compile(r"(?i)\s+(?:strain|isolate|genotype|serotype|biotype|clone|phylotype|str\.)\s+\S.*$")
# only a clear sequence-record tail, never the words "RNA virus" or "DNA viruses", which are part of real names
_SEQ_WORDS = re.compile(r"(?i)\s+\d+S\s+(?:ribosomal\s+)?(?:rna|dna)(?:\s+gene)?\b.*$"
                        r"|,?\s+(?:complete|partial)\s+(?:genome|cds|sequence)\b.*$")
_SENTENCE = re.compile(r"(?i)\b(were|was|is|are|have|has|been|found|detected|identified|including|showed|reported|"
                       r"investigated|prevalent|refers?|appears?|indicates?|according|phylogeny|study|analysis|"
                       r"this|which|that|from the|in the|of the)\b|[;:]|(?<![A-Z])[.!?]\s+[A-Z]|\d\s*%")
# "Dermacentor taiwanensis Sugimoto" -> the third word is the person who described it, not part of the name
_BINOM_AUTHOR = re.compile(r"^([A-ZÀ-Þ][a-zà-ÿ]+\s+(?!and\b|or\b|of\b|the\b|with\b|from\b|in\b)"
                           r"[a-zà-ÿ][a-zà-ÿ\-]+)\s+[A-ZÀ-Þ][a-zà-ÿ]{2,}\.?,?$")
_SENSU = re.compile(r"(?i)\s+(sensu\s+(?:lato|stricto)|s\.\s?[ls]\.)$")
_CODE_TAIL = re.compile(r"\s+(?:[A-Z]{1,5}\d{0,3}|\d+[A-Za-z]{0,3})$")
# Informal taxa that the tick literature really uses ("Coxiella-like endosymbiont", "hemoplasmas", "spirochetes").
# They are kept as written -- they are the only name the papers give -- but they are never a species: level
# "unspecified" (taxa_lexicon.level_from_name already returns that for them).
_INFORMAL = re.compile(r"(?i)-like\b|^(?:hemoplasma|haemoplasma|spirochet|rickettsiae?|mycoplasmas)\w*\b")
MAX_NAME_WORDS = 6


def clean_typed_name(text: str) -> tuple[str, str]:
    """(name, why it was refused). Strips an authority, a trailing code, a strain or a sequence title; refuses a
    sentence, a title or a vernacular group word."""
    t = re.sub(r"\s+", " ", G.S(text)).strip().strip(" ,;")
    if not t:
        return ("", "")
    if _SENTENCE.search(t) or len(t) > 90:
        return ("", "that is a sentence from the paper, not a name: type the organism's name only")
    if _INFORMAL.search(t):                    # an informal taxon is the only name the paper gives: keep it as it is
        return (t, "")
    keep = _SENSU.search(t)                    # "sensu lato" is part of the name: put it back at the end
    if keep:
        t = t[: keep.start()].strip()
    for rx in (_TRAIL_CODE, _AUTHORITY, _STRAIN_TAIL, _SEQ_WORDS):
        t = rx.sub("", t).strip(" ,;")
    if not re.search(r"(?i)\bvirus(es)?\b|\bphage\b|\bviroid\b", t):
        t = _BINOM_AUTHOR.sub(r"\1", t)    # "Ixodes ricinus Linnaeus" -> "Ixodes ricinus"; never inside a virus name
    if keep:
        t = f"{t} {keep.group(1)}".strip()
    if not t:
        return ("", "only a code or an authority was given: type the organism's name")
    if len(t.split()) > MAX_NAME_WORDS:
        return ("", "too long for a name: type the organism's name only")
    return (t, "")


def typed_name(ok: str) -> str:
    """The name someone typed in the `ok` column instead of y / n (the natural way to answer: write the right name)."""
    t = G.S(ok).strip()
    if not t or t.lower() in _YES or t.lower() in _NO or t.lower() in _UNSURE:
        return ""
    return t if _LOOKS_LIKE_NAME.match(t) and len(t) > 2 else ""


def _level_of(name: str) -> str:
    return TX.level_from_name(name, default="species")
_NO = {"n", "no", "non", "0", "false"}
_MOVE_KIND = {"protein_or_gene": "molecule", "life_stage": "stage", "place": "place"}
_FACET_WORD = {"tick_taxa": "tick", "pathogens": "pathogen / microbe", "hosts": "host", "other_organisms": "other organism",
               "molecule": "molecule", "stage": "life stage", "place": "place"}


def _proposal(r) -> tuple[str, str, str, str, str]:
    """(action, name, facet, level, text) of what `ok = y` will do for one review row."""
    g = lambda c: G.S(r.get(c))
    src, sug = g("source"), g("suggested_name")
    if sug and src in ("ncbi_online", "gbif", "gbif_fuzzy"):
        who = {"ncbi_online": "NCBI", "gbif": "GBIF", "gbif_fuzzy": "GBIF (near match)"}[src]
        fct = g("suggested_facet") or g("facet")
        return ("accept", sug, fct, g("suggested_level"),
                f"{who}: {sug} ({_FACET_WORD.get(fct, fct)}, {g('suggested_level') or 'species'})")
    k, nm = g("llm_kind"), g("llm_name")
    why = f": {g('llm_reason')}" if g("llm_reason") else ""
    if k in _MOVE_KIND:
        t = _MOVE_KIND[k]
        return ("move", nm or g("cleaned"), t, "", f"LLM: not an organism, a {_FACET_WORD[t]} -> moved there{why}")
    if k in ("group_word", "not_a_name"):
        return ("ignore", "", "", "", f"LLM: {k.replace('_', ' ')} -> ignored{why}")
    if nm:
        fct = _KIND_FACET.get(k, g("facet"))
        lv = "species" if len(nm.split()) >= 2 and not nm.lower().endswith((" sp.", " spp.", " sp")) else "genus"
        return ("llm_edit", nm, fct, lv, f"LLM: {nm} ({_FACET_WORD.get(fct, fct)}, {lv}){why}")
    return ("", "", "", "", "no suggestion: fill the edit columns, or ok = n to keep it as written")


def add_proposals(queue: pd.DataFrame) -> pd.DataFrame:
    q = queue.copy()
    p = [_proposal(r) for r in q.fillna("").to_dict("records")]
    for j, c in enumerate(("proposal_action", "proposal_name", "proposal_facet", "proposal_level", "proposal")):
        q[c] = [x[j] for x in p]
    if "ok" not in q:
        q["ok"] = ""
    return q


def ok_to_decision(queue: pd.DataFrame) -> pd.DataFrame:
    """Turns `ok` into a decision: y = do what `proposal` says; n = keep the name as written (decision 'skip', not
    asked again); a name typed there = use that name. Your answer is the last word: a decision the machine filled in
    (decided_by = llm) is replaced by it; one you made yourself is left alone."""
    q = queue.copy()
    if "decided_by" not in q:
        q["decided_by"] = ""
    for i, r in q.fillna("").iterrows():
        ok = G.S(r.get("ok")).strip().lower()
        machine = G.S(r.get("decided_by")) == "llm" or G.S(r.get("note")).startswith("LLM:")
        if (G.S(r.get("decision")).strip() and not machine) or not ok:
            continue
        if machine and G.S(r.get("decision")).strip():
            q.loc[i, ["decision", "edit_name", "edit_facet", "edit_level", "edit_kind"]] = ["", "", "", "", ""]
            r = q.fillna("").loc[i]                 # the machine's guess steps aside for your answer
        if ok in _NO:
            q.loc[i, ["decision", "note", "decided_by"]] = ["skip", "kept as written (ok = n)", "you"]
            continue
        if ok in _UNSURE:
            q.loc[i, "note"] = G.S(r.get("note")) or "unsure: left open"
            continue
        name = typed_name(r.get("ok"))
        term = G.S(r.get("cleaned")) or G.S(r.get("found_as"))
        leg = legend_names(r.get("ok"))            # the paper's own legend: take the entry for this row's code
        if leg:
            hit = leg.get(term.strip(" .").lower())
            if not hit:
                q.loc[i, "note"] = (f"legend given but no entry for \"{term}\": type this code's own name")
                continue
            name = hit
        if name:                                   # a name typed in `ok` = an edit to that name
            name, bad = clean_typed_name(name)
            if bad:
                q.loc[i, "note"] = bad
                continue
            why = not_a_taxon(name) if not leg else ""
            if why:
                q.loc[i, "note"] = f"\"{name}\": {why} -> decision = ignore, or type the organism"
                continue
            dz = DISEASE_TO_PATHOGEN.get(re.sub(r"\s*\(.*?\)", "", name).strip(" .").lower())
            if dz:                                  # a disease was typed: file its pathogen and say so
                q.loc[i, ["decision", "edit_name", "edit_facet", "edit_level"]] = ["edit", dz[0], "pathogens", dz[1]]
                q.loc[i, "note"] = f"\"{name}\" is a disease: filed its pathogen {dz[0]}"
                continue
            if _NOT_ORGANISM.match(name):
                q.loc[i, "note"] = (f"\"{name}\" is a disease or a sign, not an organism: type the pathogen's name, "
                                    "or decision = ignore")
                continue
            fct = G.S(r.get("facet"))
            lvl = _level_of(name)
            if fct == "tick_taxa" and name.split()[0] not in TICK_GENERA:
                q.loc[i, "note"] = (f"\"{name}\" does not start with a tick genus: type the tick's name, or change "
                                    "edit_facet (pathogens / hosts / other_organisms), or decision = ignore")
                continue
            q.loc[i, ["decision", "edit_name", "edit_facet", "edit_level"]] = ["edit", name, fct, lvl]
            q.loc[i, ["note", "decided_by"]] = ["name typed by you in the ok column", "you"]
            continue
        if ok not in _YES:
            continue
        if not G.S(r.get("proposal_action")):       # y with nothing to accept: say so instead of going quiet
            q.loc[i, "note"] = "ok = y but there is no proposal to accept: type the right name in ok, or n to keep it"
            continue
        act, nm, fct, lv = (G.S(r.get(c)) for c in ("proposal_action", "proposal_name", "proposal_facet", "proposal_level"))
        if act == "accept":
            q.loc[i, "decision"] = "accept"
        elif act == "llm_edit":
            q.loc[i, ["decision", "edit_name", "edit_facet", "edit_level"]] = ["edit", nm, fct, lv or "species"]
            q.loc[i, "note"] = "LLM suggestion validated by you"
        elif act == "move":
            q.loc[i, ["decision", "edit_name", "edit_facet", "note"]] = ["move", nm, fct, "LLM suggestion validated by you"]
        elif act == "ignore":
            q.loc[i, ["decision", "note"]] = ["ignore", "LLM: not a name (validated by you)"]
    return q


def verify_edits(queue: pd.DataFrame, ncbi_fn=None, gbif_fn=None) -> pd.DataFrame:
    """Checks the names typed by hand (decision = edit) against NCBI and GBIF: writes `edit_taxid` and, when the
    authority's accepted name differs, a note asking whether to use it. Nothing is changed automatically: a typed
    name is the reviewer's, and the authority may be using another combination."""
    q = queue.copy()
    for c in ("edit_taxid", "edit_authority", "edit_accepted_name", "note"):
        if c not in q:
            q[c] = ""
    m = q.decision.fillna("").eq("edit") & q.edit_name.fillna("").ne("") & q.edit_taxid.fillna("").eq("")
    names = sorted({G.S(x) for x in q.loc[m, "edit_name"] if G.S(x)})
    if not names:
        return q
    hits: dict = {}
    if ncbi_fn is not None:
        for r in ncbi_fn(names).fillna("").itertuples():
            if G.S(r.taxid):
                hits[G.S(r.query).lower()] = ("ncbi", G.S(r.taxid), G.S(r.sci_name))
    if gbif_fn is not None:
        left = [n for n in names if n.lower() not in hits]
        if left:
            for r in gbif_fn(left).fillna("").itertuples():
                if G.S(getattr(r, "gbif_key", "")):
                    hits[G.S(r.query).lower()] = ("gbif", "", G.S(getattr(r, "gbif_name", "")))
    for i in q.index[m]:
        nmx = G.S(q.at[i, "edit_name"])
        got = hits.get(nmx.lower())
        if not got:
            q.at[i, "note"] = (G.S(q.at[i, "note"]) + " | not in NCBI or GBIF: kept as you typed it").strip(" |")
            continue
        who, tid, acc = got
        q.loc[i, ["edit_taxid", "edit_authority"]] = [tid, who]
        if acc and acc.lower() != nmx.lower():
            q.at[i, "edit_accepted_name"] = acc            # kept beside your name, not instead of it
            q.at[i, "note"] = (G.S(q.at[i, "note"]) + f" | {who.upper()} calls it \"{acc}\" (kept as the accepted "
                               "name beside yours)").strip(" |")
    return q


REVIEW_FIRST = ["ok", "proposal", "facet", "found_as", "cleaned", "decision", "edit_name", "edit_accepted_name",
                "edit_facet", "edit_level", "edit_kind", "note", "decided_by"]
_TYPED = ["ok", "decision", "edit_name", "edit_accepted_name", "edit_facet", "edit_level", "edit_kind", "note",
          "decided_by"]


def save_review_queue(queue: pd.DataFrame, path) -> pd.DataFrame:
    """Writes the names review sheet: keeps what you typed before (ok, decision, edit columns), adds the proposal,
    turns ok = y / n into decisions, puts ok + proposal first, adds a 'how to fill' sheet. Returns the queue with
    decisions (pass it, or the file, to apply_curation)."""
    from pathlib import Path
    path = Path(path)
    q = add_proposals(queue)
    for c in _TYPED:
        if c not in q:
            q[c] = ""
    if path.exists():
        try:
            old = pd.read_excel(path, sheet_name=0, dtype=str).fillna("")
            if {"facet", "found_as"} <= set(old):
                typed = old[[c for c in _TYPED if c in old]].apply(lambda r: r.str.strip().ne("")).any(axis=1)
                old = old[typed].drop_duplicates(["facet", "found_as"], keep="last").set_index(["facet", "found_as"])
                cols = [c for c in _TYPED if c in old]
                k = q.set_index(["facet", "found_as"]).index
                keep = k.isin(old.index) & q["decision"].fillna("").eq("").to_numpy()
                q.loc[keep, cols] = old.loc[k[keep], cols].to_numpy()
        except Exception as e:
            print("could not read the earlier sheet:", e)
    q = ok_to_decision(q)
    first = [c for c in REVIEW_FIRST if c in q]
    q = q[first + [c for c in q.columns if c not in first]]
    left = q["decision"].fillna("").eq("")
    q = pd.concat([q[left], q[~left]])            # open rows on top
    with pd.ExcelWriter(path) as xw:
        q.to_excel(xw, sheet_name="review", index=False)
        pd.DataFrame({"how to fill": [
            "ok = y : do what the 'proposal' column says (an NCBI / GBIF match, or the LLM's corrected name, or "
            "moving / ignoring a word that is not an organism).",
            "ok = n : keep the name as written (not asked again).",
            "ok = the right name, written out (e.g. 'Bole tick virus 1' for BLTV1, 'Borrelia burgdorferi' for "
            "B. burgdorferi): that name is used, and NCBI / GBIF is checked for its taxid.",
            "ok = / or ? : you cannot tell; the row stays open and comes back next time.",
            "You can also leave ok empty and fill decision = edit with edit_name / edit_facet (tick_taxa, pathogens, "
            "hosts, other_organisms) / edit_level (species, genus...), or decision = ignore.",
            "A disease is not an organism: for ECF, HFRS, NSD, TBE write the pathogen (Theileria parva, "
            "Orthohantavirus, Nairobi sheep disease virus, tick-borne encephalitis virus), not the disease.",
            "edit_accepted_name is filled for you when NCBI / GBIF uses another name today (Dhori virus -> "
            "Thogotovirus dhoriense): both are kept, so leave it unless it is wrong.",
            "A code (AT, BAL, SP1, myc1, G021...) is saved for the papers it was read in only, because the same code "
            "means something else in another paper. A real name is saved for the whole corpus.",
            "You can paste the paper's own legend (\"AMP: Amphistome, MON: Moniezia, ...\"): each row takes its own code.",
            "Rows already decided (automatically or by you) are at the bottom; you can change them.",
            "Then rerun the names cell and the cells after it: what you typed is kept."]}).to_excel(
            xw, sheet_name="how to fill", index=False)
    return q


# --------------------------------------------------------------------------- pathogen group
SYMBIONT_RX = re.compile(r"-like endosymbiont|endosymbiont|symbiont|Midichloria|Wolbachia|Rickettsiella|Arsenophonus|"
                         r"Spiroplasma|Coxiella-like|Francisella-like|Lariskella|Cardinium", re.I)


PATHOGEN_GROUPS = ["tick_borne", "tick_symbiont", "tick_associated_virus", "other_microbe", "unknown"]
HELMINTH_RX = re.compile(r"^(Dirofilaria|Onchocerca|Acanthocheilonema|Cercopithifilaria|Toxocara|Fasciola|Schistosoma|"
                         r"Echinococcus|Taenia|Trichinella|Ascaris|Haemonchus|Strongyloides|Ancylostoma|Brugia|"
                         r"Wuchereria|Loa|Mansonella|Setaria|Thelazia|Spirocerca)\b")
OTHER_MICROBE_RX = re.compile(r"^(Plasmodium|Escherichia|E\. coli|Staphylococcus|Streptococcus|Bacillus|Acinetobacter|"
                              r"Pseudomonas|Salmonella|Klebsiella|Enterococcus|Enterobacter|Mycobacterium|Brucella|"
                              r"Leishmania|Trypanosoma|Toxoplasma|Candida|Aspergillus|Clostridium|Corynebacterium|"
                              r"Micrococcus|Listeria|Proteus|Serratia|Leptospira|SARS|influenza|Influenza)", re.I)


def pathogen_group(name: str, taxid=None, kind: str = "", llm_tick_borne: str = "") -> str:
    """tick_borne | tick_symbiont | tick_associated_virus | other_microbe | unknown (curated kind wins)."""
    if kind in PATHOGEN_GROUPS:
        return kind
    import unicodedata
    n = "".join(c for c in unicodedata.normalize("NFKD", G.S(name)) if not unicodedata.combining(c))   # Qīnghăi
    if SYMBIONT_RX.search(n):
        return "tick_symbiont"
    if OTHER_MICROBE_RX.search(n):
        return "other_microbe"
    g = n.replace("Candidatus ", "").split()[0] if n else ""
    if g in PATHOGEN_GENERA or g in ("Borreliella", "Orthonairovirus", "Orthoflavivirus", "Bandavirus", "Thogotovirus",
                                     "Coltivirus", "Uukuvirus", "Asfivirus") or \
            any(rx.search(n) for rx in _RX["pathogens_virus"].values()):
        return "tick_borne"
    if llm_tick_borne == "yes":
        return "tick_borne"
    if llm_tick_borne == "tick_associated" or re.search(r"\btick\b|ixodes|CTVM|jingmen|qinghai|chimay|mononegavirus|nairo",
                                                         n, re.I):
        return "tick_associated_virus" if re.search(r"virus", n, re.I) else "tick_symbiont"
    if llm_tick_borne == "no" or taxid:
        return "other_microbe"
    return "unknown"


def write_records(recs: pd.DataFrame, llm_answers: dict, resolver, path, extractor: str,
                  lexicon_version: str = "", every: int = 5000) -> int:
    """Build the gtra-entities record of every paper with an LLM answer and write them as JSONL (private: with
    evidence quotes). Used before the names step and again after your name decisions."""
    import json as _json
    n = 0
    with open(path, "w") as fh:
        for r in recs.itertuples():
            lo = llm_answers.get(G.short_id(r.oa_id))
            if lo is None:
                continue
            cc = lo.get("study_countries") or []
            yr = int(r.oa_year) if pd.notna(r.oa_year) else None
            ms = resolver.resolve(r.oa_title, r.abstract, yr, cc)
            kt = _kw_text(r)
            km = resolver.resolve(kt, "", yr, cc) if kt else []
            dd = dict_extract(r.oa_title, r.abstract)
            dd.update(dict_extract_v3(r.oa_title, r.abstract, dd))
            j = record_json(r, lo, ms, km, dd, lexicon_version, resolver, cc, extractor=extractor)
            fh.write(_json.dumps({"oa_id": r.oa_id, **j}, ensure_ascii=False) + "\n")
            n += 1
            if every and n % every == 0:
                print(f"  {n:,} records")
    return n


def name_audit(add: pd.DataFrame) -> pd.DataFrame:
    """Curated entries whose `name` is not a name: a sentence, a title, a sequence record, an authority or a code.
    Each row carries `suggested` = what clean_typed_name makes of it, so a pass can be fixed in one go."""
    if not len(add):
        return pd.DataFrame(columns=["term", "facet", "name", "suggested", "why"])
    rows = []
    for r in add.fillna("").itertuples():
        nm = G.S(r.name)
        if not nm or G.S(r.facet) == "ignore":
            continue
        fixed, why = clean_typed_name(nm)
        if why or (fixed and fixed != nm):
            rows.append({"term": G.S(r.term), "facet": G.S(r.facet), "name": nm, "suggested": fixed,
                         "why": why or "extra words (authority, strain or code) removed"})
    return pd.DataFrame(rows)


def fix_names(add: pd.DataFrame, apply: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """name_audit, and with apply=True the changes it proposes. Default is to report only: a curated name is somebody's
    reading of a paper, so it is never rewritten without being looked at. Returns (additions, what it proposes)."""
    d, rep = add.copy(), name_audit(add)
    if not apply:
        return d, rep
    if not len(rep):
        return d, rep
    by = {(r.term, r.facet): r for r in rep.itertuples()}
    for i, r in d.fillna("").iterrows():
        hit = by.get((G.S(r.get("term")), G.S(r.get("facet"))))
        if hit is None:
            continue
        if hit.suggested:
            d.at[i, "name"] = hit.suggested
        else:
            d.at[i, "facet"], d.at[i, "name"] = "ignore", ""
            d.at[i, "note"] = (G.S(r.get("note")) + f" | set aside: {hit.why}").strip(" |")
    return d, rep
