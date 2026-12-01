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
import time

import numpy as np
import pandas as pd

from . import lookups as L
from . import screen_llm as G

FACETS = ["tick_taxa", "tick_level", "likely_vector", "pathogens", "hosts", "diseases", "study_countries",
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
    "small_ruminants": r"\bsheep\b|\bgoats?\b|\bovine\b|\bcaprine\b|\bovinos\b|\bcaprinos\b|\bsmall ruminants?\b|\blambs?\b",
    "dogs": r"\bdogs?\b|\bcanine\b|\bc[ãa]es\b|\bperros?\b|\bchiens?\b|\bhunde?n?\b",
    "cats": r"\bcats?\b|\bfeline\b|\bgatos?\b|\bchats?\b",
    "horses": r"\bhorses?\b|\bequine\b|\bequinos?\b|\bdonkeys?\b|\bmules?\b",
    "pigs": r"\bpigs?\b|\bswine\b|\bporcine\b|\bwild boars?\b|\bwarthogs?\b",
    "camels": r"\bcamels?\b|\bdromedar(y|ies)\b|\bcamelids?\b|\bllamas?\b|\balpacas?\b",
    "rodents": r"\brodents?\b|\bmice\b|\bmouse\b|\brats?\b|\bvoles?\b|\bsquirrels?\b|\bchipmunks?\b|\bperomyscus\b|\bapodemus\b|\bmyodes\b",
    "wild_mammals": r"\bdeer\b|\bwildlife\b|\bwild (animals|mammals|ungulates)\b|\bhedgehogs?\b|\bfox(es)?\b|\bhares?\b|\brabbits?\b|\bbats?\b|\bopossums?\b|\braccoons?\b|\bjackals?\b|\bantelopes?\b|\bgiraffes?\b|\blions?\b",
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
_GEN_RX = re.compile(r"\b(" + "|".join(TICK_GENERA) + r")\b(?:\s+\(([A-Z][a-z]+)\))?(?:\s+((?!sp\b|spp\b|and\b|in\b|ticks?\b|species\b|from\b|on\b|of\b)[a-z][a-z-]{2,}))?")
_PATH_RX = re.compile(r"\b(Candidatus\s+)?(" + "|".join(PATHOGEN_GENERA) + r")\b(?:\s+((?!sp\b|spp\b|and\b|in\b|species\b|from\b|of\b|infection\b|DNA\b|in\b)[a-z][a-z-]{2,}))?")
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
    for f in ("diseases", "hosts", "control_tools"):
        for k, rx in _RX[f].items():
            if rx.search(text):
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


def _lst(x) -> list[str]:
    if isinstance(x, str):
        x = [x] if x.strip() else []
    return [G.S(v).strip() for v in (x or []) if G.S(v).strip()][:30]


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
                        for r in rel if isinstance(r, dict)][:20]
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
          for t in tm if isinstance(t, dict) and G.S(t.get("as_written")).strip()][:30]
    for t in tm:
        t["level"] = t["level"] if t["level"] in TICK_LEVELS else "unspecified"
    lv = o.get("likely_vector") if isinstance(o.get("likely_vector"), list) else []
    lv = [{"name": G.S(v.get("name")).strip(), "reason": G.S(v.get("reason"))[:200]} for v in lv
          if isinstance(v, dict) and G.S(v.get("name")).strip()][:5]
    out.update(tick_mentions=tm, tick_taxa=[t["as_written"] for t in tm],
               tick_level=[min((t["level"] for t in tm), key=TICK_LEVELS.index)] if tm else ["none"],
               likely_vector=[v["name"] for v in lv], likely_vector_reason=[v["reason"] for v in lv],
               hosts_written=_lst(o.get("hosts_written")))
    return out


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


def run_layers(sample: pd.DataFrame, llm: dict[str, dict] | None, resolver=None) -> tuple[pd.DataFrame, dict]:
    """Long table: record x facet x layer -> normalized items; plus {(record_no, facet): how-named text}."""
    from . import taxa_lexicon as T
    rows, detail = [], {}
    for r in sample.itertuples():
        text = f"{G.S(r.oa_title)} {G.S(r.abstract)}"
        d = dict_extract(r.oa_title, r.abstract)
        d["tick_level"] = [_dict_level(d, text)]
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
        if lo is not None:
            bio = [x for x in lo.get("pathogens", []) if _BIOCONTROL.match(G.S(x))]
            lo["pathogens"] = [x for x in lo.get("pathogens", []) if x not in bio]
            if bio and "biocontrol" not in lo.get("control_tools", []):
                lo["control_tools"] = lo.get("control_tools", []) + ["biocontrol"]
        lex = None
        if resolver is not None:
            cc = (lo or {}).get("study_countries") or d.get("study_countries") or []
            year = int(r.oa_year) if pd.notna(getattr(r, "oa_year", None)) else None
            ms = resolver.resolve(r.oa_title, r.abstract, year, cc)
            sm = T.summarize(ms)
            lex = {"tick_taxa": sm["tick_taxa"], "pathogens": sm["pathogens"], "hosts": sm["hosts"],
                   "tick_level": [sm["tick_level"]]}
            for f in ("tick_taxa", "pathogens", "hosts"):
                det = [f"{m['as_written']} -> {m['name'] or '?'} ({m['level']}, {m['method']})"
                       + (f" [or: {m['candidates']}]" if m['method'].endswith('ambiguous') else "")
                       for m in ms if m["facet"] == f]
                if det:
                    detail[(r.record_no, f)] = "; ".join(dict.fromkeys(det))[:1500]
            if lo is not None:                       # LLM names as written -> same resolver
                for f in ("tick_taxa", "pathogens", "likely_vector"):
                    res = []
                    for x in lo.get(f, []):
                        mm = [m for m in resolver.resolve(x, "", year, cc)
                              if m["facet"] == ("pathogens" if f == "pathogens" else "tick_taxa")]
                        named = [m["name"] for m in mm if m["name"] and m["level"] in ("species", "complex", "genus")]
                        if named:
                            res += named
                        elif not mm and not re.search(r"\bticks?\b|\bmites?\b|acari", x, re.I):
                            res.append(x)                 # unknown to the lexicon: keep as written
                        # group words ("ticks", "Ixodid ticks") go to tick_level, not to the names
                    lo[f] = res
                hw = [m["host_group"] for x in lo.get("hosts_written", []) for m in resolver.resolve(x, "", year, cc)
                      if m["facet"] == "hosts" and m["host_group"]]
                lo["hosts"] = sorted(set(lo.get("hosts", [])) | set(hw))
        for f in FACETS:
            layers = {"dict": d.get(f, []) if f != "likely_vector" else None,
                      "pubtator": (p or {}).get(f, []) if p is not None and f not in ("tick_level", "likely_vector") else None,
                      "lexicon": lex.get(f, []) if lex is not None and f in lex else None,
                      "llm": (lo or {}).get(f, []) if lo is not None and (f in lo or f not in ("tick_level", "likely_vector")) else None}
            for lay, items in layers.items():
                if items is None:
                    continue
                if f in known and lay != "lexicon":
                    items = expand_abbrev(items, known[f])
                its = sorted({G.S(x).strip().lower() for x in items if G.S(x).strip()}) if f == "tick_level" else \
                    (sorted({x for x in items if x}) if lay == "lexicon" else tidy(f if f != "likely_vector" else "tick_taxa", items))
                rows.append({"record_no": r.record_no, "oa_id": r.oa_id, "facet": f, "layer": lay, "items": its})
    return pd.DataFrame(rows), detail


def write_pilot_sheet(sample: pd.DataFrame, layers: pd.DataFrame, path, detail: dict | None = None) -> None:
    """One row per record x facet. 'candidates' = union of all layers (tagged); 'gold' starts as
    that union: delete wrong items, add missing ones (separate with ';')."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "coding"
    ws.append(["record_no", "oa_id", "facet", "title", "abstract", "candidates (layer tags)", "gold  (edit me; ';' separated)", "memo",
               "how it is named in the text (lexicon)"])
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
                       G.S(r.abstract)[:3500] if k == 0 else "", cand, gold, "",
                       (detail or {}).get((r.record_no, f), "")])
            if r.record_no % 2 == 0:
                for c in ws[ws.max_row]:
                    c.fill = grey
    for i, w in enumerate([8, 13, 15, 40, 80, 45, 45, 25, 60], 1):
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
    leg.append(["hosts (groups)", "control_tools (classes)", "methods", "tick_level (finest stated)"])
    for row in range(max(len(HOSTS), len(CONTROL), len(METHODS))):
        leg.append([list(HOSTS)[row] if row < len(HOSTS) else "", list(CONTROL)[row] if row < len(CONTROL) else "",
                    METHODS[row] if row < len(METHODS) else "", TICK_LEVELS[row] if row < len(TICK_LEVELS) else ""])
    leg.append([])
    leg.append(["likely_vector = a GUESS from context, only when the text names no tick; keep it only if you agree"])
    wb.save(path)


def score_pilot(path, layers: pd.DataFrame, only_edited: bool = False) -> pd.DataFrame:
    """Precision / recall / F1 per facet and layer against your gold lists (micro-averaged over items).
    only_edited=True: score only records where you touched at least one gold cell (memo or change)."""
    c = pd.read_excel(path, sheet_name="coding").fillna("")
    c["gold_set"] = c.iloc[:, 6].map(lambda s: {x.strip() for x in str(s).split(";") if x.strip()})
    if only_edited:
        cand = c.iloc[:, 5].map(lambda s: {re.sub(r"\s*\[[^\]]*\]$", "", x).strip() for x in str(s).split(";") if x.strip()})
        touched = c.loc[(c["gold_set"] != cand) | c.iloc[:, 7].astype(str).ne(""), "record_no"].unique()
        c = c[c["record_no"].isin(touched)]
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
