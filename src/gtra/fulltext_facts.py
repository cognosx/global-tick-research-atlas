"""
Facts from full text (pilot): what a study measured, beyond the entities.

Two layers:
  A · rule-based (free, every paper in the full-text store; regex on the parsed sections and tables)
      accessions      GenBank / ENA / DDBJ nucleotide accessions, SRA runs, BioProjects, BioSamples; ranges are
                      expanded in the count; 'deposited' = the sentence says this study deposited them
      coordinates     decimal or degree-minute(-second) latitude / longitude with N/S/E/W, checked for range
      altitude        "... m a.s.l." / "above sea level"
      primers         oligonucleotide sequences (15-40 nt, IUPAC) written 5'-...-3' or in primer tables
      software        R, QGIS, MaxEnt, MEGA, BLAST, BEAST, QIIME... (+ version when written next to it)
      kits_vendors    commercial kits ("DNeasy Blood & Tissue Kit") and vendors (Qiagen, Thermo Fisher...)
      stats           statistical methods (GLMM, chi-square, probit, MaxEnt, MIR/MLE for pools...)
      data_statement  data availability: repository names, 'upon request', accession-only (back matter)
  B · LLM (FACTS_PROMPT, one paper per call; title, abstract, keywords, Methods + Results + tables)
      sampling        collection methods, n sites / ticks / hosts / people, duration, how ticks were identified
      prevalence      one record per pathogen x tested organism (x life stage / place / period when reported
                      separately): n tested, n positive, unit (individuals / pools), test; negatives kept (0)
      lab_work        which country did which lab step (identification, detection, sequencing, serology...)
      strains         pathogen strains, genotypes, variants, clades as written
      control         acaricide bioassays (LC50, resistance ratio, mortality), vaccines, field interventions
      other           citizen science, museum / biobank collections

    scan_text(text) -> dict              rule-based facts of one text
    scan_store(sections, objects, docs)  one row per work (JSON columns), for the whole store
    FACTS_PROMPT, FACTS_VERSION, message_facts, validate_facts
    tables(answers, sample) -> dict of DataFrames (sampling, prevalence, lab_work, strains, control)
    lab_vs_field(tables, entity_answers)  field countries vs lab countries per paper (research dependency)
    checks(tables)                         arithmetic and range checks
    review_sheet(tables, sample, path)     prevalence + sampling rows to check by hand (keeps typed answers)
"""
from __future__ import annotations

import json
import re

import pandas as pd

from . import screen_llm as G

# --------------------------------------------------------------------------------------------- A · rules
_ACC = {
    "nucleotide": r"\b(?:[A-Z]\d{5}|[A-Z]{2}\d{6}|[A-Z]{2}\d{8})(?:\.\d{1,2})?\b",
    "wgs": r"\b[A-Z]{4,6}\d{2}\d{6,9}\b",
    "sra": r"\b[SED]R[RSPXA]\d{6,9}\b",
    "bioproject": r"\bPRJ[NED][A-Z]\d{3,9}\b",
    "biosample": r"\bSAM[NED][A-Z]?\d{5,10}\b",
}
_ACC_RX = {k: re.compile(v) for k, v in _ACC.items()}
_RANGE_RX = re.compile(r"\b([A-Z]{1,2})(\d{5,8})\s*(?:[-–—]|to|through)\s*(?:\1)?(\d{5,8})\b")
_ACC_CONTEXT = re.compile(r"accession|genbank|gen bank|\bena\b|ddbj|sra\b|bioproject|biosample|deposit|"
                          r"submitted|nucleotide sequence|sequence data|ncbi", re.I)
_DEPOSIT = re.compile(r"deposit|submitted|have been (?:assigned|registered|uploaded)|were (?:assigned|registered|"
                      r"uploaded)|(?:are|is) available (?:in|at|under|from)|under (?:the )?accession|"
                      r"obtained in this study|generated in this study|this study.{0,40}accession", re.I)
_NOT_ACC = re.compile(r"^(?:[A-Z]{2}\d{6})$")          # shape only; context decides (see _accessions)

_DMS = re.compile(
    r"(\d{1,2})\s*[°º˚]\s*(\d{1,2}(?:[.,]\d+)?)\s*[′'’]?\s*(?:(\d{1,2}(?:[.,]\d+)?)\s*[″\"”]\s*)?([NS])\b"
    r"[\s,;/]*(?:and\s+|,\s*)?"
    r"(\d{1,3})\s*[°º˚]\s*(\d{1,2}(?:[.,]\d+)?)\s*[′'’]?\s*(?:(\d{1,2}(?:[.,]\d+)?)\s*[″\"”]\s*)?([EW])\b")
_DEC = re.compile(r"(\d{1,2}[.,]\d{2,})\s*[°º˚]?\s*([NS])\b[\s,;/]*(\d{1,3}[.,]\d{2,})\s*[°º˚]?\s*([EW])\b")
_DEC_SIGNED = re.compile(r"(?:lat(?:itude)?|coordinates?|gps)[^0-9\-]{0,25}(-?\d{1,2}\.\d{3,})\s*[,;/ ]\s*"
                         r"(?:lon(?:gitude)?[^0-9\-]{0,10})?(-?\d{1,3}\.\d{3,})", re.I)
_ALT = re.compile(r"(\d{1,2}[ ,]?\d{3}|\d{1,4})(?:\s*(?:m\s*)?(?:[-–—]|to|and)\s*(\d{1,2}[ ,]?\d{3}|\d{1,4}))?\s*m(?:etres|eters)?\.?"
                  r"\s*(?:a\.?\s?s\.?\s?l\.?|above (?:mean )?sea[- ]level|altitude|elevation)", re.I)
_PRIMER = re.compile(r"(?:5[′'’]?\s*[-–]?\s*)?\b([ACGTURYKMSWBDHVNI]{15,40})\b(?:\s*[-–]?\s*3[′'’])?")
_SOFTWARE = [
    "R", "RStudio", "SPSS", "SAS", "Stata", "Python", "MATLAB", "QGIS", "ArcGIS", "ArcMap", "GRASS", "MaxEnt",
    "Maxent", "MEGA", "MEGA X", "MEGA 7", "MEGA 6", "MEGA 11", "BLAST", "BLASTn", "BEAST", "MrBayes", "PhyML",
    "RAxML", "IQ-TREE", "Geneious", "BioEdit", "ClustalW", "Clustal X", "Clustal Omega", "MUSCLE", "MAFFT",
    "GraphPad Prism", "GraphPad", "Epi Info", "EpiInfo", "jModelTest", "ModelFinder", "DnaSP", "PopART",
    "Arlequin", "STRUCTURE", "QIIME", "QIIME2", "QIIME 2", "mothur", "DADA2", "Kraken", "Kraken2", "Trimmomatic",
    "SPAdes", "MEGAHIT", "Bowtie2", "BWA", "SAMtools", "GATK", "Primer3", "Primer-BLAST", "ImageJ", "FigTree",
    "PAUP", "lme4", "glmmTMB", "vegan", "ggplot2", "dismo", "biomod2", "INLA", "WinBUGS", "OpenBUGS", "JAGS",
    "Stan", "brms", "MapInfo", "GeoDa", "SaTScan", "PoloPlus", "Polo Plus", "LdP Line", "Minitab", "Statistica",
    "Excel", "EpiTools", "Ausvet", "PooledInfRate", "CLC Genomics Workbench", "CLC", "Sequencher", "DNASTAR",
    "Lasergene", "SeqMan", "Chromas", "BioNumerics", "Prokka", "CheckM", "MEME", "Phylip", "PAML", "TreeAnnotator",
    "Tracer", "SplitsTree", "Network", "TCS", "Mesquite", "GenAlEx", "Microsoft Excel"]
_SOFT_RX = re.compile(r"(?<![\w-])(" + "|".join(re.escape(s) for s in sorted(set(_SOFTWARE), key=len, reverse=True))
                      + r")(?![\w-])(?:\s*(?:software|package|program)?\s*\(?\s*(?:v(?:ersion|er\.?)?\s*)?"
                        r"(\d+(?:\.\d+){0,3}[a-z]?))?")
_R_RX = re.compile(r"\bR\s*(?:software|statistical|package|version|v\.?\s*\d|\(\s*(?:version|v\.?)?\s*\d|"
                   r"\d\.\d+\.\d+|Core Team|Development Core|Foundation)", re.I)
_VENDORS = ["Qiagen", "QIAGEN", "Thermo Fisher", "Thermo Scientific", "ThermoFisher", "Invitrogen", "Applied Biosystems",
            "Life Technologies", "Promega", "Bio-Rad", "BioRad", "Roche", "Takara", "TaKaRa", "New England Biolabs",
            "NEB", "Macherey-Nagel", "Macherey Nagel", "Zymo", "Sigma-Aldrich", "Sigma", "Merck", "Illumina",
            "Oxford Nanopore", "Eppendorf", "Agilent", "Beckman Coulter", "Bioline", "Meridian", "Analytik Jena",
            "Qiagen GmbH", "Fermentas", "GE Healthcare", "Biotium", "Vazyme", "Tiangen", "TIANGEN", "Bioneer",
            "Intron", "iNtRON", "Genaxxon", "VWR", "Biosearch", "IDT", "Integrated DNA Technologies", "Eurofins",
            "Macrogen", "BGI", "Novogene", "Microsynth", "GATC", "Inqaba", "Bayer", "Zoetis", "Merial", "Boehringer",
            "Elanco", "MSD", "Virbac", "Ceva", "IDEXX", "Euroimmun", "Fuller Laboratories", "VMRD", "ID Vet",
            "Ingenasa", "Focus Diagnostics", "Mikrogen", "Vircell", "Abbott", "Hoffmann-La Roche"]
_VENDOR_RX = re.compile(r"(?<![\w-])(" + "|".join(re.escape(v) for v in sorted(set(_VENDORS), key=len, reverse=True))
                        + r")(?![\w-])")
_KIT_END = re.compile(r"\b(?:Kit|kit|KIT|Master Mix|MasterMix|Mastermix|Assay)\b")
_KIT_WORD = re.compile(r"^[\w®™+/&.\-]+$")
_KIT_STOP = {"the", "a", "an", "this", "each", "our", "using", "with", "by", "commercial", "and", "or", "of", "in", "for",
             "was", "were", "is", "are", "to", "from", "on", "per", "as", "kit", "kits", "assay", "assays"}


def _kit_names(text: str) -> list[str]:
    """Names ending in Kit / Master Mix / Assay, read backwards from the anchor (fast: no backtracking)."""
    out = set()
    for m in _KIT_END.finditer(text):
        words = text[max(0, m.start() - 120):m.start()].split()[-6:]
        name = []
        for w in reversed(words):
            if not _KIT_WORD.match(w) or w.lower() in _KIT_STOP:
                break
            name.insert(0, w)
        if name and any(c.isupper() for c in name[0]) and len(name) >= 1:
            out.add(re.sub(r"\s+", " ", " ".join(name) + " " + m.group(0))[:80])
    return sorted(out)


_STATS = {
    "chi_square": r"chi[- ]?squared?|χ2|χ²", "fisher_exact": r"fisher'?s? exact", "t_test": r"\bt[- ]test",
    "anova": r"\banova\b|analysis of variance", "kruskal_wallis": r"kruskal", "mann_whitney": r"mann[- ]whitney|wilcoxon",
    "correlation": r"pearson|spearman|kendall", "logistic_regression": r"logistic regression",
    "glm": r"generali[sz]ed linear model|\bglms?\b", "glmm": r"generali[sz]ed linear mixed|\bglmms?\b|mixed[- ]effects? model",
    "gam": r"generali[sz]ed additive|\bgams?\b", "negative_binomial": r"negative binomial", "poisson": r"poisson",
    "zero_inflated": r"zero[- ]inflated|hurdle model", "survival": r"kaplan|cox (?:proportional|regression)|survival analysis",
    "probit_logit_dose": r"probit|logit analysis|\blc50\b|\blc90\b|\bld50\b", "maxent": r"\bmaxent\b",
    "random_forest": r"random forest", "boosted_trees": r"boosted regression|\bbrt\b|gradient boosting|xgboost",
    "ensemble_sdm": r"biomod|ensemble (?:model|forecast)", "kriging_spatial": r"kriging|spatial autocorrelation|moran'?s",
    "bayesian": r"bayesian|mcmc|markov chain monte carlo", "phylogenetic_ml_bi": r"maximum[- ]likelihood|neighbou?r[- ]joining|bayesian inference",
    "pooled_prevalence": r"minimum infection rate|\bmir\b|maximum likelihood estimat\w* of (?:infection|prevalence)|pooled prevalence",
    "confidence_interval": r"95\s?%\s?(?:ci|confidence)", "odds_ratio": r"odds ratio",
    "diversity_indices": r"shannon|simpson|chao1|alpha[- ]diversity|beta[- ]diversity|permanova",
}
_STATS_RX = {k: re.compile(v, re.I) for k, v in _STATS.items()}
_REPOS = {"genbank_ena_ddbj": r"genbank|\bena\b|european nucleotide|ddbj|\bncbi\b|\bsra\b", "dryad": r"dryad",
          "zenodo": r"zenodo", "figshare": r"figshare", "github": r"github|gitlab", "osf": r"\bosf\b|open science framework",
          "mendeley_data": r"mendeley data", "gbif": r"\bgbif\b", "vectorbase": r"vectorbase|veupathdb",
          "supplementary": r"supplementar|additional file", "upon_request": r"(?:up)?on (?:reasonable )?request|from the "
          r"corresponding author", "within_article": r"within the (?:article|paper|manuscript)|in this article|included in"}
_REPOS_RX = {k: re.compile(v, re.I) for k, v in _REPOS.items()}


_ABBR_END = re.compile(r"(?:\b(?:no|nos|nr|e\.g|i\.e|et al|sp|spp|ssp|subsp|var|fig|figs|tab|ca|approx|vs|cf|"
                       r"st|dr|prof|ref|refs|vol|pp|resp)\.|\b[A-Z][a-z]?\.)$", re.I)


def _sentences(text: str) -> list[str]:
    """Sentences; no break after abbreviations ('accession no. KX...', 'R. africae', 'et al.', 'Fig. 2')."""
    out = []
    for part in re.split(r"\n\s*\n", text):
        part = re.sub(r"\s*\n\s*", " ", part)
        buf = ""
        for piece in re.split(r"(?<=[.;])\s+(?=[A-Z(])", part):
            buf = f"{buf} {piece}" if buf else piece
            if not _ABBR_END.search(buf):
                out.append(buf)
                buf = ""
        if buf:
            out.append(buf)
    return out


def _accessions(text: str) -> dict:
    found, deposited, ranges = {}, set(), []
    for sent in _sentences(text):
        if not _ACC_CONTEXT.search(sent) and not _RANGE_RX.search(sent):
            continue
        dep = bool(_DEPOSIT.search(sent))
        for m in _RANGE_RX.finditer(sent):
            pre, a, b = m.group(1), int(m.group(2)), int(m.group(3))
            if 0 < b - a < 5000 and len(m.group(2)) == len(m.group(3)):
                ranges.append((f"{pre}{m.group(2)}", f"{pre}{m.group(3)}", b - a + 1, dep))
        for kind, rx in _ACC_RX.items():
            for m in rx.finditer(sent):
                acc = m.group(0)
                if kind == "nucleotide" and not _ACC_CONTEXT.search(sent):
                    continue
                found.setdefault(acc, kind)
                if dep:
                    deposited.add(acc)
    n_range = sum(r[2] for r in ranges)
    n_range_dep = sum(r[2] for r in ranges if r[3])
    in_range = {x for r in ranges for x in (r[0], r[1])}
    singles = [a for a in found if a not in in_range]
    return {"accessions": sorted(found), "accession_kinds": sorted(set(found.values())),
            "n_accessions": len(singles) + n_range, "n_deposited": len([a for a in singles if a in deposited]) + n_range_dep,
            "deposited": sorted(deposited), "ranges": [list(r) for r in ranges]}


def _num(x: str) -> float:
    return float(str(x).replace(",", "."))


def _coords(text: str) -> list[dict]:
    out = []
    for m in _DMS.finditer(text):
        d1, m1, s1, h1, d2, m2, s2, h2 = m.groups()
        lat = _num(d1) + _num(m1) / 60 + (_num(s1) / 3600 if s1 else 0)
        lon = _num(d2) + _num(m2) / 60 + (_num(s2) / 3600 if s2 else 0)
        out.append((lat * (-1 if h1 == "S" else 1), lon * (-1 if h2 == "W" else 1), m.group(0)))
    for m in _DEC.finditer(text):
        lat, h1, lon, h2 = _num(m.group(1)), m.group(2), _num(m.group(3)), m.group(4)
        out.append((lat * (-1 if h1 == "S" else 1), lon * (-1 if h2 == "W" else 1), m.group(0)))
    for m in _DEC_SIGNED.finditer(text):
        out.append((_num(m.group(1)), _num(m.group(2)), m.group(0)))
    seen, res = set(), []
    for lat, lon, w in out:
        k = (round(lat, 4), round(lon, 4))
        if abs(lat) <= 90 and abs(lon) <= 180 and k not in seen and not (lat == 0 and lon == 0):
            seen.add(k)
            res.append({"lat": round(lat, 5), "lon": round(lon, 5), "as_written": w.strip()[:80]})
    return res


def _altitude(text: str) -> list[dict]:
    res = []
    for m in _ALT.finditer(text):
        a = int(re.sub(r"[ ,]", "", m.group(1)))
        b = int(re.sub(r"[ ,]", "", m.group(2))) if m.group(2) else a
        if 0 <= a <= 6500 and 0 <= b <= 6500:
            res.append({"min_m": min(a, b), "max_m": max(a, b), "as_written": m.group(0)[:60]})
    return res


def _primers(text: str) -> list[str]:
    seqs = []
    for m in _PRIMER.finditer(text):
        s = m.group(1)
        if len(set(s)) >= 3 and sum(c in "ACGT" for c in s) / len(s) >= 0.8:
            seqs.append(s)
    return sorted(set(seqs))


def _software(text: str) -> list[dict]:
    out = {}
    for m in _SOFT_RX.finditer(text):
        name, ver = m.group(1), m.group(2) or ""
        if name == "R" and not _R_RX.search(text[m.start():m.start() + 60]):
            continue
        if name in ("Network", "Tracer", "STRUCTURE", "Stan", "TCS", "MSD", "CLC", "Excel", "Python", "SAS") and not \
                re.search(r"software|program|package|version|v\.?\s*\d|\(|statistic|analys", text[m.start():m.end() + 40], re.I):
            continue
        key = {"Maxent": "MaxEnt", "BLASTn": "BLAST", "QIIME 2": "QIIME2", "EpiInfo": "Epi Info", "Polo Plus": "PoloPlus",
               "Microsoft Excel": "Excel", "GraphPad": "GraphPad Prism", "ArcMap": "ArcGIS"}.get(name, name)
        key = re.sub(r"^MEGA\s*(X|\d+)$", "MEGA", key)
        if key not in out or (ver and not out[key]):
            out[key] = ver
    return [{"name": k, "version": v} for k, v in sorted(out.items())]


def _kits(text: str) -> dict:
    vendors = sorted({re.sub(r"\s+GmbH$", "", v.group(1)).replace("QIAGEN", "Qiagen").replace("TaKaRa", "Takara")
                      .replace("TIANGEN", "Tiangen").replace("BioRad", "Bio-Rad").replace("ThermoFisher", "Thermo Fisher")
                      for v in _VENDOR_RX.finditer(text)})
    kits = _kit_names(text)
    return {"vendors": vendors, "kits": kits}


def _stats(text: str) -> list[str]:
    return sorted(k for k, rx in _STATS_RX.items() if rx.search(text))


def scan_text(text: str, data_text: str = "") -> dict:
    """Rule-based facts of one text (Methods + Results + tables). data_text: the data-availability section."""
    t = G.S(text)
    d = G.S(data_text)
    acc = _accessions(t + "\n" + d)
    return {**acc, "coordinates": _coords(t), "altitude": _altitude(t), "primers": _primers(t),
            "software": _software(t), **_kits(t), "stats": _stats(t),
            "data_statement": bool(d.strip()), "data_where": sorted(k for k, rx in _REPOS_RX.items() if rx.search(d))}


METHODS_RESULTS = ("methods", "results", "results_discussion", "case_report")
DATA_SECTIONS = ("data_availability", "code_availability")


def scan_store(sections: pd.DataFrame, objects: pd.DataFrame | None = None, docs: pd.DataFrame | None = None,
               kinds=METHODS_RESULTS) -> pd.DataFrame:
    """One row per work: rule-based facts from Methods + Results (+ table text) and the data statement.
    List / dict columns are JSON strings (parquet-friendly); counts are plain columns."""
    s = sections.sort_values(["work_id", "order"])
    body = s[s["canonical"].isin(kinds)].groupby("work_id")["text"].agg(lambda x: "\n\n".join(map(G.S, x)))
    data = s[s["canonical"].isin(DATA_SECTIONS)].groupby("work_id")["text"].agg(lambda x: "\n".join(map(G.S, x)))
    if objects is not None and len(objects):
        o = objects.assign(t=objects["caption"].fillna("").astype(str) + "\n" + objects["text"].fillna("").astype(str))
        tabs = o.groupby("work_id")["t"].agg("\n\n".join)
    else:
        tabs = pd.Series(dtype=str)
    ids = sorted(set(sections["work_id"]) | set(tabs.index))          # every work, zeros when nothing is found
    rows = []
    for w in ids:
        f = scan_text(G.S(body.get(w, "")) + "\n\n" + G.S(tabs.get(w, "")), G.S(data.get(w, "")))
        rows.append({"work_id": w, "n_accessions": f["n_accessions"], "n_deposited": f["n_deposited"],
                     "n_coordinates": len(f["coordinates"]), "n_primers": len(f["primers"]),
                     "n_software": len(f["software"]), "has_data_statement": f["data_statement"],
                     **{k: json.dumps(f[k], ensure_ascii=False) for k in
                        ("accessions", "deposited", "ranges", "accession_kinds", "coordinates", "altitude", "primers",
                         "software", "vendors", "kits", "stats", "data_where")}})
    return pd.DataFrame(rows)


def explode(scan: pd.DataFrame, col: str) -> pd.DataFrame:
    """Long table from a JSON list column of scan_store (one row per work x item)."""
    r = []
    for w, v in zip(scan["work_id"], scan[col]):
        for it in json.loads(v or "[]"):
            r.append({"work_id": w, **(it if isinstance(it, dict) else {col: it})})
    return pd.DataFrame(r)


# --------------------------------------------------------------------------------------------- B · LLM
FACTS_VERSION = "gtra-facts-ft-pilot-v1"
COLLECTION = ["dragging", "flagging", "co2_trap", "from_hosts", "from_humans", "walking_or_visual", "burrow_nest",
              "environment_other", "lab_colony", "museum_collection", "not_stated", "other"]
IDENTIFICATION = ["morphology", "molecular", "morphology_and_molecular", "not_stated"]
SAMPLE_TYPES = ["tick", "host_blood", "host_tissue", "host_serum", "human_blood", "human_serum", "human_other",
                "environment", "other"]
STAGES = ["larva", "nymph", "adult", "female", "male", "mixed", "not_stated"]
TESTS = ["conventional_pcr", "qpcr", "nested_pcr", "lamp", "reverse_line_blot", "sequencing_ngs", "elisa", "ifa",
         "other_serology", "culture", "microscopy", "rapid_test", "other"]
LAB_STEPS = ["tick_identification", "pathogen_detection", "sequencing", "serology", "culture_isolation",
             "bioassay", "data_analysis_modelling", "other"]
CONTROL_KINDS = ["acaricide_bioassay", "resistance_genotyping", "vaccine", "field_intervention", "biocontrol",
                 "repellent", "botanical", "other"]
METRICS = ["lc50", "lc90", "lc99", "ld50", "resistance_ratio", "mortality_pct", "efficacy_pct", "reduction_pct",
           "inhibition_pct", "mutation_frequency_pct", "other"]

FACTS_PROMPT = f"""You extract the measured facts of tick research papers for a global atlas used by biologists,
public-health and veterinary agencies, and science-of-science researchers. Each record has TITLE, ABSTRACT,
KEYWORDS and the full METHODS AND RESULTS (with tables as tab-separated text when available). Report only what THIS
study did or found, never results cited from other studies. Copy names and places AS WRITTEN. Numbers must be in the
text: never compute, estimate or guess a number; use null when it is not given.

Return ONLY a JSON array, one object per record, same order, with keys:
- i: record number.
- sampling: {{
    "collection_methods": list from {COLLECTION};
    "n_sites": integer or null; "n_ticks_collected": integer or null; "n_hosts_examined": integer or null;
    "n_people": integer or null (people sampled or surveyed);
    "duration": sampling duration or dates as written, or "";
    "identification": one of {IDENTIFICATION}; "identification_key": key or reference used, as written, or "" }}
- prevalence: list, one record per pathogen x tested organism, split by life stage, place or period ONLY when the
  paper reports them separately (also give the overall total as a record with level "total" when reported). Keys:
  "pathogen" (as written), "tested_organism" (tick or host species as written, or "humans"),
  "sample_type" from {SAMPLE_TYPES}, "life_stage" from {STAGES}, "place" (as written or ""), "country" (ISO 3166
  alpha-3 or ""), "period" (as written or ""), "n_tested" (integer or null), "n_positive" (integer or null; 0 for a
  negative result), "unit" ("individuals" or "pools"), "pool_size" (integer or null), "prevalence_pct" (as reported,
  number or null), "test" from {TESTS}, "level" ("total" or "subgroup"), "evidence" (<= 25 words, or "Table n").
  Include negative results (pathogen tested, none found). Not lab-tool organisms (cloning hosts, controls, panels).
- lab_work: list of {{"step": from {LAB_STEPS}, "country": ISO alpha-3 of where it was done (from the institution,
  the lab named, or "samples were sent to..."), "institution": as written or "", "evidence": <= 20 words}}.
  Only when the text says where; do not assume it is the sampling country.
- strains: list of {{"organism": as written, "strain": strain, genotype, variant, clade or lineage as written,
  "marker": gene or method that defines it, or ""}}.
- control: list of {{"kind": from {CONTROL_KINDS}, "agent": acaricide, vaccine antigen, product or intervention
  as written, "tick": species as written or "", "place": as written or "", "metric": from {METRICS},
  "value": number or null, "unit": as written or "", "comparison": reference strain, control group or baseline
  as written or "", "mutation": resistance mutation as written or "", "evidence": <= 25 words}}.
- citizen_science: true if the public collected or reported ticks or data, else false.
- collections: list of museum, biobank or reference collections used or where specimens were deposited, as written.
Empty list / null / "" when the paper does not report it.
"""


def message_facts(batch: list[dict]) -> str:
    parts = []
    for i, r in enumerate(batch, 1):
        block = [f"{i}. TITLE: {G.S(r.get('oa_title'))}", f"ABSTRACT: {G.S(r.get('abstract')) or '[no abstract]'}"]
        if G.S(r.get("kw_author")):
            block.append(f"KEYWORDS: {G.S(r.get('kw_author'))}")
        if G.S(r.get("full_text")):
            block.append(f"METHODS AND RESULTS:\n{G.S(r.get('full_text'))}")
        parts.append("\n".join(block))
    return "Extract from each record:\n\n" + "\n\n".join(parts)


def _int(x):
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(str(x).replace(",", "").replace(" ", ""))
        return int(v) if v >= 0 and v == int(v) else None
    except (TypeError, ValueError):
        return None


def _float(x):
    if x is None or isinstance(x, bool):
        return None
    try:
        return float(str(x).replace(",", ".").rstrip("%").strip())
    except (TypeError, ValueError):
        return None


def _enum(x, allowed, default):
    v = G.S(x).strip().lower().replace(" ", "_").replace("-", "_")
    return v if v in allowed else default


def _iso3(x) -> str:
    v = G.S(x).strip().upper()
    return v if re.fullmatch(r"[A-Z]{3}", v) else ""


def _list(x) -> list:
    return x if isinstance(x, list) else []


def validate_facts(o: dict) -> dict | None:
    if not isinstance(o, dict):
        return None
    sp = o.get("sampling") if isinstance(o.get("sampling"), dict) else {}
    sampling = {"collection_methods": sorted({_enum(m, COLLECTION, "other") for m in _list(sp.get("collection_methods"))}),
                "n_sites": _int(sp.get("n_sites")), "n_ticks_collected": _int(sp.get("n_ticks_collected")),
                "n_hosts_examined": _int(sp.get("n_hosts_examined")), "n_people": _int(sp.get("n_people")),
                "duration": G.S(sp.get("duration")).strip(),
                "identification": _enum(sp.get("identification"), IDENTIFICATION, "not_stated"),
                "identification_key": G.S(sp.get("identification_key")).strip()}
    prev = []
    for p in _list(o.get("prevalence")):
        if not isinstance(p, dict) or not G.S(p.get("pathogen")).strip():
            continue
        r = {"pathogen": G.S(p.get("pathogen")).strip(), "tested_organism": G.S(p.get("tested_organism")).strip(),
             "sample_type": _enum(p.get("sample_type"), SAMPLE_TYPES, "other"),
             "life_stage": _enum(p.get("life_stage"), STAGES, "not_stated"), "place": G.S(p.get("place")).strip(),
             "country": _iso3(p.get("country")), "period": G.S(p.get("period")).strip(),
             "n_tested": _int(p.get("n_tested")), "n_positive": _int(p.get("n_positive")),
             "unit": "pools" if G.S(p.get("unit")).lower().startswith("pool") else "individuals",
             "pool_size": _int(p.get("pool_size")), "prevalence_pct": _float(p.get("prevalence_pct")),
             "test": _enum(p.get("test"), TESTS, "other"),
             "level": "total" if G.S(p.get("level")).lower() == "total" else "subgroup",
             "evidence": G.S(p.get("evidence")).strip()}
        prev.append(r)
    lab = [{"step": _enum(x.get("step"), LAB_STEPS, "other"), "country": _iso3(x.get("country")),
            "institution": G.S(x.get("institution")).strip(), "evidence": G.S(x.get("evidence")).strip()}
           for x in _list(o.get("lab_work")) if isinstance(x, dict) and (_iso3(x.get("country")) or G.S(x.get("institution")))]
    strains = [{"organism": G.S(x.get("organism")).strip(), "strain": G.S(x.get("strain")).strip(),
                "marker": G.S(x.get("marker")).strip()}
               for x in _list(o.get("strains")) if isinstance(x, dict) and G.S(x.get("strain")).strip()]
    control = [{"kind": _enum(x.get("kind"), CONTROL_KINDS, "other"), "agent": G.S(x.get("agent")).strip(),
                "tick": G.S(x.get("tick")).strip(), "place": G.S(x.get("place")).strip(),
                "metric": _enum(x.get("metric"), METRICS, "other"), "value": _float(x.get("value")),
                "unit": G.S(x.get("unit")).strip(), "comparison": G.S(x.get("comparison")).strip(),
                "mutation": G.S(x.get("mutation")).strip(), "evidence": G.S(x.get("evidence")).strip()}
               for x in _list(o.get("control")) if isinstance(x, dict) and (G.S(x.get("agent")) or G.S(x.get("mutation")))]
    return {"sampling": sampling, "prevalence": prev, "lab_work": lab, "strains": strains, "control": control,
            "citizen_science": bool(o.get("citizen_science")) if not isinstance(o.get("citizen_science"), str)
            else o.get("citizen_science").strip().lower() == "true",
            "collections": [G.S(x).strip() for x in _list(o.get("collections")) if G.S(x).strip()]}


def tables(answers: dict, sample: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Flat tables from the validated answers: sampling (one row per paper), prevalence, lab_work, strains,
    control (one row per item). A 'parser' column is added from the sample when given."""
    par = sample.set_index("oa_id")["parser"].to_dict() if sample is not None and "parser" in sample else {}
    t = {"sampling": [], "prevalence": [], "lab_work": [], "strains": [], "control": []}
    for w, o in answers.items():
        sp = dict(o.get("sampling") or {})
        sp["collection_methods"] = "; ".join(sp.get("collection_methods") or [])
        t["sampling"].append({"oa_id": w, "parser": par.get(w, ""), **sp,
                              "citizen_science": o.get("citizen_science", False),
                              "collections": "; ".join(o.get("collections") or [])})
        for k in ("prevalence", "lab_work", "strains", "control"):
            for i, it in enumerate(o.get(k) or []):
                t[k].append({"oa_id": w, "parser": par.get(w, ""), "n": i + 1, **it})
    cols = {"sampling": ["oa_id", "parser"], "prevalence": ["oa_id", "parser", "n", "pathogen", "n_tested", "n_positive",
            "prevalence_pct", "unit", "country"], "lab_work": ["oa_id", "parser", "n", "step", "country", "institution"],
            "strains": ["oa_id", "parser", "n", "organism", "strain", "marker"],
            "control": ["oa_id", "parser", "n", "kind", "agent", "metric", "value"]}
    out = {k: pd.DataFrame(v) if v else pd.DataFrame(columns=cols[k]) for k, v in t.items()}
    p = out["prevalence"]
    if len(p):
        ok = p["n_tested"].notna() & p["n_positive"].notna() & p["n_tested"].gt(0)
        p["prevalence_calc_pct"] = (100 * p["n_positive"] / p["n_tested"]).where(ok).round(2)
    return out


def checks(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Automatic checks: positives > tested, reported % far from n_positive / n_tested, missing numbers."""
    p = t["prevalence"]
    if p.empty:
        return pd.DataFrame(columns=["check", "records", "share"])
    n = len(p)
    rows = [("positives > tested", int((p.n_positive > p.n_tested).sum())),
            ("reported % differs from n_pos / n_tested by > 1 point",
             int(((p.prevalence_pct - p.prevalence_calc_pct).abs() > 1).sum())),
            ("n_tested missing", int(p.n_tested.isna().sum())), ("n_positive missing", int(p.n_positive.isna().sum())),
            ("negative results (0 positive)", int((p.n_positive == 0).sum())),
            ("country missing", int(p.country.eq("").sum())), ("pools", int(p.unit.eq("pools").sum()))]
    return pd.DataFrame([{"check": c, "records": k, "share": round(k / n, 3)} for c, k in rows])


def lab_vs_field(t: dict[str, pd.DataFrame], entity_answers: dict | None = None) -> pd.DataFrame:
    """Per paper: field countries (entity study_countries + prevalence countries) vs countries where lab steps were
    done. lab_abroad = at least one lab step in a country where no sampling took place."""
    field = {}
    for w, o in (entity_answers or {}).items():
        field.setdefault(w, set()).update(G.S(c).upper() for c in (o or {}).get("study_countries") or [] if G.S(c))
    for r in t["prevalence"].itertuples() if len(t["prevalence"]) else []:
        if r.country:
            field.setdefault(r.oa_id, set()).add(r.country)
    lab = t["lab_work"]
    rows = []
    for w in sorted(set(lab["oa_id"]) if len(lab) else set()):
        L = lab[lab.oa_id == w]
        lc = sorted(set(L.country) - {""})
        fc = sorted(field.get(w, set()))
        abroad = sorted(set(lc) - set(fc)) if fc else []
        rows.append({"oa_id": w, "field_countries": "; ".join(fc), "lab_countries": "; ".join(lc),
                     "lab_abroad": bool(abroad), "abroad_countries": "; ".join(abroad),
                     "abroad_steps": "; ".join(sorted(set(L[L.country.isin(abroad)].step)))})
    return pd.DataFrame(rows, columns=["oa_id", "field_countries", "lab_countries", "lab_abroad", "abroad_countries",
                                       "abroad_steps"])


def review_sheet(t: dict[str, pd.DataFrame], sample: pd.DataFrame, path, n_papers: int = 30, seed: int = 11) -> dict:
    """Excel with prevalence rows and sampling numbers for n_papers papers (with prevalence records), a 'correct'
    column (yes / no / unsure) and a 'fix' column. Answers already typed in an earlier sheet are kept."""
    p = t["prevalence"]
    papers = p.oa_id.drop_duplicates().sample(min(n_papers, p.oa_id.nunique()), random_state=seed) if len(p) else []
    title = sample.set_index("oa_id")["oa_title"].to_dict()
    pr = p[p.oa_id.isin(papers)].copy()
    pr.insert(1, "title", pr.oa_id.map(title))
    sp = t["sampling"][t["sampling"].oa_id.isin(papers)].copy()
    sp.insert(1, "title", sp.oa_id.map(title))
    sheets = {"prevalence": pr, "sampling": sp,
              "lab_work": t["lab_work"][t["lab_work"].oa_id.isin(papers)].copy(),
              "control": t["control"][t["control"].oa_id.isin(papers)].copy()}
    for k, d in sheets.items():
        d["correct"], d["fix"] = "", ""
        try:
            old = pd.read_excel(path, sheet_name=k, dtype=str).fillna("")
            old = old[old["correct"].str.strip().ne("")]
            key = ["oa_id", "n"] if "n" in d else ["oa_id"]
            if len(old):
                o = old.drop_duplicates(key, keep="last").set_index(key)
                ix = pd.MultiIndex.from_frame(d[key].astype(str)) if len(key) > 1 else d[key[0]].astype(str)
                for c in ("correct", "fix"):
                    d[c] = [o[c].get(k_, "") if k_ in o.index else "" for k_ in ix]
        except Exception:
            pass
        sheets[k] = d
    with pd.ExcelWriter(path) as xw:
        for k, d in sheets.items():
            d.to_excel(xw, sheet_name=k, index=False)
        pd.DataFrame({"how to fill": [
            "correct: yes = matches the paper; no = wrong (then write the right value in 'fix'); unsure.",
            "prevalence: one row per pathogen x tested organism (x stage / place / period when the paper splits them). "
            "Check n_tested, n_positive, unit (individuals or pools) and that it is THIS study's result.",
            "sampling: numbers must be in the paper (no estimates). lab_work: the country where the lab step was done.",
        ]}).to_excel(xw, sheet_name="instructions", index=False)
    return sheets
