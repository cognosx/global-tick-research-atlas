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
_RANGE_RX = re.compile(r"\b([A-Z]{1,2})(\d{5,8})\s*(?:[-–—]|to|through)\s*(?:\1)?(\d{1,8})\b")
_ACC_CONTEXT = re.compile(r"accession|genbank|gen bank|\bena\b|ddbj|sra\b|bioproject|biosample|deposit|"
                          r"submitted|nucleotide sequence|sequence data|ncbi", re.I)
_DEPOSIT = re.compile(r"deposit|submitted|have been (?:assigned|registered|uploaded)|were (?:assigned|registered|"
                      r"uploaded)|(?:are|is) available (?:in|at|under|from)|under (?:the )?accession|"
                      r"(?:obtained|generated|determined|detected|identified|produced) in (?:this|the present|our) (?:study|work)|"
                      r"(?:this|the present|our) (?:study|work).{0,60}accession|from this study|of this work|"
                      r"(?:new|novel) sequences?.{0,60}accession|accession numbers? (?:are|were|is)\b|"
                      r"accession numbers? (?:for|of) (?:the|our|these) (?:new |obtained |novel )?sequences", re.I)
_NOT_ACC = re.compile(r"^(?:[A-Z]{2}\d{6})$")          # shape only; context decides (see _accessions)

_P1 = r"[′'’‘΄`´]"                                       # minute marks seen in parsed text
_P2 = r"(?:[″\"”“]|''|΄΄)"                                 # second marks
_NS = r"(N|S|North|South|Norte|Sur|Sul|Nord|Süd|Sud)\b"
_EW = r"(E|W|O|East|West|Este|Oeste|Leste|Est|Ouest|Ost)\b"
_DEG = r"\s*[°º˚]\s*"
_DMS1 = (r"(\d{1,2})" + _DEG + r"(\d{1,2}(?:[.,]\d+)?)\s*" + _P1 + r"?\s*(?:(\d{1,2}(?:[.,]\d+)?)\s*" + _P2 + r"\s*)?")
_DMS2 = (r"(\d{1,3})" + _DEG + r"(\d{1,2}(?:[.,]\d+)?)\s*" + _P1 + r"?\s*(?:(\d{1,2}(?:[.,]\d+)?)\s*" + _P2 + r"\s*)?")
_SEP = r"[\s,;/]*(?:and\s+|,\s*|(?:lon(?:gitude)?|long\.?)\s*:?\s*)?"
_DMS = re.compile(_DMS1 + _NS + _SEP + _DMS2 + _EW, re.I)
_DMS_LONFIRST = re.compile(_DMS2 + _EW + _SEP + _DMS1 + _NS, re.I)
_DSEP = r"[\s,;/]*(?:and\s+)?(?:(?:lon(?:gitude)?|long\.?|lat(?:itude)?)\s*:?\s*)?"
_DEC = re.compile(r"(\d{1,2}[.,]\d{2,})\s*[°º˚]?\s*" + _NS + _DSEP + r"(\d{1,3}[.,]\d{2,})\s*[°º˚]?\s*" + _EW, re.I)
_DEC_LONFIRST = re.compile(r"(\d{1,3}[.,]\d{2,})\s*[°º˚]?\s*" + _EW + _DSEP + r"(\d{1,2}[.,]\d{2,})\s*[°º˚]?\s*" + _NS, re.I)
_DEC_PAIR = re.compile(r"(?<![\d.])(-?\d{1,2}\.\d{4,})(?:\s*[,;]\s*|\t\s*)(-?\d{1,3}\.\d{4,})(?![\d.])")   # also table cells   # "41.36499, -70.46853"
_COORD_CHARS = str.maketrans({"\u2212": "-", "\u2012": "-", "\u2013": "-", "\u02b9": "'", "\u02bc": "'", "\u02ba": '"',
                              "\u2033": '"', "\u00a0": " ", "\u2009": " ", "\u202f": " "})


def _neg(h: str) -> bool:
    return h.lower()[0] in ("s", "w", "o")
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
_KIT_STOP = {"the", "a", "an", "this", "each", "our", "using", "with", "by", "commercial", "or", "of", "in", "for",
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
        while name and name[0].lower() in ("and", "&"):     # "and" only inside a name ("Blood and Tissue Kit")
            name.pop(0)
        if name and any(c.isupper() for c in name[0]) and len(name) >= 1:
            out.add(re.sub(r"\s+", " ", " ".join(name) + " " + m.group(0))[:80])
    return sorted(out)


_STATS = {
    "chi_square": r"chi[- ]?squared?|χ2|χ²", "fisher_exact": r"fisher'?s? exact", "t_test": r"\bt[- ]test",
    "anova": r"\banova\b|analysis of variance", "kruskal_wallis": r"kruskal", "mann_whitney": r"mann[- ]whitney|wilcoxon",
    "correlation": r"(?:pearson|spearman|kendall)['’]?s?\s*(?:rank\s*)?(?:correlation|coefficient|rho|\br\b|test(?!.{0,5}chi))", "logistic_regression": r"logistic regression",
    "glm": r"generali[sz]ed linear model|\bglms?\b", "glmm": r"generali[sz]ed linear mixed|\bglmms?\b|mixed[- ]effects? model",
    "gam": r"generali[sz]ed additive|(?-i:\bGAMs?\b)", "negative_binomial": r"negative binomial",
    "poisson": r"poisson(?![- –]*boltzmann)",
    "zero_inflated": r"zero[- ]inflated|hurdle model", "survival": r"kaplan|cox (?:proportional|regression)|survival analysis",
    "probit_logit_dose": r"probit|logit analysis|\blc50\b|\blc90\b|\bld50\b", "maxent": r"\bmaxent\b",
    "random_forest": r"random forest", "boosted_trees": r"boosted regression|\bbrt\b|gradient boosting|xgboost",
    "ensemble_sdm": r"biomod|ensemble (?:model|forecast)", "kriging_spatial": r"kriging|spatial autocorrelation|moran'?s",
    "bayesian": r"bayesian (?:model|regression|hierarch|statistic|framework|approach|analysis of (?!phylo)|spatial|occupancy|"
                r"network|estimat)|hierarchical bayesian|\binla\b|(?<!phylogenetic )mcmc(?!.{0,40}(?:tree|phylo|beast|mrbayes))",
    "phylogenetic_ml_bi": r"maximum[- ]likelihood (?:tree|phylogen|method)|neighbou?r[- ]joining|bayesian inference|"
                          r"bayesian phylogen|mrbayes|phylogenetic tree",
    "pooled_prevalence": r"minimum infection rate|(?-i:\bMIRs?\b)|maximum likelihood estimat\w* (?:\(mle\) )?of (?:infection|prevalence)|"
                         r"pooled prevalence|pooledinfrate|infection rate.{0,30}pools?",
    "confidence_interval": r"95\s?%\s?(?:ci|confidence)", "odds_ratio": r"odds ratio",
    "diversity_indices": r"shannon|simpson|chao1|alpha[- ]diversity|beta[- ]diversity|permanova",
}
_STATS_RX = {k: re.compile(v, re.I) for k, v in _STATS.items()}
_REPOS = {"genbank_ena_ddbj": r"genbank|\bena\b|european nucleotide|ddbj|\bncbi\b|\bsra\b", "dryad": r"dryad",
          "zenodo": r"zenodo", "figshare": r"figshare", "github": r"github|gitlab", "osf": r"\bosf\b|open science framework",
          "mendeley_data": r"mendeley ?data", "gbif": r"\bgbif\b", "vectorbase": r"vectorbase|veupathdb",
          "supplementary": r"supplementar|additional file|supporting information", "upon_request": r"(?:up)?on (?:reasonable )?request|from the "
          r"corresponding author|made available by the authors|available from the authors|contact the (?:corresponding )?author",
          "repository_unnamed": r"online repositor|public repositor", "within_article": r"within the (?:article|paper|manuscript)|in this article|included in"}
_REPOS_RX = {k: re.compile(v, re.I) for k, v in _REPOS.items()}


_ABBR_END = re.compile(r"(?:\b(?:no|nos|nr|e\.g|i\.e|et al|sp|spp|ssp|subsp|var|fig|figs|tab|ca|approx|vs|cf|"
                       r"st|dr|prof|ref|refs|vol|pp|resp)\.|\b[A-Z][a-z]?\.)$", re.I)


def _sentences(text: str) -> list[str]:
    """Sentences; no break after abbreviations ('accession no. KX...', 'R. africae', 'et al.', 'Fig. 2')."""
    out = []
    for part in re.split(r"\n\s*\n", text):
        part = re.sub(r"\s*\n\s*", " ", part)
        buf = ""
        for piece in re.split(r"(?<=[.])\s+(?=[A-Z(])", part):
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
            pre, sa, sb = m.group(1), m.group(2), m.group(3)
            if len(sb) < len(sa):                          # "PQ720759–71" -> PQ720771
                sb = sa[:len(sa) - len(sb)] + sb
            a, b = int(sa), int(sb)
            if 0 < b - a < 5000 and len(sa) == len(sb):
                r = (f"{pre}{sa}", f"{pre}{sb}", b - a + 1, dep)
                old = [x for x in ranges if x[:2] == r[:2]]
                if not old:
                    ranges.append(r)                       # same range written twice is counted once
                elif dep and not old[0][3]:
                    ranges[ranges.index(old[0])] = r
        for kind, rx in _ACC_RX.items():
            for m in rx.finditer(sent):
                acc = m.group(0)
                if kind == "nucleotide" and not _ACC_CONTEXT.search(sent):
                    continue
                found.setdefault(acc, kind)
                if dep:
                    deposited.add(acc)
    def _union(rs):                                       # overlapping ranges counted once
        by = {}
        for a, b, n, d in rs:
            pre = re.match(r"[A-Z]+", a).group(0)
            by.setdefault(pre, []).append((int(a[len(pre):]), int(b[len(pre):])))
        tot = 0
        for iv in by.values():
            iv.sort(); cur = None
            for a, b in iv:
                if cur and a <= cur[1] + 1:
                    cur[1] = max(cur[1], b)
                else:
                    tot += (cur[1] - cur[0] + 1) if cur else 0
                    cur = [a, b]
            tot += (cur[1] - cur[0] + 1) if cur else 0
        return tot
    n_range = _union(ranges)
    n_range_dep = _union([r for r in ranges if r[3]])
    in_range = {x for r in ranges for x in (r[0], r[1])}
    singles = [a for a in found if a not in in_range]
    return {"accessions": sorted(found), "accession_kinds": sorted(set(found.values())),
            "n_accessions": len(singles) + n_range, "n_deposited": len([a for a in singles if a in deposited]) + n_range_dep,
            "deposited": sorted(deposited), "ranges": [list(r) for r in ranges]}


def _num(x: str) -> float:
    return float(str(x).replace(",", "."))


def _coords(text: str) -> list[dict]:
    """Coordinates written in the text: degrees-minutes-seconds and decimal degrees with hemisphere letters or words
    (either order, "and Longitude" between), signed decimals after lat / GPS, and bare signed pairs with >= 4
    decimals ("41.36499, -70.46853"). Unicode minus and prime marks are normalised first."""
    text = G.S(text).translate(_COORD_CHARS)
    out = []
    dms = lambda d, m_, s_: _num(d) + _num(m_) / 60 + (_num(s_) / 3600 if s_ else 0)
    for m in _DMS.finditer(text):
        d1, m1, s1, h1, d2, m2, s2, h2 = m.groups()
        out.append((dms(d1, m1, s1) * (-1 if _neg(h1) else 1), dms(d2, m2, s2) * (-1 if _neg(h2) else 1), m.group(0)))
    for m in _DMS_LONFIRST.finditer(text):
        d2, m2, s2, h2, d1, m1, s1, h1 = m.groups()
        out.append((dms(d1, m1, s1) * (-1 if _neg(h1) else 1), dms(d2, m2, s2) * (-1 if _neg(h2) else 1), m.group(0)))
    for m in _DEC.finditer(text):
        lat, h1, lon, h2 = _num(m.group(1)), m.group(2), _num(m.group(3)), m.group(4)
        out.append((lat * (-1 if _neg(h1) else 1), lon * (-1 if _neg(h2) else 1), m.group(0)))
    for m in _DEC_LONFIRST.finditer(text):
        lon, h2, lat, h1 = _num(m.group(1)), m.group(2), _num(m.group(3)), m.group(4)
        out.append((lat * (-1 if _neg(h1) else 1), lon * (-1 if _neg(h2) else 1), m.group(0)))
    for m in _DEC_SIGNED.finditer(text):
        out.append((_num(m.group(1)), _num(m.group(2)), m.group(0)))
    for m in _DEC_PAIR.finditer(text):
        out.append((_num(m.group(1)), _num(m.group(2)), m.group(0)))
    seen, res = set(), []
    for lat, lon, w in out:
        k = (round(lat, 4), round(lon, 4))
        if abs(lat) <= 90 and abs(lon) <= 180 and k not in seen and not (lat == 0 and lon == 0):
            seen.add(k)
            res.append({"lat": round(lat, 5), "lon": round(lon, 5), "as_written": w.strip()[:80]})
    return res


_ALT_KW = re.compile(r"(?:altitude|elevation|alt\.)\s*(?:of|:|=|was|is|about|ca\.?|approximately|~|≈)?\s*(?:of\s*)?"
                     r"(\d{1,2}[ ,]?\d{3}|\d{1,4})(?:\s*(?:m\s*)?(?:[-–—]|to|and)\s*(\d{1,2}[ ,]?\d{3}|\d{1,4}))?\s*"
                     r"(?:m|meters|metres)\b", re.I)


def _altitude(text: str) -> list[dict]:
    res = []
    for m in _ALT_KW.finditer(text):
        a = int(re.sub(r"[ ,]", "", m.group(1)))
        b = int(re.sub(r"[ ,]", "", m.group(2))) if m.group(2) else a
        if 0 <= a <= 6500 and 0 <= b <= 6500:
            res.append({"min_m": min(a, b), "max_m": max(a, b), "as_written": m.group(0)[:60]})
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


# marker genes named in Methods (rules, no LLM): which loci studies use, how comparable they are
GENES = {"16S rRNA": r"16S(?:\s*r(?:RNA|DNA))?", "12S rRNA": r"12S(?:\s*r(?:RNA|DNA))?", "18S rRNA": r"18S(?:\s*r(?:RNA|DNA))?",
         "28S rRNA": r"28S", "ITS": r"\bITS[-\s]?[12]?\b|internal transcribed spacer", "COI / cox1": r"\bCOI\b|\bcox[-\s]?1\b|cytochrome c oxidase subunit I\b",
         "cytb": r"\bcyt\s?b\b|cytochrome b\b", "gltA": r"\bgltA\b|citrate synthase", "ompA": r"\bompA\b", "ompB": r"\bompB\b",
         "sca4 / gene D": r"\bsca4\b|\bgene D\b", "17 kDa": r"17[-\s]?kDa", "groEL / groESL": r"\bgroE(?:L|SL)\b|\bgroESL\b",
         "msp (Anaplasma)": r"\bmsp[1-5][ab]?\b", "flaB / fla": r"\bfla[AB]?\b|flagellin", "ospA / ospC": r"\bosp[ABC]\b",
         "IGS (rrs-rrlA)": r"\bIGS\b|rrs[-\s]rrl[aA]|5S[-\s]23S", "MLST": r"\bMLST\b|multilocus sequence typing",
         "glpQ": r"\bglpQ\b", "dsb": r"\bdsb\b", "p44 / msp2": r"\bp44\b", "ankA": r"\bankA\b", "gp36 / trp": r"\bgp36\b|\btrp(?:32|36|19)\b",
         "S segment": r"\bS[-\s]segment\b|\bnucleoprotein gene\b", "NS5 / E (flavivirus)": r"\bNS5\b|\benvelope (?:protein )?gene\b",
         "kdr / sodium channel": r"\bkdr\b|sodium channel", "Bm86": r"\bBm86\b|\bBm95\b", "IS1111 (Coxiella)": r"\bIS1111\b",
         "whole genome": r"whole[-\s]genome|\bWGS\b", "metagenomics / 16S amplicon NGS": r"metagenom|amplicon sequencing|metabarcod"}
_GENES_RX = {k: re.compile(v, re.I if k not in ("ITS", "COI / cox1", "IGS (rrs-rrlA)", "MLST", "S segment") else 0) for k, v in GENES.items()}


def genes(text: str) -> list[str]:
    t = G.S(text)
    return sorted(k for k, rx in _GENES_RX.items() if rx.search(t))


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
    return {**acc, "coordinates": _coords(t), "altitude": _altitude(t), "primers": _primers(t), "genes": genes(t),
            "software": _software(t), **_kits(t), "stats": _stats(t),
            "data_statement": bool(d.strip()), "data_where": sorted(k for k, rx in _REPOS_RX.items() if rx.search(d))}


# permits, data / code links, figure kinds (rules, no LLM)
PERMITS = {"field_permit": r"(?:collection|collecting|sampling|research|field(?:work)?|scientific) permits?|permits? (?:no\.?|number|#)|"
                           r"permission (?:was|were) (?:granted|obtained) (?:from|by) (?:the )?(?:\w+ ){0,4}(?:wildlife|park|forest|authorit)",
           "export_import": r"export permit|import permit|Nagoya|access and benefit[- ]sharing|\bABS\b permit|\bCITES\b|"
                            r"material transfer agreement|\bMTA\b|veterinary (?:import|export) permit",
           "landowner_consent": r"(?:landowners?|farmers?|owners?) (?:gave|provided|granted) (?:their )?(?:verbal |written |oral )?"
                                r"(?:consent|permission)|(?:informed )?consent (?:was|were) obtained from (?:the )?(?:animal |dog |livestock )?owners"}
_PERMITS_RX = {k: re.compile(v, re.I) for k, v in PERMITS.items()}
LINKS = {"github": r"github\.com/", "gitlab": r"gitlab\.", "zenodo": r"zenodo", "dryad": r"datadryad|\bdryad\b",
         "figshare": r"figshare", "osf": r"osf\.io", "gbif": r"gbif\.org|\bGBIF\b", "vectorbase": r"vectorbase|veupathdb",
         "dataverse": r"dataverse", "mendeley_data": r"data\.mendeley", "protocols_io": r"protocols\.io"}
_LINKS_RX = {k: re.compile(v, re.I) for k, v in LINKS.items()}
FIGURES = {"map": r"\bmaps?\b|study (?:area|site)s?|sampling (?:sites?|locations?|localities)|location of",
           "phylogeny": r"phylogen|\btree\b|maximum[- ]likelihood|neighbou?r[- ]joining|bayesian inference",
           "distribution_model": r"maxent|habitat suitability|(?:species )?distribution model|predicted (?:distribution|occurrence)|"
                                 r"risk map|ecological niche",
           "photo_tick": r"(?:dorsal|ventral) view|scutum|capitulum|photomicrograph|\bSEM\b|scanning electron"}
_FIG_RX = {k: re.compile(v, re.I) for k, v in FIGURES.items()}


def permits(text: str) -> list[str]:
    return sorted(k for k, rx in _PERMITS_RX.items() if rx.search(G.S(text)))


def data_links(text: str) -> list[str]:
    return sorted(k for k, rx in _LINKS_RX.items() if rx.search(G.S(text)))


def figure_kinds(captions) -> list[str]:
    c = "\n".join(map(G.S, captions))
    return sorted(k for k, rx in _FIG_RX.items() if rx.search(c))


METHODS_RESULTS = ("methods", "results", "results_discussion", "case_report")
ETHICS_SECTIONS = ("ethics", "declarations", "acknowledgements")
DATA_SECTIONS = ("data_availability", "code_availability")


def scan_store(sections: pd.DataFrame, objects: pd.DataFrame | None = None, docs: pd.DataFrame | None = None,
               kinds=METHODS_RESULTS) -> pd.DataFrame:
    """One row per work: rule-based facts from Methods + Results (+ table text) and the data statement.
    List / dict columns are JSON strings (parquet-friendly); counts are plain columns."""
    s = sections.sort_values(["work_id", "order"])
    body = s[s["canonical"].isin(kinds)].groupby("work_id")["text"].agg(lambda x: "\n\n".join(map(G.S, x)))
    data = s[s["canonical"].isin(DATA_SECTIONS)].groupby("work_id")["text"].agg(lambda x: "\n".join(map(G.S, x)))
    eth = s[s["canonical"].isin(ETHICS_SECTIONS)].groupby("work_id")["text"].agg(lambda x: "\n".join(map(G.S, x)))
    if objects is not None and len(objects):
        o = objects.assign(t=objects["caption"].fillna("").astype(str) + "\n" + objects["text"].fillna("").astype(str))
        tabs = o.groupby("work_id")["t"].agg("\n\n".join)
        figs = objects[objects["kind"].ne("table")].groupby("work_id")["caption"].agg(list) if "kind" in objects else pd.Series(dtype=object)
    else:
        tabs, figs = pd.Series(dtype=str), pd.Series(dtype=object)
    ids = sorted(set(sections["work_id"]) | set(tabs.index))          # every work, zeros when nothing is found
    rows = []
    for w in ids:
        f = scan_text(G.S(body.get(w, "")) + "\n\n" + G.S(tabs.get(w, "")), G.S(data.get(w, "")))
        rows.append({"work_id": w, "n_accessions": f["n_accessions"], "n_deposited": f["n_deposited"],
                     "n_coordinates": len(f["coordinates"]), "n_primers": len(f["primers"]), "genes": "; ".join(f["genes"]),
                     "n_software": len(f["software"]), "has_data_statement": f["data_statement"],
                     "permits": "; ".join(permits(G.S(body.get(w, "")) + "\n" + G.S(eth.get(w, "")))),
                     "data_links": "; ".join(data_links(G.S(body.get(w, "")) + "\n" + G.S(data.get(w, "")))),
                     "figure_kinds": "; ".join(figure_kinds(figs.get(w, []) if isinstance(figs.get(w, []), list) else [])),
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
FACTS_VERSION = "gtra-facts-ft-pilot-v8"            # v8 = v7 + "environment" + "risk_factors"
# v7 (2026-12-07): "coinfections"
# v6 (2026-12-07): "reporting": what the methods report (checklist)
# v5 (run 2026-12-06): "source": host the tested ticks came from
# v4 (run 2026-12-06): split_by, every table row, other_arthropod, once
# v3 (run 2026-12-05): collected vs tested counts, no sums, key names; lost some subgroup rows -> v4 asks for them
COLLECTION = ["dragging", "flagging", "co2_trap", "from_hosts", "from_humans", "walking_or_visual", "burrow_nest",
              "environment_other", "lab_colony", "museum_collection", "not_stated", "other"]
IDENTIFICATION = ["morphology", "molecular", "morphology_and_molecular", "not_stated"]
SAMPLE_TYPES = ["tick", "other_arthropod", "host_blood", "host_tissue", "host_serum", "human_blood", "human_serum",
                "human_other", "environment", "other"]
STAGES = ["larva", "nymph", "adult", "female", "male", "mixed", "not_stated"]
TESTS = ["conventional_pcr", "qpcr", "nested_pcr", "lamp", "reverse_line_blot", "sequencing_ngs", "elisa", "ifa",
         "other_serology", "culture", "microscopy", "rapid_test", "other"]
LAB_STEPS = ["tick_identification", "pathogen_detection", "sequencing", "serology", "culture_isolation",
             "bioassay", "data_analysis_modelling", "other"]
SETTINGS = ["field", "experimental", "clinical", "compilation"]
PROVIDERS = ["research_institution", "public_health_agency", "commercial_service", "other"]
CONTROL_KINDS = ["acaricide_bioassay", "resistance_genotyping", "vaccine", "field_intervention", "biocontrol",
                 "repellent", "botanical", "other"]
HABITATS = ["forest", "woodland_savanna", "grassland_pasture", "shrubland", "wetland", "agricultural", "urban_periurban",
            "household_kennel_farm_buildings", "desert_arid", "mountain", "coastal", "other"]
RISK_MEASURES = ["odds_ratio", "risk_ratio", "prevalence_ratio", "hazard_ratio", "incidence_rate_ratio", "other"]
LOCATION_PRECISION = ["coordinates", "locality", "region", "country_only", "not_stated"]
DATE_PRECISION = ["exact_dates", "month_year", "year_only", "not_stated"]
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
    "n_sites": integer or null; "n_ticks_collected": integer or null (ticks COLLECTED in total);
    "n_ticks_tested": integer or null (ticks TESTED in the lab, often a subset: "1,054 ticks were removed ... 167 were
    chosen for this study" -> collected 1054, tested 167); "n_hosts_examined": integer or null;
    "n_people": integer or null (people sampled or surveyed);
    "counts_as_written": list of the count phrases as written ("369 bird-feeding I. ricinus", "2,918 ticks in 2020"),
    each <= 12 words, when the paper gives counts per year, site, host group or species instead of one total;
    "duration": sampling duration or dates as written, or "";
    "identification": one of {IDENTIFICATION}; "identification_key": the key, author or guide named (e.g. "Walker et
    al. 2003", "Estrada-Peña"), never a citation number like "[23]"; "" if only a number is given }}
  Copy every number as written: never add up sub-counts (if the paper gives 153 + 89 + 100 + 93 and no total, leave
  n_ticks_collected null and list the parts in counts_as_written); a number only in a table is fine.
- prevalence: list, one record per pathogen x tested organism, split by life stage, place or period ONLY when the
  paper reports them separately (also give the overall total as a record with level "total" when reported). Keys:
  "setting" from {SETTINGS} (field = ticks / hosts / people sampled in the field; experimental = lab infection,
  transmission or vector-competence experiments, lab colonies; clinical = patients or clinical cases; compilation =
  numbers compiled from other studies, e.g. in a review or meta-analysis),
  "pathogen" (as written), "tested_organism" (tick or host species as written, or "humans"),
  "source" (for ticks or other arthropods: the host they were removed from, as written, e.g. "cattle", "dogs",
  "Sciurus vulgaris"; "vegetation" for questing ticks collected by flagging / dragging / traps; "" when not stated
  or for host / human samples; when results are given per host, one record per host with its own source),
  "sample_type" from {SAMPLE_TYPES} (fleas, lice, mites, mosquitoes = other_arthropod), "life_stage" from {STAGES}, "place" (as written or ""), "country" (ISO 3166
  alpha-3 or ""), "period" (as written or ""), "n_tested" (integer or null), "n_positive" (integer or null; 0 for a
  negative result), "unit" ("individuals" or "pools"), "pool_size" (integer or null), "prevalence_pct" (as reported,
  number or null), "test" from {TESTS}, "level" ("total" or "subgroup"), "split_by" (for a subgroup: what it is split by, one
  of "life_stage", "sex", "place", "period", "host", "tick_species", "other"; "" for a total; when a paper splits the
  same ticks two ways, e.g. by sex and by stage, give both sets, each with its own split_by), "evidence" (<= 25
  words, or "Table n"). Report each record once. When a table or the text gives results per year, site, life
  stage, sex, host or species, give one record per row or cell (n tested and n positive of that row) AND the total:
  never keep only the total when the breakdown is reported.
  Include negative results (pathogen tested, none found). Not lab-tool organisms (cloning hosts, controls, panels).
  n_tested is the number of ticks / hosts / people / pools TESTED for that pathogen, never the number positive for
  another pathogen (if the paper says "41 of 67 Borrelia-positive ticks were B. afzelii", n_tested = the ticks
  tested, n_positive = 41, and put the 67 in "of_positive" instead). "pathogen" must be a microorganism or virus:
  no generic words ("tick-borne pathogens", "TBPs") unless the paper gives no names.
- of_positive: (inside each prevalence record) integer or null, as above.
- coinfections: list, one record per combination of 2+ pathogens found TOGETHER in the same tick, pool, host or
  person, as reported by THIS study: {{"pathogens": list of the pathogen names as written (2 or more),
  "organism": tick or host species as written, or "humans", "unit" ("individuals" or "pools"),
  "n_coinfected": integer or null, "n_tested": integer or null (the ticks / hosts / people tested for these
  pathogens), "place": as written or "", "country": ISO alpha-3 or "", "evidence": <= 25 words, or "Table n"}}.
  [] when the paper reports no co-infection or did not look; a co-infection rate without counts is fine (counts
  null, rate in the evidence). Not: two pathogens in different ticks of the same pool series, or co-occurrence
  in the same area.
- infestation: list of {{"host": as written, "tick": species as written or "ticks", "place": as written or "",
  "country": ISO alpha-3 or "", "n_examined": integer or null, "n_infested": integer or null,
  "evidence": <= 25 words}}: hosts examined for ticks (tick infestation prevalence), NOT in prevalence.
- lab_work: list of {{"step": from {LAB_STEPS}, "country": ISO alpha-3 of where it was done (from the institution,
  the lab named, or "samples were sent to..."), "institution": as written or "", "provider": from {PROVIDERS}
  (commercial_service = a company paid for a service, e.g. Macrogen, Eurofins sequencing), "evidence": <= 20 words}}.
  Only when the text says where; do not assume it is the sampling country. A software company is not a lab step.
- strains: list of {{"organism": as written, "strain": strain, genotype, variant, clade or lineage as written,
  "marker": gene or method that defines it, or ""}}.
- control: list of {{"kind": from {CONTROL_KINDS}, "agent": acaricide, vaccine antigen, product or intervention
  as written, "tick": species as written or "", "place": as written or "", "metric": from {METRICS},
  "value": number or null, "unit": as written or "", "comparison": reference strain, control group or baseline
  as written or "", "mutation": resistance mutation as written or "", "evidence": <= 25 words}}.
- reporting: {{ what the METHODS AND RESULTS report, for a reporting-quality checklist; judge only from the text:
    "location_precision": the most precise sampling location given, one of {LOCATION_PRECISION} (coordinates = GPS
    coordinates of sites; locality = named villages, farms, parks; region = province, state, district only);
    "date_precision": the most precise sampling time given, one of {DATE_PRECISION};
    "sample_size_rationale": true if the paper explains how the sample size was chosen (power or sample size
    calculation, formula, or a stated reason), else false;
    "assay_controls": true if positive and / or negative controls are stated for the lab tests, false if lab tests
    are described without controls, null if there are no lab tests;
    "prevalence_uncertainty": true if confidence intervals (or another uncertainty measure) are given for
    prevalence or infection rates, false if rates are given without them, null if there are no rates;
    "statistical_tests": true if statistical tests or models are used (chi-square, regression, ...), else false;
    "negative_results": true if the paper reports a test, pathogen or site with no positive result, else false;
    "limitations_in_methods": true if the methods or results state a limitation of the data or methods, else false }}
- environment: {{ conditions of the sampling sites as reported by THIS study: "habitats": list from {HABITATS};
    "land_use": as written or ""; "altitude": range as written (e.g. "450-1,200 m") or ""; "temperature": as
    written (e.g. "mean 18 °C", "15-27 °C during sampling") or ""; "humidity": as written or "";
    "season": sampling season(s) as written or ""; "climate_data_used": true if weather / climate variables were
    measured or analysed (loggers, station data, WorldClim, NDVI), else false }}
- risk_factors: list, one record per factor tested for an association with infection, seropositivity,
  infestation or disease, ONLY when a measure of association or a p-value is reported: {{"outcome": what (e.g.
  "anti-CCHFV IgG", "Theileria infection", "tick infestation"), "population": tested population as written
  ("cattle", "farmers", "dogs"), "factor": the factor as written ("age > 5 years", "contact with livestock",
  "acaricide use"), "measure": one of {RISK_MEASURES}, "value": number or null, "ci_low": number or null,
  "ci_high": number or null, "p_value": number or null (as written; "<0.001" -> 0.001), "adjusted": true for a
  multivariable / adjusted estimate, false for crude, "significant": true / false as the paper reports,
  "evidence": <= 25 words or "Table n"}}. [] when no association is tested.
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


_COMMERCIAL = re.compile(
    r"\b(macrogen|eurofins|genewiz|azenta|solgent|biofact|bionics|cosmogenetech|genotech|bioneer|source bioscience|"
    r"lgc|microsynth|gatc|seqwright|retrogen|psomagen|novogene|bgi\b|beijing genomics|sangon|tsingke|genscript|"
    r"inqaba|ibis biosciences|idexx|antech|laboklin|synlab|quest diagnostics|labcorp|biomnis|integrated dna|"
    r"\bidt\b|operon|invitrogen|thermo fisher|life technologies|applied biosystems|qiagen|illumina|psomagen|"
    r"first base|apical scientific|ecogen|stab vida|secugen|macrogen europe|admera|plasmidsaurus|"
    r"ltd\b|limited\b|gmbh\b|inc\b|inc\.|llc\b|co\.,? ltd|s\.a\.s?\b|s\.r\.l\b|b\.v\.|corp\b|company)", re.I)
_SOFTWARE_CO = re.compile(r"graphpad|\bsas institute|ibm\b|spss|esri|microsoft|mathworks|statsoft", re.I)
_PUBLIC = re.compile(r"\b(cdc|centers? for disease control|public health|ministry|national institute|"
                     r"institut pasteur|pasteur institute|robert koch|rivm|ecdc|who\b|veterinary laborator|"
                     r"reference laborator|national reference|state laborator|department of agriculture|usda|apha|"
                     r"anses|fli\b|friedrich-loeffler)", re.I)


def provider_type(institution, given=None) -> str:
    """research_institution / public_health_agency / commercial_service / software (not a lab step). Names decide
    first (a company name is commercial whatever the model said); otherwise the model's value."""
    t = G.S(institution)
    if _SOFTWARE_CO.search(t):
        return "software"
    if _COMMERCIAL.search(t) and not re.search(r"universit|institut|college|school|hospital|faculty", t, re.I):
        return "commercial_service"
    if _PUBLIC.search(t):
        return "public_health_agency"
    g = _enum(given, PROVIDERS, "")
    return g or ("research_institution" if t.strip() else "other")


_GENERIC_PATHOGEN = re.compile(r"^(tick[- ]borne pathogens?|tbps?|tbps \(.*\)|pathogens?|tick-borne pathogens \(tbps\)|"
                               r"microorganisms?|bacteria|viruses|protozoa|haemoparasites|hemoparasites)$", re.I)
_INFEST = re.compile(r"infest", re.I)
_FRACTION = re.compile(r"\b(\d{1,3}(?:,\d{3})+|\d{1,6})\s*(?:/|of|out of)\s*(\d{1,3}(?:,\d{3})+|\d{1,6})\b")


def validate_facts(o: dict) -> dict | None:
    if not isinstance(o, dict):
        return None
    sp = o.get("sampling") if isinstance(o.get("sampling"), dict) else {}
    sampling = {"collection_methods": sorted({_enum(m, COLLECTION, "other") for m in _list(sp.get("collection_methods"))}),
                "n_sites": _int(sp.get("n_sites")), "n_ticks_collected": _int(sp.get("n_ticks_collected")),
                "n_ticks_tested": _int(sp.get("n_ticks_tested")),
                "counts_as_written": [G.S(x).strip() for x in _list(sp.get("counts_as_written")) if G.S(x).strip()],
                "n_hosts_examined": _int(sp.get("n_hosts_examined")), "n_people": _int(sp.get("n_people")),
                "duration": G.S(sp.get("duration")).strip(),
                "identification": _enum(sp.get("identification"), IDENTIFICATION, "not_stated"),
                "identification_key": "" if re.fullmatch(r"[\[\(]?[\d\s,;\-–]+[\]\)]?", G.S(sp.get("identification_key")).strip())
                else G.S(sp.get("identification_key")).strip()}
    prev = []
    for p in _list(o.get("prevalence")):
        if not isinstance(p, dict) or not G.S(p.get("pathogen")).strip():
            continue
        r = {"pathogen": G.S(p.get("pathogen")).strip(), "tested_organism": G.S(p.get("tested_organism")).strip(),
             "source": G.S(p.get("source")).strip(),
             "sample_type": _enum(p.get("sample_type"), SAMPLE_TYPES, "other"),
             "life_stage": _enum(p.get("life_stage"), STAGES, "not_stated"), "place": G.S(p.get("place")).strip(),
             "country": _iso3(p.get("country")), "period": G.S(p.get("period")).strip(),
             "n_tested": _int(p.get("n_tested")), "n_positive": _int(p.get("n_positive")),
             "unit": "pools" if G.S(p.get("unit")).lower().startswith("pool") else "individuals",
             "pool_size": _int(p.get("pool_size")), "prevalence_pct": _float(p.get("prevalence_pct")),
             "test": _enum(p.get("test"), TESTS, "other"),
             "setting": _enum(p.get("setting"), SETTINGS, "field"), "of_positive": _int(p.get("of_positive")),
             "level": "total" if G.S(p.get("level")).lower() == "total" else "subgroup",
             "split_by": "" if G.S(p.get("level")).lower() == "total" else
             _enum(p.get("split_by"), ["life_stage", "sex", "place", "period", "host", "tick_species", "other"], "other"),
             **({"split_by": "sex"} if G.S(p.get("split_by")).lower() == "life_stage"
                and _enum(p.get("life_stage"), STAGES, "") in ("female", "male") else {}),
             "evidence": G.S(p.get("evidence")).strip()}
        prev.append(r)
    prev = _fix_of_positive(prev)
    lab = [{"step": _enum(x.get("step"), LAB_STEPS, "other"), "country": _iso3(x.get("country")),
            "institution": G.S(x.get("institution")).strip(),
            "provider": provider_type(x.get("institution"), x.get("provider")), "evidence": G.S(x.get("evidence")).strip()}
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
    inf = [{"host": G.S(x.get("host")).strip(), "tick": G.S(x.get("tick")).strip(), "place": G.S(x.get("place")).strip(),
            "country": _iso3(x.get("country")), "n_examined": _int(x.get("n_examined")),
            "n_infested": _int(x.get("n_infested")), "evidence": G.S(x.get("evidence")).strip()}
           for x in _list(o.get("infestation")) if isinstance(x, dict) and G.S(x.get("host")).strip()]
    rp = o.get("reporting") if isinstance(o.get("reporting"), dict) else {}

    def _tri(x):
        return None if x is None or G.S(x).strip().lower() in ("", "null", "none", "n/a") else \
            (x if isinstance(x, bool) else G.S(x).strip().lower() == "true")
    reporting = {"location_precision": _enum(rp.get("location_precision"), LOCATION_PRECISION, "not_stated"),
                 "date_precision": _enum(rp.get("date_precision"), DATE_PRECISION, "not_stated"),
                 "sample_size_rationale": bool(_tri(rp.get("sample_size_rationale"))),
                 "assay_controls": _tri(rp.get("assay_controls")),
                 "prevalence_uncertainty": _tri(rp.get("prevalence_uncertainty")),
                 "statistical_tests": bool(_tri(rp.get("statistical_tests"))),
                 "negative_results": bool(_tri(rp.get("negative_results"))),
                 "limitations_in_methods": bool(_tri(rp.get("limitations_in_methods")))} if rp else {}
    if reporting and not prev and reporting["prevalence_uncertainty"] is not None and not re.search(
            r"\d", json.dumps(o.get("infestation") or [])):
        reporting["prevalence_uncertainty"] = None                          # no rates reported: not applicable
    coinf = []
    for c in _list(o.get("coinfections")):
        if not isinstance(c, dict):
            continue
        raw = c.get("pathogens") or c.get("pathogen") or []
        if isinstance(raw, str):                               # "Borrelia burgdorferi + Anaplasma phagocytophilum"
            raw = re.split(r"\s*(?:\+|;|/|,|\band\b|&)\s*", raw)
        pats = [G.S(x).strip() for x in _list(raw) if G.S(x).strip()]
        if len(set(p.lower() for p in pats)) < 2:
            continue
        nt, nc = _int(c.get("n_tested")), _int(c.get("n_coinfected"))
        if nt is not None and nc is not None and nc > nt:
            nc = None                                                      # impossible: keep the rate in the evidence
        ev = G.S(c.get("evidence"))
        m = re.search(r"\b(\d+)\s*(?:of|/|out of)\s*(?:the\s*)?(\d+)\b", ev)
        of_pos = None                                # "3 of 34" B. afzelii-positive ticks, not of all ticks tested
        if m and nc is not None and int(m.group(1)) == nc and nt is not None and int(m.group(2)) != nt:
            of_pos = int(m.group(2))
        coinf.append({"pathogens": " + ".join(pats), "n_pathogens": len(pats), "of_positive": of_pos,
                      "organism": G.S(c.get("organism")).strip(),
                      "unit": "pools" if G.S(c.get("unit")).lower().startswith("pool") else "individuals",
                      "n_coinfected": nc, "n_tested": nt, "place": G.S(c.get("place")).strip(),
                      "country": _iso3(c.get("country")),
                      "evidence": G.S(c.get("evidence")).strip()})
    env = o.get("environment") if isinstance(o.get("environment"), dict) else {}
    environment = {"habitats": sorted({_enum(h, HABITATS, "other") for h in _list(env.get("habitats"))}),
                   **{k: G.S(env.get(k)).strip() for k in ("land_use", "altitude", "temperature", "humidity", "season")},
                   "climate_data_used": bool(env.get("climate_data_used")) if not isinstance(env.get("climate_data_used"), str)
                   else env.get("climate_data_used").strip().lower() == "true"} if env else {}
    risks = []
    for r in _list(o.get("risk_factors")):
        if not isinstance(r, dict) or not G.S(r.get("factor")).strip():
            continue
        def f(k):
            try:
                return float(re.sub(r"[<≤>≥=\s]", "", G.S(r.get(k))).replace(",", ".")) if r.get(k) not in (None, "") else None
            except ValueError:
                return None
        val, lo, hi, pv = f("value"), f("ci_low"), f("ci_high"), f("p_value")
        val, lo, hi, pv = [None if (x != x if isinstance(x, float) else False) else x for x in (val, lo, hi, pv)]
        if pv is not None and not 0 <= pv <= 1:
            pv = None
        if val is None and pv is None:
            continue                                            # no measure, no p-value: not a tested association
        if lo is not None and hi is not None and val is not None and not (lo <= val <= hi):
            lo = hi = None                                      # interval that does not hold the estimate
        risks.append({"outcome": G.S(r.get("outcome")).strip(), "population": G.S(r.get("population")).strip(),
                      "factor": G.S(r.get("factor")).strip(), "measure": _enum(r.get("measure"), RISK_MEASURES, "other"),
                      "value": val, "ci_low": lo, "ci_high": hi, "p_value": pv,
                      "adjusted": G.S(r.get("adjusted")).strip().lower() == "true" if isinstance(r.get("adjusted"), str)
                      else bool(r.get("adjusted")),
                      "significant": G.S(r.get("significant")).strip().lower() == "true" if isinstance(r.get("significant"), str)
                      else bool(r.get("significant")),
                      "evidence": G.S(r.get("evidence")).strip()})
    return {"sampling": sampling, "prevalence": prev, "infestation": inf, "lab_work": lab, "strains": strains, "control": control,
            "coinfections": coinf, "reporting": reporting, "environment": environment, "risk_factors": risks,
            "citizen_science": bool(o.get("citizen_science")) if not isinstance(o.get("citizen_science"), str)
            else o.get("citizen_science").strip().lower() == "true",
            "collections": [G.S(x).strip() for x in _list(o.get("collections")) if G.S(x).strip()]}


def tables(answers: dict, sample: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Flat tables from the validated answers: sampling (one row per paper), prevalence, lab_work, strains,
    control (one row per item). A 'parser' column is added from the sample when given."""
    par = sample.set_index("oa_id")["parser"].to_dict() if sample is not None and "parser" in sample else {}
    t = {"sampling": [], "prevalence": [], "infestation": [], "lab_work": [], "strains": [], "control": [], "coinfections": [],
         "risk_factors": []}
    for w, o in answers.items():
        sp = dict(o.get("sampling") or {})
        sp["collection_methods"] = "; ".join(sp.get("collection_methods") or [])
        sp["counts_as_written"] = " | ".join(sp.get("counts_as_written") or [])
        t["sampling"].append({"oa_id": w, "parser": par.get(w, ""), **sp,
                              **{f"rep_{k}": v for k, v in (o.get("reporting") or {}).items()},
                              **{f"env_{k}": ("; ".join(v) if isinstance(v, list) else v)
                                 for k, v in (o.get("environment") or {}).items()},
                              "citizen_science": o.get("citizen_science", False),
                              "collections": "; ".join(o.get("collections") or [])})
        for k in ("prevalence", "infestation", "lab_work", "strains", "control", "coinfections", "risk_factors"):
            for i, it in enumerate(o.get(k) or []):
                t[k].append({"oa_id": w, "parser": par.get(w, ""), "n": i + 1, **it})
    cols = {"sampling": ["oa_id", "parser"], "prevalence": ["oa_id", "parser", "n", "pathogen", "n_tested", "n_positive",
            "prevalence_pct", "unit", "country"], "lab_work": ["oa_id", "parser", "n", "step", "country", "institution"],
            "strains": ["oa_id", "parser", "n", "organism", "strain", "marker"],
            "control": ["oa_id", "parser", "n", "kind", "agent", "metric", "value"],
            "infestation": ["oa_id", "parser", "n", "host", "tick", "n_examined", "n_infested"],
            "risk_factors": ["oa_id", "parser", "n", "outcome", "population", "factor", "measure", "value", "ci_low", "ci_high",
                             "p_value", "adjusted", "significant", "evidence"],
            "coinfections": ["oa_id", "parser", "n", "pathogens", "n_pathogens", "of_positive", "organism", "unit", "n_coinfected",
                             "n_tested", "place", "country", "evidence"]}
    out = {k: pd.DataFrame(v) if v else pd.DataFrame(columns=cols[k]) for k, v in t.items()}
    rf = out.get("risk_factors")
    if rf is not None and len(rf):
        rf["measure_detail"] = [measure_detail(m, v, pv, e) for m, v, pv, e in
                                zip(rf.measure, rf.value, rf.get("p_value", pd.Series(None, index=rf.index)),
                                    rf.get("evidence", pd.Series("", index=rf.index)))]
    return post(out)


# what an "other" measure really is, read from the numbers and the evidence (no LLM): keeps `measure` as answered
_MEASURE_RX = [("odds_ratio", r"\b(a?OR|odds)\b"), ("risk_ratio", r"\b(RR|relative risk|risk ratio)\b"),
               ("prevalence_ratio", r"\b(a?PR|prevalence ratio)\b"), ("hazard_ratio", r"\b(HR|hazard)\b"),
               ("incidence_rate_ratio", r"\b(IRR|incidence rate ratio)\b"),
               ("chi_square", r"χ2|χ²|x2|chi[- ]?sq|chi2|pearson'?s chi"), ("fisher_exact", r"fisher"),
               ("regression_coefficient", r"\b(β|beta|coefficient|estimate|slope|glmm?|regression)\b"),
               ("correlation", r"\b(r ?=|rho|ρ|spearman|pearson|correlat)"),
               ("t_test_anova", r"\b(t-test|t test|anova|f ?=|kruskal|mann[- ]whitney|wilcoxon)\b"),
               ("percent_difference", r"%.{0,25}\b(vs\.?|versus|compared|higher|lower)\b")]


def measure_detail(measure, value, p_value, evidence) -> str:
    m = G.S(measure)
    if m and m != "other":
        return m
    ev = G.S(evidence)
    for k, rx in _MEASURE_RX:
        if re.search(rx, ev, re.I):
            return k
    has_v = value is not None and value == value
    has_p = p_value is not None and p_value == p_value
    if not has_v and has_p:
        return "test_p_value_only"           # a comparison reported only by its p-value (chi-square, Fisher...)
    return "other_estimate" if has_v else "other"


_SRC_RX = re.compile(r"\b(?:collected |removed |taken |feeding )?(?:from|on|off)\s+(?:the\s+)?([a-z][\w\s-]{2,40}?)\s*$", re.I)
_QUESTING = re.compile(r"\b(questing|host-seeking|vegetation|flagging|dragging|flagged|dragged|free-living|environment)\b", re.I)


QUESTING_METHODS = {"flagging", "dragging", "co2_trap", "walking_or_visual", "environment_other", "burrow_nest"}


def add_source(p: pd.DataFrame, sampling: pd.DataFrame | None = None) -> pd.DataFrame:
    """source / source_basis of prevalence records: "stated" by the model (v5), else "from_tested_organism"
    ("ticks from livestock") for tick and arthropod samples. Safe to call twice.
    sampling (facts sampling table): a "vegetation" source in a paper whose collection methods are known and
    include no questing method (only ticks from hosts) is a default, not a fact: it is cleared
    (source_basis "vegetation_unconfirmed"), so the same-paper rule of the network can still apply."""
    p = p.copy()
    if "source" not in p:                             # v4 answers: no source field
        p["source"] = ""
    p["source"] = p.source.fillna("")
    if "source_basis" not in p:
        p["source_basis"] = p.source.map(lambda x: "stated" if G.S(x) else "")
    if sampling is not None and len(sampling) and "collection_methods" in sampling:
        meth = {w: {x.strip() for x in G.S(m).split(";") if x.strip()} for w, m in
                zip(sampling.oa_id, sampling.collection_methods)}
        host_only = {w for w, m in meth.items() if m and not m <= {"not_stated", "other"} and not m & QUESTING_METHODS}
        bad = p.source.eq("vegetation") & p.oa_id.isin(host_only)
        p.loc[bad, "source"] = ""
        p.loc[bad, "source_basis"] = "vegetation_unconfirmed"
    der = p.source.eq("") & p.sample_type.isin(["tick", "other_arthropod"]) & p.source_basis.ne("vegetation_unconfirmed")
    got = p.loc[der, "tested_organism"].map(source_from_text)
    p.loc[der, "source"] = got
    p.loc[der & got.ne(""), "source_basis"] = "from_tested_organism"
    return p


def source_from_text(tested: str) -> str:
    """'ticks from livestock' -> 'livestock'; 'questing I. ricinus' / 'ticks from vegetation' -> 'vegetation'."""
    t = G.S(tested).strip()
    if _QUESTING.search(t):
        return "vegetation"
    m = _SRC_RX.search(t)
    return m.group(1).strip() if m else ""


_BROAD = re.compile(r"\b(?:spp?\.?|s\.\s?l\.?|sensu lato|complex|group|genospecies)\b|^[A-Z][a-z]+$", re.I)


def _genus(name: str) -> str:
    t = re.sub(r"^(?:Candidatus|Ca\.)\s+", "", G.S(name).strip())
    m = re.match(r"([A-Z][a-z]*)\.?", t)
    return m.group(1).lower() if m else ""


def _same_genus(a: str, b: str) -> bool:
    """'borrelia' ~ 'b' ~ 'bo' (abbreviations), 'rickettsia' !~ 'borrelia'."""
    a, b = _genus(a), _genus(b)
    if not a or not b:
        return False
    short, long_ = sorted((a, b), key=len)
    return long_.startswith(short)


def _fix_of_positive(prev: list[dict]) -> list[dict]:
    """Answer-level version of _repair_denominators (also runs in the regression): a species typed within a broader
    group must not keep the group's positives as its n_tested. If n_tested equals of_positive, or equals the
    n_positive of a broader record of the same genus and context, n_tested becomes that record's n_tested (or null
    when none is found) and the positives go to of_positive."""
    ctx = ("tested_organism", "setting", "life_stage", "place", "period")
    broad = [b for b in prev if _BROAD.search(b["pathogen"]) and b["n_tested"] is not None and b["n_positive"] is not None]
    for r in prev:
        r.setdefault("denominator_repaired", False)
        if r in broad or r["n_tested"] is None:
            continue
        cands = [b for b in broad if _same_genus(b["pathogen"], r["pathogen"]) and all(b[k] == r[k] for k in ctx)
                 and b["n_tested"] > r["n_tested"]]
        hit = next((b for b in cands if b["n_positive"] == (r["of_positive"] or r["n_tested"])), None)
        if r["of_positive"] is not None and r["n_tested"] == r["of_positive"]:
            r["n_tested"], r["denominator_repaired"] = (hit["n_tested"] if hit else None), True
        elif r["of_positive"] is None and hit and (r["n_positive"] or 0) <= r["n_tested"]:
            r["of_positive"], r["n_tested"], r["denominator_repaired"] = r["n_tested"], hit["n_tested"], True
    return prev


def _repair_denominators(p: pd.DataFrame) -> pd.DataFrame:
    """A species typed within a broader group often gets the group's POSITIVES as its n_tested ("B. afzelii 43 of
    76", 76 = Borrelia s.l. positives of 370 ticks). When n_tested equals the n_positive of a broader record of the
    same genus, paper, setting, stage, place, period and split, n_tested becomes that record's n_tested and the
    old value goes to of_positive. Repaired rows: denominator_repaired = True."""
    p = p.copy()
    p["denominator_repaired"] = p["denominator_repaired"].fillna(False).astype(bool) if "denominator_repaired" in p else False
    if "of_positive" not in p:
        p["of_positive"] = None
    keys = [c for c in ("oa_id", "setting", "life_stage", "place", "period", "split_by", "tested_organism") if c in p]
    for _, g in p.groupby(keys, dropna=False):
        if len(g) < 2:
            continue
        broad = g[g.pathogen.astype(str).str.contains(_BROAD) & g.n_tested.notna() & g.n_positive.notna()]
        for i, r in g.iterrows():
            if pd.isna(r.n_tested) or pd.isna(r.n_positive) or i in broad.index:
                continue
            for _, b in broad.iterrows():
                if (_same_genus(b.pathogen, r.pathogen) and b.n_positive == r.n_tested and b.n_tested > r.n_tested
                        and r.n_positive <= r.n_tested):
                    p.at[i, "of_positive"] = r.n_tested
                    p.at[i, "n_tested"] = b.n_tested
                    p.at[i, "denominator_repaired"] = True
                    break
    return p


def post(out: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Rule-based clean-up of the flat tables (also for tables saved by an earlier run): tick infestation moved out
    of prevalence, generic pathogens and denominator mismatches flagged, computed %, lab provider type."""
    out = {k: v.copy() for k, v in out.items()}
    out.setdefault("infestation", pd.DataFrame(columns=["oa_id", "parser", "n", "host", "tick", "n_examined", "n_infested"]))
    p = out["prevalence"]
    if len(p):
        for c, d in (("setting", "field"), ("of_positive", None)):
            if c not in p:
                p[c] = d
        # v1 answers: tick infestation was put among pathogens -> infestation table
        inf = p[p.pathogen.str.contains(_INFEST)]
        if len(inf):
            extra = pd.DataFrame({"oa_id": inf.oa_id, "parser": inf.parser, "n": inf.n, "host": inf.tested_organism,
                                  "tick": "ticks", "place": inf.place, "country": inf.country,
                                  "n_examined": inf.n_tested, "n_infested": inf.n_positive, "evidence": inf.evidence})
            out["infestation"] = pd.concat([out["infestation"], extra], ignore_index=True)
            p = p[~p.index.isin(inf.index)].copy()
        p = add_source(p, out.get("sampling"))
        if "split_by" in p and "life_stage" in p:      # "females / males" is a split by sex, whatever the model said
            p.loc[p.split_by.eq("life_stage") & p.life_stage.isin(["female", "male"]), "split_by"] = "sex"
        key = [c for c in ("oa_id", "setting", "pathogen", "tested_organism", "sample_type", "life_stage", "place", "period",
                           "n_tested", "n_positive", "unit", "level", "split_by") if c in p]
        p = p.drop_duplicates(key).copy()                  # the same record given twice (text + table)
        p = _repair_denominators(p)
        p["generic_pathogen"] = p.pathogen.str.strip().str.match(_GENERIC_PATHOGEN)
        ok = p["n_tested"].notna() & p["n_positive"].notna() & p["n_tested"].gt(0)
        p["prevalence_calc_pct"] = (100 * p["n_positive"] / p["n_tested"]).where(ok).round(2)

        def _denom_flag(r):                             # "11/67" in the evidence but n_tested is not 67
            m = _FRACTION.search(G.S(r.evidence))
            if not m or pd.isna(r.n_tested) or pd.isna(r.n_positive):
                return False
            a, b = (int(x.replace(",", "")) for x in m.groups())
            ofp = getattr(r, "of_positive", None)
            return a == r.n_positive and b != int(r.n_tested) and not (pd.notna(ofp) and b == int(ofp))
        p["denominator_differs"] = [_denom_flag(r) for r in p.itertuples()]
        out["prevalence"] = p
    lw = out["lab_work"]
    if len(lw):
        lw["provider"] = [provider_type(i, g) for i, g in zip(lw.institution, lw.get("provider", [None] * len(lw)))]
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
            ("country missing", int(p.country.eq("").sum())), ("pools", int(p.unit.eq("pools").sum())),
            ("evidence fraction 'a/b' with b != n_tested", int(p.get("denominator_differs", pd.Series(dtype=bool)).sum())),
            ("generic pathogen ('TBPs', 'pathogens')", int(p.get("generic_pathogen", pd.Series(dtype=bool)).sum())),
            ("not field (experimental / clinical / compilation)", int(p.get("setting", pd.Series(dtype=str)).ne("field").sum())),
            ("denominator repaired (species within a group: group positives -> of_positive)",
             int(p.get("denominator_repaired", pd.Series(dtype=bool)).sum()))]
    return pd.DataFrame([{"check": c, "records": k, "share": round(k / n, 3)} for c, k in rows])


def lab_vs_field(t: dict[str, pd.DataFrame], entity_answers: dict | None = None,
                 exclude: set | None = None) -> pd.DataFrame:
    """Per paper: field countries (entity study_countries + field prevalence countries) vs countries of lab steps.
    research_abroad = a lab step done by a research institution or public agency in a country where no sampling
    took place (research dependency). outsourced_abroad = only a commercial service abroad (e.g. Sanger sequencing
    by Macrogen): reported separately, not dependency. Software companies are not lab steps. exclude: oa_ids (e.g.
    reviews) left out."""
    exclude = exclude or set()
    field = {}
    for w, o in (entity_answers or {}).items():
        field.setdefault(w, set()).update(G.S(c).upper() for c in (o or {}).get("study_countries") or [] if G.S(c))
    p = t["prevalence"]
    for r in p.itertuples() if len(p) else []:
        if r.country and getattr(r, "setting", "field") == "field":
            field.setdefault(r.oa_id, set()).add(r.country)
    lab = t["lab_work"]
    if len(lab) and "provider" not in lab:
        lab = lab.assign(provider=[provider_type(i) for i in lab.institution])
    rows = []
    for w in sorted(set(lab["oa_id"]) - exclude if len(lab) else set()):
        L = lab[(lab.oa_id == w) & lab.provider.ne("software")]
        fc = sorted(field.get(w, set()))
        res = L[L.provider.isin(["research_institution", "public_health_agency", "other"])]
        com = L[L.provider.eq("commercial_service")]
        ra = sorted(set(res.country) - set(fc) - {""}) if fc else []
        ca = sorted(set(com.country) - set(fc) - {""}) if fc else []
        rows.append({"oa_id": w, "field_countries": "; ".join(fc), "lab_countries": "; ".join(sorted(set(L.country) - {""})),
                     "research_abroad": bool(ra), "research_abroad_countries": "; ".join(ra),
                     "research_abroad_steps": "; ".join(sorted(set(res[res.country.isin(ra)].step))),
                     "outsourced_abroad": bool(ca), "outsourced_countries": "; ".join(ca),
                     "outsourced_steps": "; ".join(sorted(set(com[com.country.isin(ca)].step)))})
    return pd.DataFrame(rows, columns=["oa_id", "field_countries", "lab_countries", "research_abroad",
                                       "research_abroad_countries", "research_abroad_steps", "outsourced_abroad",
                                       "outsourced_countries", "outsourced_steps"])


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
              "infestation": t["infestation"][t["infestation"].oa_id.isin(papers)].copy(),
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


_NUM_RX = re.compile(r"(?<![\d.])\d{1,3}(?:[, \u2009\u202f]\d{3})+(?![\d.])|(?<![\d.])\d+(?![\d.])")
_WORDNUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                       "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}


def _numbers(text: str) -> set[int]:
    out = {int(re.sub(r"[, \u2009\u202f]", "", x)) for x in _NUM_RX.findall(G.S(text))}
    out |= {v for w, v in _WORDNUM.items() if re.search(rf"\b{w}\b", G.S(text), re.I)}
    return out


def grounding(prev: pd.DataFrame, texts: dict[str, str]) -> pd.DataFrame:
    """Per prevalence record: are n_tested and n_positive written in the text the model read (title, abstract,
    Methods + Results + tables)? 0 positives always counts as found ("none", "no positive"). Records whose
    numbers are not in the text were computed or invented; check them first."""
    cache = {w: _numbers(t) for w, t in texts.items()}
    p = prev.copy()
    p["tested_in_text"] = [pd.notna(n) and int(n) in cache.get(w, set()) for w, n in zip(p.oa_id, p.n_tested)]
    p["positive_in_text"] = [pd.notna(n) and (int(n) == 0 or int(n) in cache.get(w, set()))
                             for w, n in zip(p.oa_id, p.n_positive)]
    p["grounded"] = p.tested_in_text & p.positive_in_text
    return p


_VIRUS_ACRONYMS = {"tbev": "tick-borne encephalitis virus", "cchfv": "crimean-congo hemorrhagic fever virus",
                   "cchf": "crimean-congo hemorrhagic fever virus", "sftsv": "severe fever with thrombocytopenia syndrome virus",
                   "powv": "powassan virus", "dtv": "deer tick virus", "kfdv": "kyasanur forest disease virus",
                   "ohfv": "omsk hemorrhagic fever virus", "liv": "louping ill virus", "hrtv": "heartland virus",
                   "bhav": "bhanja virus", "ctfv": "colorado tick fever virus", "sfgr": "spotted fever rickettsia",
                   "llov": "lloviu virus", "yezv": "yezo virus", "aspv": "african swine fever virus", "asfv": "african swine fever virus"}


def cross_check(t: dict[str, pd.DataFrame], entity_answers: dict) -> pd.DataFrame:
    """Pathogens with field prevalence records that the entity answer of the same paper does not list. Names are
    compared on their epithet (abbreviations match), group words are ignored ("spp.", "s.l.", "antibodies"), a genus
    or group matches any listed member of that genus, and common virus acronyms match their full names (TBEV, CCHFV,
    SFTSV, POWV...). Use: add them to the paper's pathogens (union) in the final tables; endosymbionts appear here
    when the entity answer put them under other_organisms."""
    import unicodedata
    def nz(x):
        x = unicodedata.normalize("NFKD", G.S(x)).encode("ascii", "ignore").decode().lower()
        x = re.sub(r"\([^)]*\)", " ", x)
        x = re.sub(r"\b(s\.?\s?l\.?|s\.?\s?s\.?|sensu lato|sensu stricto|spp?|species|group|complex|antibod\w*|dna|rna|"
                   r"genospecies|like|types?|strains?|isolates?|infections?)\b\.?", " ", x)
        return re.sub(r"[^a-z0-9]+", " ", x).strip()
    acr = {w: nz(v) for w, v in _VIRUS_ACRONYMS.items()}
    def expand(x):
        n = nz(x)
        return {n} | {v for k, v in acr.items() if k == n or v == n} | {k for k, v in acr.items() if v == n}
    p = t["prevalence"]
    p = p[p.get("setting", "field").eq("field")] if len(p) else p
    rows = []
    for w, g in p.groupby("oa_id") if len(p) else []:
        o = entity_answers.get(w) or {}
        have = set()
        for f in ("pathogens", "other_organisms"):
            for x in o.get(f) or []:
                have |= expand(x)
        words = {t_ for h in have for t_ in h.split()}
        genera = {h.split()[0] for h in have if h} | {h.split()[0][0] for h in have if h}
        for pg in sorted(set(g.pathogen)):
            names = expand(pg)
            ok = False
            for k in (n.split() for n in names):
                if not k:
                    continue
                if (len(k) >= 2 and k[-1] in words) or (len(k) == 1 and (k[0] in words or k[0] in genera)) \
                        or " ".join(k) in have:
                    ok = True
            if not ok and any(n for n in names):
                rows.append({"oa_id": w, "pathogen_in_prevalence": pg, "records": int((g.pathogen == pg).sum())})
    return pd.DataFrame(rows, columns=["oa_id", "pathogen_in_prevalence", "records"])


def public_tables(t: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Facts tables for the public release: free-text quotes from the papers removed ('evidence'); a bare table
    reference ('Table 2') is kept."""
    out = {}
    for k, d in t.items():
        d = d.copy()
        if "evidence" in d:
            d["evidence"] = d["evidence"].where(d["evidence"].fillna("").str.fullmatch(r"(?i)\s*(table|tab\.|fig\.?|figure)\s*\S{1,6}\s*"), "")
        out[k] = d
    return out


# ---------------------------------------------------------------- reporting-quality checklist (facts v6)
CHECKLIST = ["location", "dates", "sample_size", "sample_size_rationale", "identification_method", "identification_key",
             "assay_controls", "prevalence_uncertainty", "statistics", "sequences_shared", "ethics_statement",
             "specimens_deposited"]


def checklist(sampling: pd.DataFrame, coords: set | None = None, sequenced: set | None = None,
              shared: set | None = None, ethics: set | None = None) -> pd.DataFrame:
    """One row per paper with a facts answer: each item True / False / None (not applicable), and score = share of
    applicable items met. sampling: facts_sampling table (v6, with rep_* columns); coords: papers with coordinates
    found by the rules (scan_store); sequenced: papers that sequenced (lab step or accessions); shared: papers with
    own sequences deposited (notebook 18); ethics: papers with an ethics approval statement (notebook 17).
    An item that needs hosts or people (ethics) or a lab step (controls) is None when they are absent."""
    coords, sequenced, shared, ethics = (set(x or ()) for x in (coords, sequenced, shared, ethics))
    rows = []
    for r in sampling.to_dict("records"):
        w = r["oa_id"]
        if not any(k.startswith("rep_") for k in r) or pd.isna(r.get("rep_location_precision")):
            continue                                       # a v5 answer: no checklist
        meth = G.S(r.get("collection_methods"))
        n = lambda k: r.get(k) if not (isinstance(r.get(k), float) and pd.isna(r.get(k))) else None
        animals = bool(n("n_hosts_examined")) or bool(n("n_people")) or bool(re.search(r"from_hosts|from_humans", meth))
        # field study: ticks, hosts or people sampled outside a lab (location, dates, specimens apply only then)
        field = bool(re.search(r"from_hosts|from_humans|flagging|dragging|co2|trap|vegetation|burrow|nest|hand|"
                               r"walking|questing|environment", meth)) or bool(n("n_hosts_examined")) or bool(n("n_people")) \
            or (bool(n("n_ticks_collected")) and "lab_colony" not in meth)
        morph = G.S(r.get("identification")) in ("morphology", "morphology_and_molecular")
        it = {"location": (r.get("rep_location_precision") in ("coordinates", "locality") or w in coords) if field else None,
              "dates": r.get("rep_date_precision") in ("exact_dates", "month_year") if field else None,
              "sample_size": any(n(k) for k in ("n_ticks_collected", "n_ticks_tested", "n_hosts_examined", "n_people"))
              or bool(G.S(r.get("counts_as_written"))),
              "sample_size_rationale": bool(r.get("rep_sample_size_rationale")),
              "identification_method": G.S(r.get("identification")) not in ("", "not_stated") if field else None,
              "identification_key": bool(G.S(r.get("identification_key"))) if morph else None,
              "assay_controls": n("rep_assay_controls"),
              "prevalence_uncertainty": n("rep_prevalence_uncertainty"),
              "statistics": bool(r.get("rep_statistical_tests")),
              "sequences_shared": (w in shared) if w in sequenced else None,
              "ethics_statement": (w in ethics) if animals else None,
              "specimens_deposited": bool(G.S(r.get("collections"))) if field else None}
        app = [v for v in it.values() if v is not None]
        rows.append({"oa_id": w, "field_study": field, **it, "n_items": len(app), "score": round(sum(bool(v) for v in app) / len(app), 3)
                     if app else None, "negative_results": bool(r.get("rep_negative_results")),
                     "limitations_in_methods": bool(r.get("rep_limitations_in_methods"))})
    return pd.DataFrame(rows, columns=["oa_id", "field_study", *CHECKLIST, "n_items", "score", "negative_results",
                                       "limitations_in_methods"])
