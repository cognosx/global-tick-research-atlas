"""
Sequence accessions in tick papers (GenBank / ENA / DDBJ, BioProject, SRA), checked against NCBI. No LLM.

    find(text, section)                  accessions in one text block: accession, kind, own / cited / unclear, cue
    find_in_table(caption, tsv)          accessions in a table; a row that says "this study" is own, a row with a
                                         reference ("Smith et al. 2015", "[12]") is cited
    from_store(sections, objects)        rows (oa_id, accession, kind, role, section, cue) for many papers
    Ncbi(cache_path, fetch)              NCBI nuccore summaries (organism, taxid, country, host, collection date,
                                         create date) and taxonomy lineages, cached in one JSON file
    annotate(rows, ncbi)                 + organism, group (tick / bacteria / virus / protozoa / host / other),
                                         GenBank country, host, collection year, create year
    per_paper(rows, papers)              one row per paper: own / cited accessions, groups, countries,
                                         country check against the study countries, years from collection to
                                         deposit to publication

Own vs cited matters: phylogenies cite many sequences of other studies. "Own" needs a deposit cue in the same
sentence ("deposited in GenBank under", "submitted", "obtained in this study", a data availability section) or a
table row marked "this study"; "cited" needs a reference cue ("retrieved from GenBank", "reference sequences",
"previously reported", "identical to", "et al."). Everything else is "unclear", and the NCBI create date can
settle it later (a record created long before the paper is not its own).
Funding sections are never read (grant numbers look like accessions: "MH121148").
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from . import screen_llm as G

# INSDC nucleotide accessions: 1 letter + 5 digits, 2 letters + 6 or 8 digits, WGS 4-6 letters + 8-10 digits
_ACC = r"(?:[A-NR-Z]\d{5}|[A-Z]{2}\d{6}|[A-Z]{2}\d{8}|[A-Z]{4}\d{8,10}|[A-Z]{6}\d{9,10})"
ACC_RX = re.compile(r"(?<![A-Za-z0-9/_-])(" + _ACC + r")(?:\.\d{1,2})?(?![A-Za-z0-9])")
RANGE_RX = re.compile(r"(?<![A-Za-z0-9/_-])(" + _ACC + r")(?:\.\d)?\s*(?:[-–—‒]|to|through|until)\s*(" + _ACC +
                      r"|\d{2,10})(?:\.\d)?(?![A-Za-z0-9])")
OTHER_RX = re.compile(r"(?<![A-Za-z0-9])(PRJ(?:NA|EB|DB)\d{3,8}|[SED]RR\d{5,10}|[SED]RP\d{5,9}|SAM[NED][A-Z]?\d{5,10})"
                      r"(?![A-Za-z0-9])")
CUE = re.compile(r"(?i)\b(?:gen ?bank|accession|ena\b|ebi\b|ddbj|embl|ncbi|nucleotide|deposited|submitted|"
                 r"sequences?|bioproject|sra\b|blast)")
OWN = re.compile(r"(?i)(?:\b(?:were|was|have been|has been|are|is|been) (?:deposited|submitted|registered|uploaded|"
                 r"assigned|made available)|\bdeposited (?:in|at|into|to|under|with)|\bsubmitted to\b|"
                 r"\bavailable (?:in|at|from|under) (?:the )?(?:gen ?bank|ncbi|ena|ddbj|embl)\b.{0,40}\bunder\b|"
                 r"\b(?:this|the present|the current|our) (?:study|work|paper)\b|\bobtained here\b|\bnewly\b|"
                 r"\bgenerated (?:in|during|for) this\b|\bour (?:sequences?|isolates?|samples?|strains?|specimens?)\b|"
                 r"\bnew (?:sequences|mitogenomes?|genomes?|isolates?)\b|"
                 r"\bsequences? (?:obtained|generated|reported) (?:in|here)\b|\baccession numbers? (?:of|for) the "
                 r"(?:sequences|isolates|samples) (?:obtained|generated|reported))")
CITED = re.compile(r"(?i)\b(?:retrieved|downloaded|obtained) from (?:the )?(?:gen ?bank|ncbi|ena|ddbj|database)|"
                   r"\bdeposited (?:\w+ ){0,5}by [A-Z]|\b(?:had |have |has )?previously (?:been )?(?:deposited|published|"
                   r"reported|described)\b|\b\d+(?:\.\d+)?\s?% (?:nucleotide |sequence )?(?:identity|similarity)\b|"
                   r"\breference (?:sequences?|strains?)\b|\bpreviously (?:published|reported|described|deposited|"
                   r"sequenced)|\b(?:identical|similar|homologous|closest|related) (?:to|with)\b|\bidentity (?:to|with)\b|"
                   r"\bet al\b|\bas outgroups?\b|\boutgroup\b|\bincluded in the (?:phylogenetic )?analys|"
                   r"\bfrom (?:other|previous) (?:studies|reports)\b|\bavailable in gen ?bank\b(?!.{0,40}\bunder\b)|"
                   r"\b(?:searched|performed|blast\w*|aligned|mapped) against\b|\bavailable (?:at|in|from) the ncbi\b|"
                   r"\b(?:reference )?genome (?:assembly )?\(?PRJ")
SKIP_SECTIONS = {"funding", "acknowledgements", "conflicts", "author_contrib", "references"}
_BLAST_TABLE = re.compile(r"(?i)\b(?:blast\w*|% ?identity|identity \(%\)|similarity|closest|best (?:blast )?hit|"
                          r"query cover|reference (?:sequences?|strains?)|homolog\w*|comparison)\b")
_REF_ROW = re.compile(r"(?i)\bet al\b|\(\s*(?:19|20)\d\d\s*\)|\[\s*\d+(?:[,–-]\s*\d+)*\s*\]|\b(?:19|20)\d\d[a-z]?\b\s*$")
_OWN_ROW = re.compile(r"(?i)\b(?:this|present|current) (?:study|work)\b|\bnewly\b|\bthis paper\b")
_NOT_ACC = re.compile(r"^(?:CC999999|[A-Z]{2}0{6}|ISO\d+|PMC\d+|COI\d+|ITS\d+|SAM[NED]\w*|BDBM\d+|GI\d+|PRJ\w+)$")
# RefSeq: curated reference records ("NC_002971", often printed without the underscore): never a paper's own
# deposit. Nucleotide ones are looked up in NCBI; protein ones (NP_, XP_, WP_, YP_) are only counted.
REFSEQ_NUC, REFSEQ_PROT = {"NC", "NG", "NM", "NR", "NT", "NW", "NZ", "XM", "XR"}, {"NP", "XP", "WP", "YP"}
REFSEQ_RX = re.compile(r"(?<![A-Za-z0-9])((?:N[CGMRTWZP]|X[MRP]|WP|YP)_\d{6,9})(?:\.\d{1,2})?(?![A-Za-z0-9])")


def _refseq(a: str) -> str | None:
    """'NC002971' / 'NC_002971' -> 'NC_002971'; None when not a RefSeq accession."""
    m = re.fullmatch(r"([A-Z]{2})_?(\d{6,9})", a)
    return f"{m.group(1)}_{m.group(2)}" if m and m.group(1) in REFSEQ_NUC | REFSEQ_PROT else None
MAX_RANGE = 2000


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;!?])\s+(?=[A-Z(\[])", G.S(text)) if s.strip()]


def _expand(a: str, b: str) -> list[str]:
    """MN123456-MN123470 or MN123456-70 -> every accession of the range (same prefix and length), else [a, b]."""
    m = re.fullmatch(r"([A-Z]+)(\d+)", a)
    if not m:
        return [a]
    p, n = m.group(1), m.group(2)
    if b.isdigit():
        b = p + n[: len(n) - len(b)] + b if len(b) < len(n) else p + b
    mb = re.fullmatch(r"([A-Z]+)(\d+)", b)
    if not mb or mb.group(1) != p or len(mb.group(2)) != len(n):
        return [a, b] if mb else [a]
    lo, hi = int(n), int(mb.group(2))
    if hi < lo or hi - lo > MAX_RANGE:
        return [a, b]
    return [f"{p}{i:0{len(n)}d}" for i in range(lo, hi + 1)]


def _role(sent: str, context: str, section: str) -> tuple[str, str]:
    own, cited = OWN.search(sent), CITED.search(sent)
    if section == "data_availability" and re.search(r"(?i)publicly available datasets? (?:were|was) analy[sz]ed", sent) \
            and not own:
        return "cited", "publicly available datasets were analysed"
    if section == "data_availability" and not own and cited and not re.search(r"(?i)retrieved|downloaded|et al|previous", sent):
        cited = None
    if own and not cited:
        return "own", own.group(0)
    if cited and not own:
        return "cited", cited.group(0)
    if own and cited:                    # "our sequences were identical to MN..." -> the cited one is the other
        return "unclear", own.group(0) + " / " + cited.group(0)
    if section == "data_availability" and not (cited and re.search(r"(?i)retrieved|downloaded|et al|previous", sent)):
        return "own", "data availability"
    c = OWN.search(context)
    if c and not CITED.search(context):
        return "own", c.group(0) + " (sentence before)"
    return "unclear", ""


def find(text: str, section: str = "") -> list[dict]:
    """Accessions in a text block. A sentence must carry a cue (GenBank, accession, deposited, sequence...) itself
    or in the sentence before; a data availability section needs none."""
    if section in SKIP_SECTIONS:
        return []
    out, ss = [], sentences(text)
    for i, z in enumerate(ss):
        if not (ACC_RX.search(z) or OTHER_RX.search(z)):
            continue
        prev = ss[i - 1] if i else ""
        if not (CUE.search(z) or CUE.search(prev) or section == "data_availability"):
            continue
        role, cue = _role(z, prev, section)
        seen, spans = set(), []
        for m in RANGE_RX.finditer(z):
            spans.append(m.span())
            if _NOT_ACC.match(m.group(1)) or _refseq(m.group(1)):
                continue
            for a in _expand(m.group(1), m.group(2)):
                seen.add(a)
                out.append({"accession": a, "kind": "nucleotide", "role": role, "section": section, "cue": cue,
                            "range": f"{m.group(1)}-{m.group(2)}"})
        for m in REFSEQ_RX.finditer(z):
            a = m.group(1)
            if a not in seen:
                seen.add(a)
                out.append({"accession": a, "kind": "refseq" if a[:2] in REFSEQ_NUC else "refseq_protein",
                            "role": "cited", "section": section, "cue": "RefSeq", "range": ""})
        for m in ACC_RX.finditer(z):
            a = m.group(1)
            if a in seen or _NOT_ACC.match(a) or any(s <= m.start() < e for s, e in spans):
                continue
            r = _refseq(a)
            if r:
                if r not in seen:
                    seen.add(r)
                    out.append({"accession": r, "kind": "refseq" if r[:2] in REFSEQ_NUC else "refseq_protein",
                                "role": "cited", "section": section, "cue": "RefSeq", "range": ""})
                continue
            seen.add(a)
            out.append({"accession": a, "kind": "nucleotide", "role": role, "section": section, "cue": cue, "range": ""})
        for m in OTHER_RX.finditer(z):
            k = "bioproject" if m.group(1).startswith("PRJ") else "biosample" if m.group(1).startswith("SAM") else "sra"
            out.append({"accession": m.group(1), "kind": k, "role": role,
                        "section": section, "cue": cue, "range": ""})
    return out


def find_in_table(caption: str, tsv: str) -> list[dict]:
    """Accessions in a table: rows marked 'this study' are own, rows with a reference are cited, else the caption
    decides ('sequences obtained in this study' -> own; 'reference sequences used' -> cited), else unclear.
    A table without an accession cue in its caption or header is not read."""
    caption, tsv = G.S(caption), G.S(tsv)
    head = tsv.split("\n", 1)[0]
    if not (CUE.search(caption) or CUE.search(head)) and len(set(ACC_RX.findall(tsv))) < 3:
        return []                     # no cue: read only a table that lists several accessions
    cap_role = "own" if OWN.search(caption) and not CITED.search(caption) else \
        "cited" if CITED.search(caption) and not OWN.search(caption) else "unclear"
    if cap_role == "unclear" and _BLAST_TABLE.search(caption + " " + head):
        cap_role = "cited"                      # BLAST / identity tables list the closest database sequences
    out = []
    for row in tsv.split("\n"):
        accs = []
        for m in RANGE_RX.finditer(row):
            accs += _expand(m.group(1), m.group(2))
        accs = [a for a in accs if not _NOT_ACC.match(a) and not _refseq(a)]
        accs += [m.group(1) for m in ACC_RX.finditer(row) if not _NOT_ACC.match(m.group(1)) and not _refseq(m.group(1))]
        ref = [_refseq(m.group(1)) for m in ACC_RX.finditer(row) if _refseq(m.group(1))] + \
              [m.group(1) for m in REFSEQ_RX.finditer(row)]
        for a in dict.fromkeys(ref):
            out.append({"accession": a, "kind": "refseq" if a[:2] in REFSEQ_NUC else "refseq_protein", "role": "cited",
                        "section": "table", "cue": "RefSeq", "range": ""})
        if not accs:
            continue
        role = "own" if _OWN_ROW.search(row) else "cited" if _REF_ROW.search(row) else cap_role
        for a in dict.fromkeys(accs):
            out.append({"accession": a, "kind": "nucleotide", "role": role, "section": "table",
                        "cue": "row: this study" if _OWN_ROW.search(row) else "row: reference" if _REF_ROW.search(row)
                        else "caption", "range": ""})
    return out


def from_store(sections: pd.DataFrame, objects: pd.DataFrame | None = None) -> pd.DataFrame:
    """sections: work_id, order, canonical, text; objects: work_id, kind, caption, text. One row per paper x
    accession (the strongest role wins: own > cited > unclear)."""
    rows = []
    for w, c, t in sections[["work_id", "canonical", "text"]].itertuples(index=False):
        rows += [{"oa_id": w, **r} for r in find(t, G.S(c))]
    if objects is not None and len(objects):
        o = objects[objects.kind.eq("table")]
        for w, cap, t in o[["work_id", "caption", "text"]].itertuples(index=False):
            rows += [{"oa_id": w, **r} for r in find_in_table(cap, t)]
        f = objects[objects.kind.ne("table")]
        for w, cap in f[["work_id", "caption"]].itertuples(index=False):
            rows += [{"oa_id": w, **r} for r in find(cap, "caption")]
    cols = ["oa_id", "accession", "kind", "role", "section", "cue", "range"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)[cols]
    df["_r"] = df.role.map({"own": 0, "cited": 1, "unclear": 2})
    df = df.sort_values(["oa_id", "accession", "_r"]).drop_duplicates(["oa_id", "accession"]).drop(columns="_r")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- NCBI
GROUPS = ["tick", "mite_other_arthropod", "bacteria", "virus", "protozoa", "fungi", "nematode_helminth", "mammal",
          "bird", "reptile_amphibian", "plant", "other", "unknown"]


def group_of(lineage: str) -> str:
    """Lineage (names joined by '; ') -> group."""
    L = f"; {lineage}; "
    for g, rx in (("tick", "; Ixodida; "), ("virus", "; Viruses; "), ("bacteria", "; Bacteria; "),
                  ("protozoa", r"; (?:Apicomplexa|Kinetoplastea|Euglenozoa|Amoebozoa|Parabasalia|Fornicata|Ciliophora); "),
                  ("fungi", "; Fungi; "), ("nematode_helminth", r"; (?:Nematoda|Platyhelminthes|Acanthocephala); "),
                  ("mite_other_arthropod", "; Arthropoda; "), ("mammal", "; Mammalia; "), ("bird", "; Aves; "),
                  ("reptile_amphibian", r"; (?:Lepidosauria|Testudines|Crocodylia|Archelosauria|Amphibia); "),
                  ("plant", "; Viridiplantae; ")):
        if re.search(rx, L):
            return g
    return "other" if lineage else "unknown"


def _year(s: str) -> int | None:
    m = re.search(r"(?:19|20)\d\d", G.S(s))
    return int(m.group(0)) if m else None


class Ncbi:
    """NCBI E-utilities with a JSON cache. fetch(url, params) -> dict (JSON) or str (XML); requests in Colab, a fake
    in the tests. Cache: {"nuc": {accession: summary or {}}, "tax": {taxid: {"name", "lineage", "rank"}}}."""
    EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

    def __init__(self, cache_path, fetch=None, api_key: str = "", email: str = "cognosxx@gmail.com"):
        self.path = Path(cache_path)
        self.fetch, self.key, self.email = fetch, api_key, email
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"nuc": {}, "tax": {}}
        self.failed = 0

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data))
        tmp.replace(self.path)

    def _p(self, **kw):
        p = {"tool": "gtra", "email": self.email, **kw}
        if self.key:
            p["api_key"] = self.key
        return p

    def nucleotides(self, accs, batch: int = 200, save_every: int = 20) -> int:
        """Summaries for accessions not yet cached. Accessions NCBI does not know are cached as {} (a GenBank
        number is permanent: absent means not a nucleotide record). Failed calls are not cached."""
        todo = [a for a in dict.fromkeys(accs) if a not in self.data["nuc"]]
        for i in range(0, len(todo), batch):
            part = todo[i:i + batch]
            try:
                r = self.fetch(self.EUTILS + "esummary.fcgi", self._p(db="nuccore", id=",".join(part), retmode="json"))
                res = (r or {}).get("result", {})
            except Exception:
                self.failed += 1
                continue
            got = {}
            for uid in res.get("uids", []):
                v = res.get(uid, {})
                acc = G.S(v.get("caption"))
                sub = dict(zip(G.S(v.get("subtype")).split("|"), G.S(v.get("subname")).split("|")))
                got[acc] = {"organism": G.S(v.get("organism")), "taxid": str(v.get("taxid") or ""),
                            "title": G.S(v.get("title"))[:300], "create": G.S(v.get("createdate")),
                            "country": sub.get("country", "") or sub.get("geo_loc_name", ""),
                            "host": sub.get("host", ""), "collection_date": sub.get("collection_date", ""),
                            "isolation_source": sub.get("isolation_source", ""), "length": v.get("slen")}
            for a in part:
                self.data["nuc"][a] = got.get(a, {})
            if (i // batch) % save_every == save_every - 1:
                self.save()
        self.save()
        return len(todo)

    def taxa(self, taxids, batch: int = 200) -> int:
        """Lineages for taxids not yet cached (efetch taxonomy XML)."""
        todo = [t for t in dict.fromkeys(taxids) if t and t not in self.data["tax"]]
        for i in range(0, len(todo), batch):
            part = todo[i:i + batch]
            try:
                xml = self.fetch(self.EUTILS + "efetch.fcgi", self._p(db="taxonomy", id=",".join(part), retmode="xml"))
            except Exception:
                self.failed += 1
                continue
            import xml.etree.ElementTree as ET
            try:
                root = ET.fromstring(re.sub(r"<!DOCTYPE[^>]*>", "", G.S(xml)))
            except ET.ParseError:
                self.failed += 1
                continue
            for tx in root.findall("Taxon"):                      # top level only; LineageEx has nested Taxon
                tid = tx.findtext("TaxId", "")
                self.data["tax"][tid] = {"name": tx.findtext("ScientificName", ""),
                                         "lineage": tx.findtext("Lineage", ""), "rank": tx.findtext("Rank", "")}
                for old in tx.findall("AkaTaxIds/TaxId"):           # merged taxids answer under the new id
                    self.data["tax"][old.text] = self.data["tax"][tid]
        self.save()
        return len(todo)


# INSDC country names that the country table does not know (oceans and seas stay empty)
_GB_PLACES = {"kosovo": "XKX", "west bank": "PSE", "gaza strip": "PSE", "cape verde": "CPV", "reunion": "REU",
              "swaziland": "SWZ", "europa island": "ATF", "czech republic": "CZE", "turkey": "TUR",
              "democratic republic of the congo": "COD", "republic of the congo": "COG", "cote d'ivoire": "CIV",
              "micronesia, federated states of": "FSM", "viet nam": "VNM", "usa": "USA", "macedonia": "MKD"}


def annotate(rows: pd.DataFrame, ncbi: Ncbi) -> pd.DataFrame:
    """+ in_ncbi, organism, group, genbank_country (ISO3 when it can be read), host, collection_year, create_year."""
    from . import equity as Q
    t = rows.copy()
    nuc = [ncbi.data["nuc"].get(a) if k in ("nucleotide", "refseq") else None for a, k in zip(t.accession, t.kind)]
    t["in_ncbi"] = [bool(v) if v is not None else None for v in nuc]
    t["organism"] = [G.S((v or {}).get("organism")) for v in nuc]
    t["taxid"] = [G.S((v or {}).get("taxid")) for v in nuc]
    t["group"] = [group_of(ncbi.data["tax"].get(x, {}).get("lineage", "")) if x else ("unknown" if v else "")
                  for x, v in zip(t.taxid, nuc)]
    gc = [G.S((v or {}).get("country")) for v in nuc]
    t["genbank_country_text"] = gc
    t["genbank_country"] = [(_GB_PLACES.get(c.split(":")[0].strip().lower()) or Q._names().get(c.split(":")[0].strip().lower())
                             or Q.to_iso3(c.split(":")[0].strip()) or "") if c else "" for c in gc]
    t["host"] = [G.S((v or {}).get("host")) for v in nuc]
    t["collection_year"] = [_year((v or {}).get("collection_date")) for v in nuc]
    t["create_year"] = [_year((v or {}).get("create")) for v in nuc]
    t["title"] = [G.S((v or {}).get("title")) for v in nuc]
    return t


def _num(a: str):
    m = re.fullmatch(r"([A-Z]+)(\d+)", G.S(a))
    return (m.group(1), int(m.group(2))) if m else (None, None)


def settle_roles(rows: pd.DataFrame, pub_year: dict, study_countries: dict | None = None, before: int = 3,
                 block: int = 200, late: int = 8) -> pd.DataFrame:
    """Final role, using the NCBI create date:
      unclear, created > `before` years before the paper                      -> cited
      unclear, created 2 years before to 1 year after the paper, and either in the same block as an explicit own
        accession (same prefix, within `block` numbers) or, in a paper without explicit own accessions, with a
        GenBank country among the study countries (or none)                  -> own_likely; else unclear
      own, created > `before` years before the paper, in a paper that also has new own sequences
                                                                              -> own_old (re-used earlier data)
      own, created long before the paper, and the paper has no new ones: own (published late) up to `late` years,
        own_old beyond."""
    study_countries = study_countries or {}
    t = rows.copy()
    py = t.oa_id.map(pub_year)
    cy = pd.to_numeric(t.create_year, errors="coerce")
    old = cy.notna() & py.notna() & (cy < py - before)
    near = cy.notna() & py.notna() & (cy >= py - 2) & (cy <= py + 1)
    t["role_final"] = t.role
    t.loc[t.role.eq("unclear") & old, "role_final"] = "cited"
    own_new = t.role.eq("own") & ~old & cy.notna()
    blocks: dict = {}
    for w, a in zip(t.oa_id[own_new], t.accession[own_new]):
        p, n = _num(a)
        if p:
            blocks.setdefault((w, p), []).append(n)
    has_own = set(t.oa_id[t.role.eq("own")])
    gcol = t["genbank_country"] if "genbank_country" in t else pd.Series("", index=t.index)
    cand = t.role.eq("unclear") & near
    # many GenBank countries among the candidates of one paper = a reference compilation (phylogeography tables)
    n_c = gcol[cand & gcol.ne("")].groupby(t.oa_id[cand & gcol.ne("")]).nunique()
    for i in t.index[cand]:
        w = t.at[i, "oa_id"]
        p, n = _num(t.at[i, "accession"])
        in_block = p is not None and any(abs(n - x) <= block for x in blocks.get((w, p), []))
        sc = set(G.S(study_countries.get(w)).split("|")) - {""}
        gc = G.S(gcol.at[i])
        if in_block or (w not in has_own and (gc in sc if sc and gc else n_c.get(w, 0) <= 2)):
            t.at[i, "role_final"] = "own_likely"
    has_new = set(t.oa_id[own_new | t.role_final.eq("own_likely")])
    gap = py - cy
    t.loc[t.role.eq("own") & old & t.oa_id.isin(has_new), "role_final"] = "own_old"
    t.loc[t.role.eq("own") & old & ~t.oa_id.isin(has_new) & (gap > late), "role_final"] = "own_old"
    return t


def per_paper(rows: pd.DataFrame, study_countries: dict | None = None, papers=None) -> pd.DataFrame:
    """One row per paper with accessions: n_own (own + own_likely), n_cited, groups of own sequences, GenBank
    countries of own sequences, country_check (match / mismatch / missing in GenBank / no study country)."""
    study_countries = study_countries or {}
    col = "role_final" if "role_final" in rows else "role"
    out = []
    for w, g in rows.groupby("oa_id"):
        own = g[g[col].isin(["own", "own_likely"]) & g.kind.eq("nucleotide")]
        gcs = set(own.get("genbank_country", pd.Series(dtype=str))) - {""}
        sc = set(G.S(study_countries.get(w)).split("|")) - {""}
        if not len(own):
            chk = ""
        elif not sc:
            chk = "no_study_country"
        elif not gcs:
            chk = "missing_in_genbank"
        else:
            chk = "match" if gcs & sc else "mismatch"
        out.append({"oa_id": w, "n_own": len(own), "n_cited": int(g[col].eq("cited").sum()),
                    "n_unclear": int(g[col].eq("unclear").sum()),
                    "n_projects": int(g.kind.isin(["bioproject", "sra", "biosample"]).sum()),
                    "own_groups": "; ".join(sorted(set(own.get("group", pd.Series(dtype=str))) - {""})),
                    "own_organisms": "; ".join(list(dict.fromkeys(o for o in own.get("organism", []) if o))[:8]),
                    "genbank_countries": "|".join(sorted(gcs)),
                    "share_own_with_country": round(own.genbank_country.ne("").mean(), 3)
                    if len(own) and "genbank_country" in own else None,
                    "country_check": chk,
                    "collection_year_min": pd.to_numeric(own.get("collection_year"), errors="coerce").min()
                    if len(own) and "collection_year" in own else None,
                    "create_year_min": pd.to_numeric(own.get("create_year"), errors="coerce").min()
                    if len(own) and "create_year" in own else None})
    pp = pd.DataFrame(out)
    if papers is not None:
        pp = pd.DataFrame({"oa_id": sorted(set(papers))}).merge(pp, on="oa_id", how="left")
        for c in ("n_own", "n_cited", "n_unclear", "n_projects"):
            pp[c] = pp[c].fillna(0).astype(int)
        pp = pp.fillna({"own_groups": "", "own_organisms": "", "genbank_countries": "", "country_check": ""})
    return pp
