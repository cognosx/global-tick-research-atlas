"""
Host - tick - pathogen network with evidence, from the full-text facts (prevalence, infestation) and the occurrence
records. Every link keeps its numbers and its paper, so a reader can go back to the source.

Link kinds (one row per record in `edges`):
    tick_host            ticks of a species found on a host          (infestation: n_examined / n_infested;
                                                                      occurrences: number of ticks collected)
    pathogen_tick        pathogen tested in ticks of a species       (n_tested / n_positive, life stage)
    pathogen_tick_host   pathogen in ticks taken from a host          (source of the tested ticks; basis "stated",
                                                                      "from_tested_organism" or "same_paper")
    pathogen_host        pathogen tested in the host itself          (blood, tissue, serum; humans included)

    edges(tables, occ, resolver)   long table (one row per record, with oa_id and a table reference)
    summary(e)                     one row per link: papers, records, positives / tested, pooled prevalence, countries
    host_gaps(e)                   hosts often infested but rarely or never screened for pathogens
    tick_gaps(e, occ)              tick species often collected but rarely or never tested
    negative_pairs(e)              pathogen x tick pairs tested in several papers and never found
    nodes(e)                       node list (for Gephi / Cytoscape / a web explorer)
    evidence_levels(e, texts)      evidence level of every pathogen-tick record (detection is not transmission)

Evidence levels (pathogen in tick; a positive record, highest level found for the link):
    1 detected_fed          found in ticks taken from a host (blood meal possible) or of unknown origin
    2 detected_questing     found in questing / unfed ticks (vegetation, traps)
    3 isolated              isolated or cultured from ticks
    4 vertical_or_stage     passed between life stages or to the eggs (transstadial / transovarial), from the text
    5 transmission_shown    transmission or vector competence shown by experiment (setting experimental + text cue)
    0 tested_negative       tested, never found
Write "found in" for levels 1-3 and "vector" only for levels 4-5.
"""
from __future__ import annotations

import re

import pandas as pd

from . import screen_llm as G
from . import entities as E
from . import fulltext_facts as X
from . import fulltext_occurrence as O

GENERIC_TICK = "ticks (not identified)"
QUESTING = "vegetation (questing)"


# ---------------------------------------------------------------- names
def tick_name(name: str, resolver=None) -> str:
    n = G.S(name).strip()
    if not n or O.taxon_group(n) == "unidentified" or re.fullmatch(r"(?i)(ixodid|argasid|hard|soft)?\s*ticks?", n):
        return GENERIC_TICK
    if O.taxon_group(n) == "non_tick":
        return ""
    full = O.full_name(n)
    if resolver is not None:
        name2, tid = O.resolve(full, resolver)
        if tid:
            return name2
    return full


EXTRA_HOSTS = {          # groups the GTRA host list does not cover; the resolver refines Latin names in Colab
    "livestock_mixed": r"\blivestock\b|\bdomestic (ruminants?|animals?)\b|\bfarm animals?\b",
    "small_mammals": r"\bsmall mammals?\b|\bshrews?\b|\bhedgehogs?\b|\berinaceus\b|\bsorex\b|\bcrocidura\b|\belephantulus\b|\bmicromammals?\b",
    "wild_mammals": r"\bsus scrofa\b|\bpangolins?\b|\bodocoileus\b|\bcapreolus\b|\bcervus\b|\bvulpes\b|\bfox(es)?\b|\bjackals?\b|"
                    r"\bcanis aureus\b|\bbadgers?\b|\bmeles\b|\bhares?\b|\blepus\b|\brabbits?\b|\bopossums?\b|\bdidelphis\b|"
                    r"\braccoons?\b|\bprocyon\b|\bantelopes?\b|\bgiraffes?\b|\bzebras?\b|\bbats?\b|\bchiroptera\b",
    "primates": r"\bpapio\b|\bbaboons?\b|\bmonkeys?\b|\bmacaca\b|\bmacaques?\b|\bprimates?\b|\bchimpanzees?\b",
    "camels": r"\bcamelus\b",
    "small_ruminants": r"\bovis\b|\bcapra\b",
    "cattle": r"\bbos\b|\bbubalus\b",
    "dogs": r"\bcanis (lupus )?familiaris\b",
    "birds": r"\bguinea ?fowls?\b|\bturdus\b|\berithacus\b|\bparus\b|\bfringilla\b|\bsylvia\b|\bgarrulus\b|\bluscinia\b|"
             r"\bphylloscopus\b|\bemberiza\b|\banthus\b|\bgallus\b",
    "reptiles": r"\btestudo\b|\blacerta\b|\bpodarcis\b",
}
EXTRA_HOSTS_2 = {        # words in other languages, abbreviated binomials ("C. elaphus") and bird / mammal names
    "dogs": r"\bcanin(o|e)s?\b|\bc[ãa]o\b|\bcachorros?\b|\bsobak|собак",
    "cattle": r"\bbuffalos?\b|\bvacas?\b|\bnovilh|\bbezerr|\bterneros?\b|\bbos\b|\bboi\b|\bbois\b|\byaks?\b|коров|крупн",
    "horses": r"\bcaballos?\b|\bcavalos?\b|\bequidae\b|\bequus\b",
    "small_ruminants": r"\bovelhas?\b|\bovejas?\b|\bcabras?\b",
    "birds": r"\bfowls?\b|\bgulls?\b|\bterns?\b|\bpenguins?\b|\blayers?\b|\bwarblers?\b|\belaenia\b|\bthrush|"
             r"\bblackbirds?\b|\btits?\b|\brobins?\b|\bsparrows?\b|\bfinch|\bacrocephalus\b|\b[a]\. (palustris|"
             r"scirpaceus|dumetorum|arundinaceus|schoenobaenus)\b|\bt\. (merula|philomel\w*|iliacus|troglodyt\w*)\b|"
             r"\bp\. major\b|\bc\. (coccothraust\w*|chloris)\b|\bs\. (communis|atricapilla|borin)\b",
    "wild_mammals": r"\bcoyotes?\b|\bungulates?\b|\bartiodactyls?\b|\bcervids?\b|\bc\. (elaphus|capreolus)\b|"
                    r"\bs\. scrofa\b|\bpipistrellus\b|\bminiopterus\b|\bmyotis\b|\beptesicus\b|\bvespertilio\b|\bplecotus\b|"
                    r"\bnyctalus\b|\bbalantiopteryx\b|\brhinolophus\b|\bgazella\b|\bgazelles?\b",
    "small_mammals": r"\be\. myurus\b",
    "rodents": r"\b[am]\. (argenteus|speciosus|rex|rufocanus|rutilus|namaquensis|azarae|agrarius|flavicollis|sylvaticus|"
               r"glareolus|arvalis|musculus)\b|\bmyodes\b|\bmicrotus\b|\bmastomys\b|\bakodon\b",
    "livestock_mixed": r"\bdomestic(ated)? mammals?\b|\bcompanion animals?\b|домашних живот",
    "humans": r"\bhomo sapiens?\b|\bhomo\b|\bhuman hosts?\b|\bindividuals?\b|\bpersonnel\b|\bsoldiers?\b|\bpersons?\b",
    "rodents_latin": r"\bsciurus\b|\btamias\b|\bneotoma\b|\brattus\b|\bmus\b",
    "unspecified": r"^(naturally |infested |naturally infested )*animals?$|^unidentified( host)?s?$|^hosts?$",
}
_BINOMIAL = re.compile(r"\(([A-Z][a-z]+ [a-z]+)\)|^([A-Z][a-z]+ [a-z]+)$")


def host_name(name: str, resolver=None) -> tuple[str, str]:
    """(host, host group). A Latin binomial in the text is preferred ("red squirrels (Sciurus vulgaris)" -> Sciurus
    vulgaris); the group comes from the resolver or the GTRA host groups (cattle, dogs, rodents, birds, humans...)."""
    n = G.S(name).strip()
    if not n:
        return "", ""
    if re.search(r"(?i)\b(vegetation|questing|flagging|dragging|environment)\b", n):
        return QUESTING, "environment"
    low = n.lower()
    grp = host_group(low)
    if re.fullmatch(r"(?i)humans?|people|persons?|patients?|man", n):
        grp = "humans"
    m = _BINOMIAL.search(n)
    host = (m.group(1) or m.group(2)) if m else n if re.fullmatch(r"[A-Z][a-z]+", n) and grp and \
        not re.search(E.HOSTS.get(grp, "^$"), low) else re.sub(r"\s+", " ", low)
    hit = []
    if resolver is not None:
        hit = [h for h in resolver.resolve_name(host) if h.get("facet") == "hosts"]
        if hit:
            host = hit[0].get("name") or host
            grp = hit[0].get("host_group") or grp
    if not m and not hit:
        host = singular(host)
    return host, grp or "other"


def host_group(low: str) -> str:
    low = G.S(low).lower().strip()
    return next((g for g, rx in E.HOSTS.items() if re.search(rx, low)), "") or \
        next((g for g, rx in EXTRA_HOSTS.items() if re.search(rx, low)), "") or \
        next((g.replace("_latin", "") for g, rx in EXTRA_HOSTS_2.items() if re.search(rx, low)), "")


def singular(host: str) -> str:
    """English plural common names only ("dogs" -> "dog", "buffaloes" -> "buffalo", "mice" -> "mouse"). Latin
    names, abbreviations ("C. elaphus") and other languages ("cães", "vacas") are left as written."""
    h = G.S(host)
    if not h or not h.isascii() or re.search(r"\b[A-Za-z]\.\s", h) or re.search(r"[A-Z]", h[1:]):
        return h
    last = h.split()[-1]
    irregular = {"mice": "mouse", "geese": "goose", "people": "people", "sheep": "sheep", "deer": "deer",
                 "cattle": "cattle", "calves": "calf", "wolves": "wolf", "children": "child", "species": "species"}
    if last in irregular:
        new = irregular[last]
    elif re.search(r"(?:o|x|ch|sh|ss)es$", last):
        new = last[:-2]
    elif re.search(r"ies$", last) and len(last) > 4:
        new = last[:-3] + "y"
    elif last.endswith("s") and not last.endswith(("ss", "us", "is", "os")) and len(last) > 3:
        new = last[:-1]
    else:
        new = last
    return h[: len(h) - len(last)] + new


def pathogen_name(name: str, resolver=None) -> str:
    n = re.sub(r"\s*\([^)]*\)\s*$", "", G.S(name).strip())      # "canine herpes virus (CHV)" -> name
    n = re.sub(r"^Borreliella\b", "Borrelia", n)                  # one genus name for the Lyme group (sensu lato)
    n = re.sub(r"^Candidatus\b", "Ca.", n)
    low = n.lower()
    if low in X._VIRUS_ACRONYMS:
        n = X._VIRUS_ACRONYMS[low]
    if resolver is not None:
        hit = [h for h in resolver.resolve_name(n) if h.get("facet") == "pathogens"]
        if hit:
            return hit[0].get("name") or n
    return n[:1].upper() + n[1:] if n else n


def _ref(ev: str) -> str:
    e = G.S(ev).strip()
    m = re.match(r"(?i)^(table|tab\.|fig\.?|figure)\s*\S{1,6}", e)
    return m.group(0) if m else ""


_ABBR = re.compile(r"^([A-Z][a-z]{0,3})\.\s*(?:[a-z]\.\s*)?([a-z][a-z-]+)(.*)$")


def harmonize(names: pd.Series, papers: pd.Series, known: dict | None = None) -> pd.Series:
    """'I. ricinus' -> 'Ixodes ricinus', 'B. afzelii' -> 'Borrelia afzelii': first with the full names of the same
    paper (known), then corpus-wide when the initial + epithet belong to one full name only. Others unchanged."""
    known = known or {}
    full = {}
    for n in set(names.dropna()) | {k for v in known.values() for k in v}:
        w = G.S(n).strip().split()
        if len(w) >= 2 and re.fullmatch(r"[A-Z][a-z]{2,}", w[0]) and re.fullmatch(r"[a-z-]+", w[1]):
            full.setdefault((w[0][0], w[1]), set()).add(f"{w[0]} {w[1]}")
    out = []
    for n, w in zip(names.fillna(""), papers):
        m = _ABBR.match(n)
        if not m:
            out.append(n)
            continue
        key = (m.group(1)[0], m.group(2))
        own = {f"{k.split()[0]} {k.split()[1]}" for k in known.get(w, []) if len(G.S(k).split()) >= 2
               and re.fullmatch(r"[A-Za-z][a-z]{2,}", G.S(k).split()[0])                  # full genus names only
               and G.S(k).split()[0].lower().startswith(m.group(1).lower()) and G.S(k).split()[1] == m.group(2)}
        own = {o[0].upper() + o[1:] for o in own}
        cand = own if len(own) == 1 else {c for c in full.get(key, set()) if c.startswith(m.group(1))}
        out.append(next(iter(cand)) + m.group(3) if len(cand) == 1 else n)
    return pd.Series(out, index=names.index)


# ---------------------------------------------------------------- links
COLS = ["kind", "pathogen", "tick", "host", "host_group", "n_tested", "n_positive", "n_examined", "n_infested",
        "n_ticks", "life_stage", "country", "place", "basis", "oa_id", "ref", "evidence", "test", "tick_origin", "setting"]

_NEGATED = re.compile(r"(?i)\b(not|no evidence|failed to|unable to|could not|did not|absence of)\b")
LEVELS = {0: "tested_negative", 1: "detected_fed", 2: "detected_questing", 3: "isolated", 4: "vertical_or_stage",
          5: "transmission_shown"}
_VERTICAL = re.compile(r"(?i)trans-?stadial|trans-?ovarial|vertical(ly)? transmi|filial infection|"
                       r"(infected|positive) (eggs|larvae|egg masses|progeny|offspring)")
_TRANSMIT = re.compile(r"(?i)vector competen|transmission experiment|experimental(ly)? transmi|xenodiagnos|"
                       r"transmitted (\w+ ){0,6}to (naive|naïve|uninfected|susceptible|healthy)|"
                       r"(ticks?|nymphs?|adults?|larvae) (were )?(able|capable) (of|to) transmi|co-?feeding transmi")


def edges(t: dict[str, pd.DataFrame], occ: pd.DataFrame | None = None, resolver=None,
          known: dict | None = None) -> pd.DataFrame:
    """known = {oa_id: [full organism names of the paper]} (entity answers): used to expand abbreviations."""
    rows = []
    cache: dict = {}
    def c(f, x):
        k = (f.__name__, x)
        if k not in cache:
            cache[k] = f(x, resolver)
        return cache[k]

    inf = t.get("infestation", pd.DataFrame())
    for r in inf.to_dict("records") if len(inf) else []:
        tk = c(tick_name, r.get("tick"))
        h, g = c(host_name, r.get("host"))
        if tk and h and g != "environment":
            rows.append({"kind": "tick_host", "tick": tk, "host": h, "host_group": g, "n_examined": r.get("n_examined"),
                         "n_infested": r.get("n_infested"), "country": r.get("country", ""), "place": r.get("place", ""),
                         "basis": "infestation", "oa_id": r["oa_id"], "ref": _ref(r.get("evidence")),
                         "evidence": G.S(r.get("evidence"))})
    if occ is not None and len(occ):
        o = occ[occ.status.eq("present") & occ.host.fillna("").ne("")]
        if "taxon_group" in o:
            o = o[o.taxon_group.eq("tick")]
        for r in o.to_dict("records"):
            tk = G.S(r.get("scientificName")) or c(tick_name, r.get("species"))
            h, g = c(host_name, r.get("host"))
            if tk and h and g != "environment":
                rows.append({"kind": "tick_host", "tick": tk, "host": h, "host_group": g, "n_ticks": r.get("count"),
                             "life_stage": r.get("life_stage", ""), "country": r.get("country", ""),
                             "place": r.get("place", ""), "basis": "occurrence", "oa_id": r["oa_id"],
                             "ref": _ref(r.get("evidence")), "evidence": G.S(r.get("evidence"))})
    th = pd.DataFrame(rows, columns=COLS)
    hosts_of = {}                                       # (paper, tick) -> host groups, for the same-paper rule
    for w, tk, h, g in th[["oa_id", "tick", "host", "host_group"]].itertuples(index=False):
        hosts_of.setdefault((w, _tkey(tk)), set()).add((h, g))

    prev = t.get("prevalence", pd.DataFrame())
    if len(prev):
        sett = prev.get("setting", pd.Series("field", index=prev.index)).fillna("field")
        expt = prev[sett.eq("experimental") & prev.get("sample_type", pd.Series("", index=prev.index)).eq("tick")]
        for r in expt.to_dict("records"):          # lab infection / transmission: not prevalence, kept apart
            tk = c(tick_name, r.get("tested_organism"))
            if tk:
                rows.append({"kind": "pathogen_tick_experiment", "pathogen": c(pathogen_name, r.get("pathogen")),
                             "tick": tk, "n_tested": r.get("n_tested"), "n_positive": r.get("n_positive"),
                             "life_stage": r.get("life_stage", ""), "oa_id": r["oa_id"], "ref": _ref(r.get("evidence")),
                             "evidence": G.S(r.get("evidence")), "test": G.S(r.get("test")), "setting": "experimental",
                             "basis": "prevalence", "country": r.get("country", "")})
        prev = prev[sett.eq("field")]
    for r in prev.to_dict("records") if len(prev) else []:
        pg = c(pathogen_name, r.get("pathogen"))
        base = {"pathogen": pg, "n_tested": r.get("n_tested"), "n_positive": r.get("n_positive"),
                "life_stage": r.get("life_stage", ""), "country": r.get("country", ""), "place": r.get("place", ""),
                "oa_id": r["oa_id"], "ref": _ref(r.get("evidence")), "evidence": G.S(r.get("evidence")),
                "test": G.S(r.get("test")), "setting": "field"}
        st = G.S(r.get("sample_type"))
        if st == "tick":
            tk = c(tick_name, r.get("tested_organism"))
            if not tk:
                continue
            src = G.S(r.get("source"))
            origin = ("questing" if c(host_name, src)[1] == "environment" else "from_host") if src else "not_stated"
            rows.append({**base, "kind": "pathogen_tick", "tick": tk, "basis": "prevalence", "tick_origin": origin})
            if src:
                h, g = c(host_name, src)
                if g == "environment":                 # questing ticks: no host (counted by questing_share)
                    continue
                rows.append({**base, "kind": "pathogen_tick_host", "tick": tk, "host": h, "host_group": g,
                             "basis": G.S(r.get("source_basis")) or "stated", "tick_origin": "from_host"})
            else:
                hs = hosts_of.get((r["oa_id"], _tkey(tk)), set())
                if len({g for _, g in hs}) == 1:        # the paper took this tick from one host group only
                    h, g = sorted(hs)[0] if len(hs) == 1 else (next(iter(hs))[1], next(iter(hs))[1])
                    rows.append({**base, "kind": "pathogen_tick_host", "tick": tk, "host": h, "host_group": g,
                                 "basis": "same_paper", "tick_origin": "from_host"})
        elif st.startswith(("host_", "human_")):
            h, g = c(host_name, "humans" if st.startswith("human_") else r.get("tested_organism"))
            if h:
                rows.append({**base, "kind": "pathogen_host", "host": h, "host_group": g, "basis": "prevalence"})
    e = pd.DataFrame(rows, columns=COLS)
    for col in ("tick", "pathogen"):
        e[col] = harmonize(e[col], e.oa_id, known)
    if len(e):                                          # "c. elaphus" -> "Cervus elaphus" with the paper's own names
        h0 = e.host.fillna("")
        cap = h0.str.replace(r"^([a-z])\. ", lambda m: m.group(1).upper() + ". ", regex=True)
        h1 = harmonize(cap, e.oa_id, known)
        changed = h1.ne(cap)
        e.loc[changed, "host"] = h1[changed]
        regroup = changed & e.host_group.isin(["other", "unspecified", ""])
        e.loc[regroup, "host_group"] = [host_group(x) or g for x, g in zip(e.loc[regroup, "host"], e.loc[regroup, "host_group"])]
    for col in ("n_tested", "n_positive", "n_examined", "n_infested", "n_ticks"):
        e[col] = pd.to_numeric(e[col], errors="coerce")
    return e


def _sentences_with(text: str, word: str) -> list[str]:
    if not text or not word:
        return []
    return [x for x in re.split(r"(?<=[.!?])\s+", text) if word.lower() in x.lower()]


def evidence_levels(e: pd.DataFrame, texts: dict | None = None) -> pd.DataFrame:
    """Adds evidence_level (0-5) and evidence_label to pathogen_tick and pathogen_tick_experiment records.
    texts = {oa_id: full text}: levels 4 and 5 need a sentence naming the pathogen's genus (or the whole name for
    viruses) together with a transstadial / transovarial or transmission cue. Without texts only levels 0-3 and 5 for
    experimental records with a positive tick are given (5 only if the text cue is there when texts are given)."""
    d = e.copy()
    d["evidence_level"], d["evidence_label"] = pd.NA, ""
    m = d.kind.isin(["pathogen_tick", "pathogen_tick_experiment"])
    if not m.any():
        return d
    texts = texts or {}
    cue: dict = {}
    def cues(w, pg):
        k = (w, pg)
        if k not in cue:
            wds = pg.split()
            # species: the epithet (works for "B. afzelii" and "Borrelia afzelii"); genus or virus: the whole name
            key = wds[-1] if len(wds) >= 2 and not re.search(r"(?i)virus|\bsp+\.?$", pg) else pg
            ss = [x for x in _sentences_with(G.S(texts.get(w)), key) if not _NEGATED.search(x)]
            v = next((x for x in ss if _VERTICAL.search(x)), "")
            t = next((x for x in ss if _TRANSMIT.search(x)), "")
            cue[k] = (bool(v), bool(t), (t or v)[:400])
        return cue[k]
    lv, sent = [], []
    for r in d[m].itertuples():
        pos = pd.to_numeric(r.n_positive, errors="coerce")
        if pd.notna(pos) and pos == 0:
            lv.append(0)
            sent.append("")
            continue
        vert, trans, s_ = cues(r.oa_id, G.S(r.pathogen)) if texts else (False, False, "")
        sent.append(s_)
        if r.kind == "pathogen_tick_experiment":
            lv.append(5 if (trans or not texts) else (4 if vert else 3 if G.S(r.test) == "culture" else 1))
            continue
        L = 3 if G.S(r.test) == "culture" else 2 if G.S(r.tick_origin) == "questing" else 1
        if vert:
            L = max(L, 4)
        if trans:
            L = 5
        lv.append(L)
    d.loc[m, "evidence_level"] = lv
    d.loc[m, "evidence_label"] = [LEVELS[x] for x in lv]
    d["evidence_cue"] = ""                               # the sentence behind level 4-5 (private: text from the paper)
    d.loc[m, "evidence_cue"] = [x if L >= 4 else "" for x, L in zip(sent, lv)]
    return d


def evidence_check_sheet(e: pd.DataFrame, n: int = 60, seed: int = 2026) -> pd.DataFrame:
    """Random level 4-5 records (one per paper x pathogen x tick) with the sentence behind them, for a person to judge
    (ok = y: the sentence shows this tick passes on / transmits this pathogen in this study; n: background, another
    tick, or a statement about other studies)."""
    x = e[pd.to_numeric(e.get("evidence_level"), errors="coerce").ge(4)]
    x = x.drop_duplicates(["oa_id", "pathogen", "tick"])
    x = x.sample(min(n, len(x)), random_state=seed) if len(x) else x
    out = x[["oa_id", "pathogen", "tick", "kind", "evidence_label", "evidence_cue"]].copy()
    out.insert(0, "ok", "")
    out["note"] = ""
    return out.reset_index(drop=True)


def _tkey(name: str) -> tuple:
    """'I. ricinus' and 'Ixodes ricinus' -> ('i', 'ricinus'): same tick before the names are expanded."""
    w = re.findall(r"[A-Za-z]+", G.S(name))
    return (w[0][0].lower(), w[-1].lower()) if len(w) >= 2 else (G.S(name).lower(),)


def public(e: pd.DataFrame) -> pd.DataFrame:
    """No text from the papers: the evidence quote is dropped, the table reference ('Table 2') kept."""
    return e.drop(columns=["evidence", "evidence_cue"], errors="ignore")


# ---------------------------------------------------------------- views
def summary(e: pd.DataFrame, by_host: str = "host_group") -> pd.DataFrame:
    """One row per link (kind x pathogen x tick x host group): papers, records, positives / tested over the records
    that give both numbers, pooled prevalence, countries, hosts as written, papers."""
    if e.empty:
        return pd.DataFrame()
    d = e.assign(pathogen=e.pathogen.fillna(""), tick=e.tick.fillna(""), host=e.host.fillna(""),
                 host_group=e.host_group.fillna(""), country=e.country.fillna("").astype(str))
    both = d.n_tested.notna() & d.n_positive.notna()
    d["_pos"], d["_tst"] = d.n_positive.where(both), d.n_tested.where(both)
    g = d.groupby(["kind", "pathogen", "tick", by_host])
    s = pd.DataFrame({"papers": g.oa_id.nunique(), "records": g.size(), "n_positive": g._pos.sum(min_count=1),
                      "n_tested": g._tst.sum(min_count=1), "n_infested": g.n_infested.sum(min_count=1),
                      "n_examined": g.n_examined.sum(min_count=1), "n_ticks": g.n_ticks.sum(min_count=1),
                      "countries": g.country.agg(lambda x: ", ".join(sorted({c for c in x if c}))),
                      "hosts": g.host.agg(lambda x: "; ".join(sorted({h for h in x if h}))[:200]),
                      "basis": g.basis.agg(lambda x: ", ".join(sorted(set(x)))),
                      "paper_ids": g.oa_id.agg(lambda x: " ".join(sorted(set(x)))[:400])}).reset_index()
    if "evidence_level" in d:
        lvl = pd.to_numeric(d.evidence_level, errors="coerce")
        d["_lv"] = lvl
        g2 = d.groupby(["kind", "pathogen", "tick", by_host])
        best = g2._lv.max()
        s = s.merge(pd.DataFrame({"evidence_level": best,
                                  "papers_vector_evidence": d[lvl >= 4].groupby(["kind", "pathogen", "tick", by_host]).oa_id.nunique()
                                  }).reset_index(), on=["kind", "pathogen", "tick", by_host], how="left")
        s["evidence_label"] = s.evidence_level.map(lambda x: LEVELS.get(int(x), "") if pd.notna(x) else "")
        s["papers_vector_evidence"] = s.papers_vector_evidence.fillna(0).astype(int)
    s["prevalence_pct"] = (100 * s.n_positive / s.n_tested).round(1)
    return s.sort_values(["kind", "papers"], ascending=[True, False]).reset_index(drop=True)


def host_gaps(e: pd.DataFrame) -> pd.DataFrame:
    """Per host group: papers finding ticks on it, papers screening it (its blood / tissue, or ticks taken from it)
    for pathogens, tick species found on it, and the share screened. 'never screened' = infested, never tested."""
    if e.empty:
        return pd.DataFrame()
    th = e[e.kind.eq("tick_host") & e.host_group.ne("environment")]
    sc = e[e.kind.isin(["pathogen_host", "pathogen_tick_host"])]
    rows = []
    for g in sorted(set(th.host_group) | set(sc.host_group) - {"", "environment"}):
        a, b = th[th.host_group == g], sc[sc.host_group == g]
        rows.append({"host_group": g, "papers_ticks_found": a.oa_id.nunique(), "papers_screened": b.oa_id.nunique(),
                     "tick_species": a.tick.nunique(), "pathogens_tested": b.pathogen.nunique(),
                     "pathogens_found": b[b.n_positive.fillna(0) > 0].pathogen.nunique(),
                     "ticks": "; ".join(a.tick.value_counts().head(6).index)})
    d = pd.DataFrame(rows)
    d["share_screened"] = (d.papers_screened / d.papers_ticks_found.where(d.papers_ticks_found > 0)).round(2)
    d["status"] = d.apply(lambda r: "never screened" if r.papers_ticks_found and not r.papers_screened else
                          "rarely screened" if r.papers_ticks_found >= 3 and (r.share_screened or 0) < 0.25 else "", axis=1)
    return d.sort_values(["papers_ticks_found"], ascending=False).reset_index(drop=True)


def tick_gaps(e: pd.DataFrame, occ: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per tick species: papers collecting it (occurrences, infestation) vs papers testing it for any pathogen."""
    col = e[e.kind.eq("tick_host")][["oa_id", "tick"]]
    if occ is not None and len(occ):
        o = occ[occ.status.eq("present") & occ.get("taxon_group", pd.Series("tick", index=occ.index)).eq("tick")]
        col = pd.concat([col, pd.DataFrame({"oa_id": o.oa_id, "tick": o.get("scientificName", o.species)})])
    tst = e[e.kind.eq("pathogen_tick")]
    ticks = sorted(set(col.tick) | set(tst.tick) - {GENERIC_TICK, ""})
    rows = [{"tick": k, "papers_collected": col[col.tick == k].oa_id.nunique(),
             "papers_tested": tst[tst.tick == k].oa_id.nunique(),
             "pathogens_tested": tst[tst.tick == k].pathogen.nunique(),
             "pathogens_found": tst[(tst.tick == k) & (tst.n_positive.fillna(0) > 0)].pathogen.nunique()} for k in ticks]
    d = pd.DataFrame(rows)
    d["status"] = d.apply(lambda r: "never tested" if r.papers_collected and not r.papers_tested else "", axis=1)
    return d.sort_values("papers_collected", ascending=False).reset_index(drop=True)


def negative_pairs(e: pd.DataFrame, min_papers: int = 2) -> pd.DataFrame:
    """Pathogen x tick pairs tested in >= min_papers papers and never found positive (sum of positives = 0)."""
    s = summary(e[e.kind.eq("pathogen_tick")])
    if s.empty:
        return s
    return s[(s.papers >= min_papers) & (s.n_positive.fillna(-1) == 0)][
        ["pathogen", "tick", "papers", "records", "n_tested", "countries", "paper_ids"]].reset_index(drop=True)


def nodes(e: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, kind in (("pathogen", "pathogen"), ("tick", "tick"), ("host_group", "host")):
        x = e[e[col].fillna("").ne("")]
        for n, g in x.groupby(col):
            rows.append({"id": f"{kind}:{n}", "label": n, "type": kind, "papers": g.oa_id.nunique(), "records": len(g)})
    return pd.DataFrame(rows, columns=["id", "label", "type", "papers", "records"])


def graph_edges(s: pd.DataFrame) -> pd.DataFrame:
    """Edge list for Gephi / Cytoscape from summary(): source, target, kind, weight (papers)."""
    out = []
    for r in s.to_dict("records"):
        if r["kind"] == "tick_host":
            out.append(("tick:" + r["tick"], "host:" + r["host_group"], r["kind"], r["papers"]))
        elif r["kind"] == "pathogen_tick":
            out.append(("pathogen:" + r["pathogen"], "tick:" + r["tick"], r["kind"], r["papers"]))
        elif r["kind"] == "pathogen_host":
            out.append(("pathogen:" + r["pathogen"], "host:" + r["host_group"], r["kind"], r["papers"]))
    return pd.DataFrame(out, columns=["source", "target", "kind", "weight"])
