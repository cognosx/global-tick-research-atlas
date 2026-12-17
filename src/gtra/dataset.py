"""GTRA entity dataset: the nine-block record (schema gtra-entities-3) and the three release layers.

Data dictionary: "GTRA entity dataset — data dictionary (draft v0.1)" (Claude Docs), decisions in docs/decisions.md.

    v3 = [to_v3(j) for j in records_v2]          # from pilot_entities_*_private.jsonl (gtra-entities-2)
    A  = build_papers(v3, biblio=sample, ref_taxa=rt, income=inc)      # layer A, one row per paper
    B  = build_long(v3)                          # layer B, dict of long tables
    C  = build_reference(v3, dump_dir=..., income=inc, additions=[...])   # layer C, dict of lookups
    write_release(out_dir, A, B, C, public=True)

Public = no abstracts, no verbatim text (as_written, evidence quotes, control values as written).
Only role "studied" organisms and link_type "driver" feed the flat lists, flags and counts of layer A.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from . import entities as E
from . import screen_llm as G

SCHEMA_V3 = "gtra-entities-3"
BLOCKS = ["record", "organisms", "where", "when", "study", "control", "drivers", "one_health", "relations"]

SOFT_TICK_GENERA = {"Argas", "Ornithodoros", "Ornithodorus", "Otobius", "Carios", "Alectorobius", "Antricola",
                    "Nothoaspis", "Chiropterargas", "Ogadenus", "Pavlovskyella", "Persicargas", "Reticulinasus",
                    "Secretargas", "Microargas", "Navis", "Proknekalia"}
PROTOZOA_GENERA = {"Babesia", "Theileria", "Hepatozoon", "Cytauxzoon", "Plasmodium", "Leishmania", "Trypanosoma",
                   "Toxoplasma", "Neospora", "Cryptosporidium", "Eimeria", "Giardia", "Trichomonas"}
FUNGUS_GENERA = {"Candida", "Aspergillus", "Penicillium", "Metarhizium", "Beauveria", "Cordyceps", "Lecanicillium"}
LIVESTOCK = {"cattle", "small_ruminants", "pigs", "horses", "camels"}
COMPANION = {"dogs", "cats"}
WILDLIFE = {"wild_mammals", "rodents", "birds", "reptiles", "amphibians"}
CLIMATE = {"temperature", "humidity_precipitation", "climate_general", "season_phenology"}
HOST_DRV = {"host_density_wildlife", "host_species_community", "host_traits_age_sex_condition",
            "host_immunity_genetics", "livestock_management", "animal_movement_trade_travel", "migratory_birds"}
LANDSCAPE = {"land_use_land_cover", "vegetation_habitat", "landscape_fragmentation", "urbanization", "soil_geology",
             "altitude_latitude", "biodiversity"}
HUMAN = {"human_behaviour_occupation", "socioeconomic_access"}
RESIST = {"acaricide_use_practices", "resistance_genes_mutations"}
CONTINENTS = {"Africa": "geo_africa", "America": "geo_americas", "Asia": "geo_asia", "Europe": "geo_europe",
              "Oceania": "geo_oceania"}
OTHER_VECTORS = {"mosquito", "sand_fly", "biting_midge", "black_fly", "tsetse_fly", "flea", "louse", "ked_louse_fly",
                 "true_bug", "mite"}


def _genus(name: str) -> str:
    n = G.S(name).strip()
    return n.split()[0] if n and n[:1].isupper() else ""


def _en(x) -> str:
    """{"as_written","en"} or a plain string -> the English text."""
    return G.S(x.get("en") or x.get("as_written")) if isinstance(x, dict) else G.S(x)


def tick_family(name: str) -> str:
    g = _genus(name)
    if not g:
        return ""
    return "Argasidae" if g in SOFT_TICK_GENERA else "Nuttalliellidae" if g == "Nuttalliella" else "Ixodidae"


def pathogen_type(name: str, taxid=None, lineage: dict | None = None) -> str:
    """bacteria / virus / protozoa / fungus; NCBI lineage when known (ref_taxa), else name rules."""
    if lineage and lineage.get("superkingdom"):
        sk = lineage["superkingdom"]
        if sk == "Viruses":
            return "virus"
        if sk in ("Bacteria", "Archaea"):
            return "bacteria"
        return "fungus" if lineage.get("kingdom") == "Fungi" else "protozoa"
    n = G.S(name)
    if re.search(r"virus|viridae|\bvirales\b|\b[A-Z]{2,6}V\b", n):
        return "virus"
    g = _genus(n)
    if g in PROTOZOA_GENERA:
        return "protozoa"
    if g in FUNGUS_GENERA:
        return "fungus"
    return "bacteria" if g or taxid else ""


# ------------------------------------------------------------------ nine-block record

_FALSE_FRIENDS = re.compile(r"guinea\s*pig|prairie\s*dog|raccoon\s*dog|sea\s*(cow|lion)|cattle\s*egret|"
                            r"flying\s*fox|fox\s*sparrow|horseshoe\s*bat|camel\s*cricket|dog\s*whelk", re.I)


_CLASS = {"birds": "bird", "reptiles": "reptile", "amphibians": "amphibian", "humans": "human"}


def _short(label: str, group: str = "") -> str:
    """A name label (≤ 5 words), never a phrase from the abstract. A trailing "(Latin name)" is dropped, and so is
    a label that names another class of animal (e.g. "indigenous cattle" on a bird)."""
    label = re.sub(r"\s*\([^()]*\)\s*$", "", G.S(label)).strip()
    if not 0 < len(label.split()) <= 5:
        return ""
    if group and not _FALSE_FRIENDS.search(label):
        own = E.HOSTS.get(group)
        cls = _CLASS.get(group, "mammal")
        if not (own and re.search(own, label, re.I)) and any(
                _CLASS.get(g, "mammal") != cls and re.search(rx, label, re.I) for g, rx in E.HOSTS.items()):
            return ""
    return label


def org_basis(e: dict) -> str:
    """How the organism is named in the paper: scientific_name, common_name, breed_or_local_name, group_word,
    llm_name (only the LLM's name; no list matched it)."""
    m = set(e.get("methods") or [])
    if e.get("level") == "breed":
        return "breed_or_local_name"
    if m & {"scientific", "synonym", "abbreviation", "abbreviation+rule", "acronym"}:
        return "scientific_name"
    if m & {"common_name", "common_name+rule"}:
        return "common_name"
    if "group_word" in m or e.get("level") in ("group", "unspecified"):
        return "group_word"
    return "llm_name"


def _org(e: dict, typ: str, group: str = "") -> dict:
    note = G.S(e.get("note"))
    confirmed = e.get("confirmed_tick")
    if confirmed is None:
        confirmed = bool(e.get("taxid")) or ("not in lexicon" not in note and bool(e.get("name")))
    return {"type": typ, "name": G.S(e.get("name")), "accepted_name": G.S(e.get("accepted_name")),
            "taxid": e.get("taxid"), "level": G.S(e.get("level")),
            "group": group, "role": G.S(e.get("role")) or "studied", "as_written": list(e.get("as_written") or []),
            "sources": list(e.get("sources") or []), "confirmed": bool(confirmed), "note": note,
            "basis": org_basis(e), "label_en": G.S(e.get("label_en")) or G.S(e.get("name"))}


def organisms(j: dict) -> list[dict]:
    out = []
    for t in j["ticks"]["taxa"]:
        out.append(_org(t, "tick", tick_family(t.get("name")) and
                        {"Ixodidae": "hard_tick", "Argasidae": "soft_tick"}.get(tick_family(t.get("name")), "other_tick")))
    for v in j["ticks"].get("likely_vector", []):
        out.append({"type": "tick", "name": G.S(v.get("name")), "taxid": None, "level": "unspecified",
                    "group": {"Ixodidae": "hard_tick", "Argasidae": "soft_tick"}.get(tick_family(v.get("genus")), ""),
                    "role": "guessed", "as_written": [], "sources": ["llm"], "confirmed": False,
                    "note": G.S(v.get("reason")), "basis": "llm_guess", "label_en": G.S(v.get("name"))})
    for p in j["pathogens"]:
        out.append(_org(p, "pathogen", G.S(p.get("group"))))
    en_of = {G.S(w.get("as_written")).lower(): G.S(w.get("en") or w.get("as_written"))
             for w in j["hosts"].get("as_written", []) if isinstance(w, dict)}
    covered = set()
    for h in j["hosts"]["taxa"]:
        lab = next((en_of[a.lower()] for a in h.get("as_written", []) if a.lower() in en_of), "")
        o = _org(dict(h, label_en=_short(lab, G.S(h.get("host_group")))), "host", G.S(h.get("host_group")))
        out.append(o)
        if o["role"] == "studied" and o["group"]:
            covered.add(o["group"])
    for g in j["hosts"].get("groups", []):   # a group the paper studies with no named species behind it
        if g in covered:
            continue
        words = [w for a, w in en_of.items() if re.search(E.HOSTS.get(g, r"$^"), a + " " + w, re.I)]
        out.append({"type": "host", "name": g, "taxid": None, "level": "group", "group": g, "role": "studied",
                    "as_written": [], "sources": ["llm"], "confirmed": True, "note": "host group without a named species",
                    "basis": "group_word", "label_en": "; ".join(dict.fromkeys(_short(w) for w in words if _short(w))) or g})
    for o in j["other_organisms"]:
        out.append(_org(o, "other", G.S(o.get("kind"))))
    return out


_TICK_WORD = re.compile(r"\b(hard |soft |ixodid |argasid |ixodic )?ticks?\b|клещ|кліщ|garrapat|carrapat|zecken?\b|"
                        r"\btiques?\b|zecche|kleszcz|klíšť|kene|teken|マダニ|ダニ|蜱", re.I)


def _iso3(x: str) -> str:
    x = G.S(x).strip()
    if not x or re.fullmatch(r"[A-Z]{3}", x):
        return x
    try:
        import logging
        import country_converter as coco
        logging.getLogger("country_converter").setLevel(logging.CRITICAL)
        y = coco.convert(x, to="ISO3", not_found="")
        return y if isinstance(y, str) and y else x
    except Exception:
        return x


def resolve_relations(rels: list[dict], taxa: list[dict], countries: list[str]) -> list[dict]:
    """Relation names are written as in the text; map them to the record's resolved organisms (same record only)."""
    look = {}
    for o in taxa:
        for w in [o["name"], *o["as_written"]]:
            if G.S(w):
                look.setdefault((o["type"], G.S(w).lower()), o["name"])
    out = []
    for r in rels:
        k = dict(r)
        for f, typ in (("tick", "tick"), ("pathogen", "pathogen"), ("host", "host")):
            w = G.S(r.get(f)).strip()
            if w:
                hit = look.get((typ, w.lower()))
                if not hit:                               # "R. sanguineus" written once, resolved name contains it
                    hit = next((n for (t, a), n in look.items() if t == typ and (a in w.lower() or w.lower() in a)
                                and len(a) > 3), "")
                if not hit and typ == "tick" and _TICK_WORD.search(w):
                    hit = "Ixodida (unspecified)"            # "ticks", "иксодовых клещей": a group word
                if not hit and typ == "host":                # "cattle", "patients", "campers": a host group
                    g = next((g for g, rx in E.HOSTS.items() if re.search(rx, w, re.I)), "")
                    if not g and re.search(r"\b(campers|people|persons|workers|soldiers|residents)\b", w, re.I):
                        g = "humans"
                    hit = f"{g} (group)" if g else ""
                k[f] = hit or w
                k[f + "_resolved"] = bool(hit)
        if G.S(r.get("country")):
            k["country"] = _iso3(r.get("country"))
            if not re.fullmatch(r"[A-Z]{3}", k["country"]) and len(countries) == 1:
                k["country"] = countries[0]                  # "Україна" in a record about one country
        out.append(k)
    return out


def to_v3(j: dict) -> dict:
    """gtra-entities-2 record (entities.record_json) -> nine-block record."""
    periods = j.get("study_periods") or ([j["study_period"]] if j.get("study_period", {}).get("start") else [])
    starts = [p["start"] for p in periods if p.get("start")]
    ends = [p.get("end") or p.get("start") for p in periods if p.get("start")]
    return {
        "schema": SCHEMA_V3,
        "record": {"oa_id": j["oa_id"], "extractor": j.get("extractor", ""), "lexicon": j.get("lexicon", ""),
                   "language": j.get("language", ""), "inputs": j.get("inputs", {})},
        "organisms": {"tick_level": j["ticks"].get("level", ""), "taxa": organisms(j),
                      "tick_groups_mentioned": j["ticks"].get("groups_mentioned", []),
                      "host_groups": j["hosts"].get("groups", []),
                      "diseases": [{"as_written": G.S(d.get("as_written")), "en": _en(d)} if isinstance(d, dict)
                                   else {"as_written": G.S(d), "en": G.S(d)} for d in j.get("diseases", [])]},
        "where": j.get("geography", {}),
        "when": {"periods": periods, "start": min(starts) if starts else None, "end": max(ends) if ends else None},
        "study": {"design": j.get("study_design", ""), "designs": j.get("study_designs", []),
                  "methods": j.get("methods", []), "lab_techniques": j.get("molecular", {}).get("techniques", []),
                  "molecular_targets": j.get("molecular", {}).get("targets", []),
                  "tick_stages": j["ticks"].get("stages", []), "tick_material": j["ticks"].get("material", []),
                  "habitats": j.get("habitat", []), "molecules": j.get("molecules", [])},
        "control": j.get("control", {"tools": [], "actives": [], "outcomes": []}),
        "drivers": j.get("drivers", []),
        "one_health": j.get("one_health", []),
        "relations": resolve_relations(j.get("relations", []), organisms(j), j.get("geography", {}).get("countries", [])),
        "evidence": j.get("evidence", ""),
    }


_PCT = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")


def active_en(c: dict, name: str) -> str:
    """tool_or_active is written as in the text; give its English form from the actives list."""
    m = {G.S(a.get("as_written")).lower(): _en(a) for a in c.get("actives", []) if isinstance(a, dict)}
    return m.get(G.S(name).lower(), G.S(name))


def ctrl_value_pct(text: str):
    m = _PCT.search(G.S(text))
    return float(m.group(1).replace(",", ".")) if m else None


def public_v3(v: dict) -> dict:
    """Public copy: no verbatim text from the abstract."""
    k = json.loads(json.dumps(v, default=str))
    k.pop("evidence", None)
    for o in k["organisms"]["taxa"]:
        o.pop("as_written", None)
    k["organisms"]["diseases"] = [{"en": d["en"]} for d in k["organisms"]["diseases"]]
    for blk in ("places", "regions"):
        k["where"][blk] = [{x: y for x, y in r.items() if x != "as_written"} for r in k["where"].get(blk, [])]
    for p in k["when"]["periods"]:
        p.pop("as_written", None)
    k["study"]["tick_material"] = [{x: y for x, y in m.items() if x != "as_written"} for m in k["study"]["tick_material"]]
    for m in k["study"]["molecules"]:
        m.pop("as_written", None)
    k["control"]["actives"] = [{"en": _en(a)} for a in k["control"].get("actives", [])]
    for o in k["control"].get("outcomes", []):
        o["value_pct"] = ctrl_value_pct(o.pop("value_as_written", ""))
        o["tool_or_active"] = active_en(v["control"], o.get("tool_or_active", ""))
    for d in k["drivers"]:
        d.pop("factor_as_written", None)
    for r in k["relations"]:
        r.pop("evidence", None)
    return k


# ------------------------------------------------------------------ layer A

def _jn(xs) -> str:
    return "|".join(sorted({G.S(x) for x in xs if G.S(x)}))


def host_detail(hosts: list[dict]) -> str:
    """What is behind each host group of one paper: "cattle: Bos taurus, Bos indicus (Nelore) | dogs: group word" """
    by = {}
    for o in hosts:
        g = o["group"] or "unassigned"
        if o["level"] == "group":
            by.setdefault(g, [])
            continue
        lab = o["name"]
        if o["basis"] == "breed_or_local_name" or (o.get("label_en") and o["label_en"].lower() not in lab.lower()
                                                     and o["basis"] != "scientific_name"):
            lab += f" ({o['label_en']})" if o.get("label_en") and o["label_en"] != o["name"] else ""
        by.setdefault(g, []).append(lab)
    return " | ".join(f"{g}: {', '.join(dict.fromkeys(v)) or 'group word only'}" for g, v in sorted(by.items()))


def paper_row(v: dict, lineage: dict | None = None, income: dict | None = None) -> dict:
    lineage, income = lineage or {}, income or {}
    T = [o for o in v["organisms"]["taxa"] if o["role"] == "studied"]
    ticks = [o for o in T if o["type"] == "tick" and o["confirmed"]]
    paths = [o for o in T if o["type"] == "pathogen"]
    hosts = [o for o in T if o["type"] == "host"]
    oth = [o for o in T if o["type"] == "other"]
    guess = [o for o in v["organisms"]["taxa"] if o["role"] == "guessed"]
    named_p = [o for o in paths if o["taxid"] or o["level"] not in ("", "unspecified")]   # not "RNA virus", "rickettsiae"
    ptypes = {pathogen_type(o["name"], o["taxid"], lineage.get(o["taxid"])) for o in paths} - {""}
    pgroups = {o["group"] for o in paths}
    hg = set(v["organisms"]["host_groups"]) | {o["group"] for o in hosts if o["group"]}
    okinds = {o["group"] for o in oth if o["group"]}
    w, s, c = v["where"], v["study"], v["control"]
    cs = w.get("countries", [])
    conts = set(w.get("continents", []))
    drv = [d for d in v["drivers"] if d.get("link_type", "driver") == "driver"]
    dc = {d["factor_category"] for d in drv}
    oh = set(v["one_health"])
    taxa_sp = [o["name"] for o in ticks if o["level"] in ("species", "complex")]
    gen = {_genus(o["name"]) for o in ticks} - {""}
    row = {
        "rec_oa_id": v["record"]["oa_id"], "rec_language": v["record"]["language"],
        "rec_has_abstract": bool(v["record"]["inputs"].get("abstract")),
        "rec_has_keywords": bool(v["record"]["inputs"].get("author_keywords")),
        "rec_extractor": v["record"]["extractor"], "rec_lexicon": v["record"]["lexicon"],
        "tick_level": v["organisms"]["tick_level"], "tick_species": _jn(taxa_sp), "tick_genera": _jn(gen),
        "tick_n_species": len(set(taxa_sp)), "tick_n_genera": len(gen),
        "tick_hard": any(o["group"] == "hard_tick" for o in ticks) or "Ixodidae" in v["organisms"]["tick_groups_mentioned"],
        "tick_soft": any(o["group"] == "soft_tick" for o in ticks) or "Argasidae" in v["organisms"]["tick_groups_mentioned"],
        "tick_likely_vector": _jn(o["name"] for o in guess),
        "tick_stages": _jn(x for x in s["tick_stages"] if x != "not_stated"), "tick_material": _jn(m.get("category") for m in s["tick_material"]),
        "path_names": _jn(o["name"] for o in named_p), "path_genera": _jn(_genus(o["name"]) for o in named_p),
        "path_groups": _jn(pgroups), "path_types": _jn(ptypes), "path_n": len({o["name"] for o in named_p}),
        "path_any": bool(paths),
        "path_has_tickborne": "tick_borne" in pgroups, "path_has_virus": "virus" in ptypes,
        "path_has_bacteria": "bacteria" in ptypes, "path_has_protozoa": "protozoa" in ptypes,
        "path_diseases": _jn(d["en"] for d in v["organisms"]["diseases"]),
        "host_groups": _jn(hg), "host_species": _jn(o["name"] for o in hosts if o["level"] in ("species", "genus")),
        "host_detail": host_detail(hosts),
        "host_humans": "humans" in hg, "host_livestock": bool(hg & LIVESTOCK),
        "host_companion": bool(hg & COMPANION), "host_wildlife": bool(hg & WILDLIFE),
        "oth_names": _jn(o["name"] for o in oth), "oth_kinds": _jn(okinds),
        "oth_has_biocontrol": any(k.startswith("biocontrol") for k in okinds),
        "oth_has_other_vectors": bool(okinds & OTHER_VECTORS),
        "geo_countries": _jn(cs), "geo_n_countries": len(set(cs)),
        "geo_regions": _jn(_en(r) for r in w.get("regions", [])), "geo_places": _jn(_en(r) for r in w.get("places", [])),
        "geo_un_subregions": _jn(w.get("un_subregions", [])), "geo_continents": _jn(conts),
        **{col: any(k in x for x in conts) for k, col in CONTINENTS.items()},
        "geo_income_groups": _jn(income.get(x, "") for x in cs),
        "geo_scope": w.get("scope", ""),
        "time_start": v["when"]["start"], "time_end": v["when"]["end"], "time_n_periods": len(v["when"]["periods"]),
        "time_span_years": (v["when"]["end"] - v["when"]["start"] + 1) if v["when"]["start"] and v["when"]["end"] else None,
        "study_design": s["design"], "study_designs": _jn(s["designs"]), "study_methods": _jn(s["methods"]),
        "study_lab_techniques": _jn(s["lab_techniques"]), "study_habitats": _jn(s["habitats"]),
        "study_molecular_targets": _jn(s["molecular_targets"]), "study_molecules": _jn(m.get("name") for m in s["molecules"]),
        "ctrl_tools": _jn(c.get("tools", [])), "ctrl_actives": _jn(_en(a) for a in c.get("actives", [])),
        "ctrl_outcomes": _jn(o.get("outcome") for o in c.get("outcomes", [])),
        "ctrl_any": bool(c.get("tools") or c.get("actives") or c.get("outcomes")),
        "ctrl_resistance_detected": any(o.get("outcome") == "resistance_detected" for o in c.get("outcomes", [])),
        "ctrl_vaccine": "vaccine" in c.get("tools", []) or any(o.get("outcome") == "vaccine_protection"
                                                                 for o in c.get("outcomes", [])),
        "drv_categories": _jn(dc), "drv_links": _jn(f"{d['factor_category']}>{d['outcome']}:{d['direction']}" for d in drv),
        "drv_n": len(drv), "drv_climate": bool(dc & CLIMATE), "drv_host": bool(dc & HOST_DRV),
        "drv_landscape": bool(dc & LANDSCAPE), "drv_human": bool(dc & HUMAN), "drv_resistance": bool(dc & RESIST),
        "drv_intervention_links": _jn(f"{d.get('factor_en')}>{d['outcome']}" for d in v["drivers"]
                                      if d.get("link_type") == "intervention"),
        "drv_mechanism_links": _jn(f"{d.get('factor_en')}>{d['outcome']}" for d in v["drivers"]
                                   if d.get("link_type") == "mechanism"),
        "oh_sectors": _jn(oh), "oh_human": "human" in oh, "oh_animal": "animal" in oh,
        "oh_environment": "environment" in oh, "oh_n_sectors": len(oh),
        "rel_n": len(v["relations"]),
        "rel_tick_pathogen": _jn(f"{r.get('tick')}~{r.get('pathogen')}" for r in v["relations"]
                                 if r.get("tick") and r.get("pathogen")),
    }
    return row


BIBLIO = {"oa_doi": "rec_doi", "oa_pmid": "rec_pmid", "oa_year": "rec_year", "oa_title": "rec_title",
          "oa_journal": "rec_journal", "oa_type": "rec_doc_type", "gtra_class": "rec_class",
          "count_as_study": "rec_count_as_study"}


def build_papers(v3: list[dict], biblio: pd.DataFrame | None = None, ref_taxa: pd.DataFrame | None = None,
                 income: dict | None = None) -> pd.DataFrame:
    lin = {}
    if ref_taxa is not None and len(ref_taxa):
        lin = {int(r.taxid): {"superkingdom": r.superkingdom, "kingdom": r.kingdom}
               for r in ref_taxa.itertuples() if pd.notna(r.taxid)}
    A = pd.DataFrame([paper_row(v, lin, income) for v in v3])
    for c in ("time_start", "time_end", "time_span_years"):
        A[c] = A[c].astype("Int64")
    if biblio is not None:
        b = biblio.rename(columns={**BIBLIO, "oa_id": "rec_oa_id"})
        keep = ["rec_oa_id"] + [c for c in BIBLIO.values() if c in b.columns]
        A = b[keep].drop_duplicates("rec_oa_id").merge(A, on="rec_oa_id", how="right")
    return A


# ------------------------------------------------------------------ layer B

def build_long(v3: list[dict], public: bool = True) -> dict[str, pd.DataFrame]:
    org, plc, per, drv, ctl, rel = [], [], [], [], [], []
    for v in v3:
        i = v["record"]["oa_id"]
        for o in v["organisms"]["taxa"]:
            r = {"rec_oa_id": i, "org_type": o["type"], "org_name": o["name"],
                 "org_accepted_name": o.get("accepted_name", ""),   # the authority's current name, when it differs
                 "org_taxid": o["taxid"],
                 "org_level": o["level"], "org_genus": _genus(o["name"]),
                 "org_family": tick_family(o["name"]) if o["type"] == "tick" else "",
                 "org_group": o["group"], "org_role": o["role"], "org_basis": o.get("basis", ""),
                 "org_label_en": o.get("label_en", ""), "org_sources": _jn(o["sources"]),
                 "org_confirmed": o["confirmed"], "org_note": o["note"]}
            if not public:
                r["org_as_written"] = _jn(o["as_written"])
            org.append(r)
        w = v["where"]
        for c in w.get("countries", []):
            plc.append({"rec_oa_id": i, "geo_level": "country", "geo_name": c, "geo_iso3": c, "geo_region_type": ""})
        for r in w.get("regions", []):
            plc.append({"rec_oa_id": i, "geo_level": "region", "geo_name": _en(r), "geo_iso3": "",
                        "geo_region_type": r.get("type", "") if isinstance(r, dict) else ""})
        for r in w.get("places", []):
            plc.append({"rec_oa_id": i, "geo_level": "place", "geo_name": _en(r), "geo_iso3": "", "geo_region_type": ""})
        for p in v["when"]["periods"]:
            per.append({"rec_oa_id": i, "time_start": p.get("start"), "time_end": p.get("end") or p.get("start"),
                        "time_precision": p.get("precision", "year"),
                        **({} if public else {"time_as_written": p.get("as_written", "")})})
        for d in v["drivers"]:
            drv.append({"rec_oa_id": i, "drv_link_type": d.get("link_type", "driver"),
                        "drv_category": d.get("factor_category"), "drv_factor": d.get("factor_en"),
                        "drv_outcome": d.get("outcome"), "drv_direction": d.get("direction"),
                        "drv_evidence": d.get("evidence_type"),
                        **({} if public else {"drv_factor_as_written": d.get("factor_as_written", "")})})
        c = v["control"]
        for t in c.get("tools", []):
            ctl.append({"rec_oa_id": i, "ctrl_kind": "tool", "ctrl_name": t, "ctrl_outcome": "", "ctrl_value_pct": None})
        for a in c.get("actives", []):
            ctl.append({"rec_oa_id": i, "ctrl_kind": "active", "ctrl_name": _en(a), "ctrl_outcome": "",
                        "ctrl_value_pct": None})
        for o in c.get("outcomes", []):
            r = {"rec_oa_id": i, "ctrl_kind": "outcome", "ctrl_name": active_en(c, o.get("tool_or_active")),
                 "ctrl_outcome": o.get("outcome"), "ctrl_value_pct": ctrl_value_pct(o.get("value_as_written", ""))}
            if not public:
                r["ctrl_value_as_written"] = o.get("value_as_written", "")
            ctl.append(r)
        for r0 in v["relations"]:
            r = {"rec_oa_id": i, "rel_tick": G.S(r0.get("tick")), "rel_pathogen": G.S(r0.get("pathogen")),
                 "rel_host": G.S(r0.get("host")), "rel_country": G.S(r0.get("country")),
                 "rel_resolved": all(r0.get(f + "_resolved", True) for f in ("tick", "pathogen", "host")
                                     if G.S(r0.get(f)))}
            if not public:
                r["rel_evidence"] = G.S(r0.get("evidence"))
            rel.append(r)
    per = pd.DataFrame(per)
    for c in ("time_start", "time_end"):
        if c in per:
            per[c] = pd.to_numeric(per[c], errors="coerce").astype("Int64")
    pl = pd.DataFrame(plc, columns=["rec_oa_id", "geo_level", "geo_name", "geo_iso3", "geo_region_type"])
    if len(pl):
        info = {c: E.region_info([c]) for c in pl["geo_iso3"].unique() if c}
        pl["geo_un_subregion"] = pl["geo_iso3"].map(lambda c: "|".join(info.get(c, {}).get("un_subregions", [])))
        pl["geo_continent"] = pl["geo_iso3"].map(lambda c: "|".join(info.get(c, {}).get("continents", [])))
    return {"paper_organisms": pd.DataFrame(org), "paper_places": pl, "paper_periods": per,
            "paper_drivers": pd.DataFrame(drv), "paper_control": pd.DataFrame(ctl),
            "paper_relations": pd.DataFrame(rel)}


# ------------------------------------------------------------------ layer C

RANKS = ["superkingdom", "kingdom", "phylum", "class", "order", "family", "genus", "species"]


def lineages(taxids, dump_dir) -> pd.DataFrame:
    """NCBI lineage for each taxid, from the taxdump already used for the lexicon (nodes.dmp, names.dmp)."""
    from . import taxa_lexicon as TX
    d = TX.download_taxdump(dump_dir)          # no-op when names.dmp/nodes.dmp are there (new Colab runtime: ~1 min)
    nodes = pd.read_csv(d / "nodes.dmp", sep="|", header=None, usecols=[0, 1, 2], dtype=str, engine="c")
    nodes = nodes.apply(lambda s: s.str.strip())
    parent = dict(zip(nodes[0].astype(int), nodes[1].astype(int)))
    rank = dict(zip(nodes[0].astype(int), nodes[2]))
    want, todo = set(), {int(t) for t in taxids if pd.notna(t) and str(t).strip() not in ("", "None")}
    for t in todo:
        x = t
        while x in parent and x not in want:
            want.add(x)
            if parent[x] == x:
                break
            x = parent[x]
    names = {}
    for ch in pd.read_csv(d / "names.dmp", sep="|", header=None, usecols=[0, 1, 3], dtype=str, chunksize=2_000_000):
        ch = ch.apply(lambda s: s.str.strip())
        ch = ch[ch[3].eq("scientific name")]
        ch = ch[ch[0].astype(int).isin(want)]
        names.update(dict(zip(ch[0].astype(int), ch[1])))
    rows = []
    for t in sorted(todo):
        r = {"taxid": t, "name": names.get(t, ""), "rank": rank.get(t, "")}
        x, path = t, []
        while x in parent:
            path.append(x)
            rk = "superkingdom" if rank.get(x) in ("superkingdom", "domain", "acellular root") else rank.get(x)
            if rk in RANKS and rk not in r:
                r[rk] = names.get(x, "")
            if parent[x] == x:
                break
            x = parent[x]
        r["ncbi_lineage"] = ";".join(names.get(y, "") for y in reversed(path))
        rows.append(r)
    out = pd.DataFrame(rows).reindex(columns=["taxid", "name", "rank", *RANKS, "ncbi_lineage"])
    return out


def build_ref_taxa(B: dict, dump_dir=None) -> pd.DataFrame:
    org = B["paper_organisms"]
    t = (org[org["org_taxid"].notna()].groupby("org_taxid")
         .agg(name=("org_name", "first"),
              accepted_name=("org_accepted_name", lambda s: next((x for x in s if x), "")) if "org_accepted_name" in org
              else ("org_name", "first"),
              org_type=("org_type", lambda s: "|".join(sorted(set(s)))),
              org_group=("org_group", lambda s: "|".join(sorted(set(x for x in s if x)))),
              n_papers=("rec_oa_id", "nunique")).reset_index().rename(columns={"org_taxid": "taxid"}))
    t["taxid"] = t["taxid"].astype(int)
    if dump_dir:
        lin = lineages(t["taxid"], dump_dir).drop(columns=["name"])
        t = t.merge(lin, on="taxid", how="left")
    else:
        for r in ["rank", *RANKS, "ncbi_lineage"]:
            t[r] = ""
    return t


def _label(v: str) -> str:
    return G.S(v).replace("_", " ")


DESIGN_DEF = {
    "field_survey": "ticks, hosts or pathogens collected or observed in the field",
    "clinical": "human or animal patients: case reports, case series, cohorts, surveillance or seroprevalence",
    "lab_experiment": "controlled laboratory work on ticks, pathogens or cells",
    "control_trial": "test of an acaricide, repellent, vaccine or biocontrol agent",
    "molecular_genomic": "molecular, genomic, transcriptomic or proteomic characterization as the main aim",
    "taxonomy_morphology": "species description, key, morphology or systematics",
    "modelling_mapping": "distribution, risk or population models; GIS and climate projections",
    "questionnaire_kap": "knowledge, attitude, practice or farmer surveys",
    "review_synthesis": "review, meta-analysis, checklist, bibliometrics",
    "method_development": "a new diagnostic, sampling or rearing method",
    "social_science": "qualitative, policy, anthropology, history or economics study",
    "other": "editorial, opinion, news, proceedings volume",
    "unclear": "no abstract and the title gives no hint",
}
LINK_DEF = {"driver": "ecological or epidemiological factor (counted in drv_ columns)",
            "intervention": "control product or programme and its effect (also in the control block)",
            "mechanism": "gene, protein or immune molecule acting on the outcome"}
ROLE_DEF = {"studied": "a subject of the study (counted)", "mentioned": "background only (not counted)",
            "guessed": "likely tick when none is named (kept apart, not counted)"}


def build_vocabulary() -> pd.DataFrame:
    fields = {
        "tick_level": E.TICK_LEVELS, "tick_stages": E.TICK_STAGES, "tick_material": E.TICK_MATERIAL,
        "path_groups": E.PATHOGEN_GROUPS, "path_types": ["bacteria", "virus", "protozoa", "fungus"],
        "host_groups": ["humans", "dogs", "cats", "cattle", "small_ruminants", "horses", "pigs", "camels", "rodents",
                        "birds", "reptiles", "amphibians", "wild_mammals"],
        "oth_kinds": [k for k in E.ORGANISM_KINDS if k not in ("bacteria", "virus", "protozoa", "fungus")],
        "org_type": ["tick", "pathogen", "host", "other"], "org_role": list(ROLE_DEF),
        "geo_scope": E.SCOPES, "geo_region_type": E.REGION_TYPES,
        "study_design": list(DESIGN_DEF), "study_methods": E.METHODS, "study_lab_techniques": E.LAB_TECHNIQUES,
        "study_habitats": E.HABITATS, "ctrl_outcomes": E.CONTROL_OUTCOMES, "ctrl_tools": list(E.CONTROL),
        "drv_category": E.DRIVER_CATEGORIES_V5, "drv_outcome": E.DRIVER_OUTCOMES,
        "drv_direction": E.DRIVER_DIRECTIONS, "drv_evidence": E.DRIVER_EVIDENCE, "drv_link_type": list(LINK_DEF),
        "oh_sectors": E.ONE_HEALTH,
    }
    defs = {"study_design": DESIGN_DEF, "drv_link_type": LINK_DEF, "org_role": ROLE_DEF}
    rows = [{"field": f, "value": x, "label": _label(x), "definition": defs.get(f, {}).get(x, "")}
            for f, vals in fields.items() for x in vals]
    return pd.DataFrame(rows)


WB_URL = "https://api.worldbank.org/v2/country?format=json&per_page=400"
WB_LEVEL = {"LIC": "low", "LMC": "lower_middle", "UMC": "upper_middle", "HIC": "high"}


# Not in the World Bank API country list: Taiwan ("Taiwan, China", high income in the World Bank classification file)
# and French overseas departments (part of France, high income).
INCOME_EXTRA = {"TWN": "high", "GUF": "high", "REU": "high", "GLP": "high", "MTQ": "high", "MYT": "high"}


def wb_income_groups(cache: str | Path | None = None) -> dict:
    """ISO3 -> World Bank income group (low, lower_middle, upper_middle, high); cached as csv."""
    if cache and Path(cache).exists():
        d = pd.read_csv(cache, dtype=str).fillna("")
        return {**INCOME_EXTRA, **{k: v for k, v in zip(d["iso3"], d["income_group"]) if v}}
    try:
        import requests
        js = requests.get(WB_URL, timeout=60).json()[1]
    except Exception as e:                       # offline: empty map, columns stay empty
        print("World Bank income groups not available:", e)
        return {}
    m = {c["id"]: WB_LEVEL.get(c["incomeLevel"]["id"], "") for c in js if c.get("incomeLevel", {}).get("id") in WB_LEVEL}
    if cache:
        pd.DataFrame({"iso3": list(m), "income_group": list(m.values())}).to_csv(cache, index=False)
    return {**INCOME_EXTRA, **m}


def build_countries(iso3s, income: dict | None = None) -> pd.DataFrame:
    import country_converter as coco
    cc = coco.CountryConverter()
    iso = sorted({x for x in iso3s if x})
    name = cc.convert(iso, src="ISO3", to="name_short", not_found="")
    info = [E.region_info([c]) for c in iso]
    return pd.DataFrame({"iso3": iso, "name": name if isinstance(name, list) else [name],
                         "un_subregion": ["|".join(i.get("un_subregions", [])) for i in info],
                         "continent": ["|".join(i.get("continents", [])) for i in info],
                         "income_group": [(income or {}).get(c, "") for c in iso]})


def build_reference(B: dict, dump_dir=None, income: dict | None = None, additions=None) -> dict[str, pd.DataFrame]:
    from . import taxa_lexicon as TX
    iso = set(B["paper_places"]["geo_iso3"]) if len(B["paper_places"]) else set()
    cur = TX.load_additions(additions or []) if additions is not None else TX.load_additions([])
    return {"ref_taxa": build_ref_taxa(B, dump_dir), "ref_vocabulary": build_vocabulary(),
            "ref_countries": build_countries(iso, income), "ref_curated_names": cur}


# ------------------------------------------------------------------ write

def write_release(out_dir, A: pd.DataFrame, B: dict, C: dict, v3: list[dict] | None = None, public: bool = True,
                  tag: str = "") -> list[Path]:
    """Writes layer A/B as parquet + csv, layer C as csv, and the nine-block JSON (public copy when public)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sfx = f"_{tag}" if tag else ""
    done = []
    for name, df in [("papers", A), *B.items()]:
        p = out / f"{name}{sfx}.parquet"
        df.to_parquet(p, index=False)
        df.to_csv(out / f"{name}{sfx}.csv", index=False)
        done.append(p)
    for name, df in C.items():
        p = out / f"{name}{sfx}.csv"
        df.to_csv(p, index=False)
        done.append(p)
    if v3 is not None:
        p = out / f"records{'_public' if public else '_private'}{sfx}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for v in v3:
                f.write(json.dumps(public_v3(v) if public else v, ensure_ascii=False, default=str) + "\n")
        done.append(p)
    return done
