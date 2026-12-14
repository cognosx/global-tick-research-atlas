"""
Two review sheets asked by the specialist review (2026-12-13):

A. Blind second coder for the screening validation
    second_coder_sample(sheet, n)     ~150 of the 598 records coded by coder 1, the same strata in the same shares,
                                      the same text coder 1 saw (title + abstract as coded); no labels of coder 1 or
                                      of the models anywhere in the file
    write_second_sheet(sample, path)  the coding sheet (same layout and class list as coder 1's)
    agreement(sheet1, sheet2)         Cohen's kappa (9 classes and include / exclude) with bootstrap 95 % intervals,
                                      raw agreement, and the disagreements to discuss

B. Fresh random sample of the full run (papers the prompts were not tuned on)
    draw_fresh(papers, exclude, n)    papers stratified by parser (JATS / GROBID / PDF...), pilot papers left out
    fresh_sheets(ids, tables, ...)    one tab per extractor (up to `cap` rows per paper) + a coordinates tab
                                      (records with coordinates from ~30 papers, with a map link)
    write_workbook(path, sheets)      ok column first; answers already typed are kept when rebuilt

Judging: ok = y when the row is right as a whole (organism, number, place, all of it), n when anything is wrong
(write what in `note`; "missing ..." for an item the extractor left out). Notebook 26 scores these sheets.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import screen_llm as G

# ---------------------------------------------------------------- A. second coder
def _coder1(sheet) -> pd.DataFrame:
    c = pd.read_excel(sheet, sheet_name="coding")
    k = pd.read_excel(sheet, sheet_name="key_do_not_open")
    return c.merge(k[["record_no", "_stratum", "_weight"]], on="record_no", how="left")


def second_coder_sample(sheet, n: int = 150, seed: int = 20261214) -> pd.DataFrame:
    c = _coder1(sheet)
    c = c[c["class"].astype(str).str.strip().str.lower().isin(G.CLASSES)]
    sizes = c._stratum.value_counts()
    alloc = (sizes / sizes.sum() * n).round().astype(int).clip(lower=1).clip(upper=sizes)
    while alloc.sum() > n:
        alloc[alloc.idxmax()] -= 1
    parts = [c[c._stratum == s].sample(k, random_state=seed) for s, k in alloc.items() if k > 0]
    out = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    return pd.DataFrame({"record_no": range(1, len(out) + 1), "oa_id": out.oa_id, "oa_year": out.get("year"),
                         "oa_title": out.title, "coding_abstract": out.abstract.replace("[no abstract]", ""),
                         "_stratum": out._stratum, "_weight": out._weight, "coder1_record_no": out.record_no})


def write_second_sheet(sample: pd.DataFrame, path) -> Path:
    """Same sheet as coder 1's (classes list, review flag, evidence, memo). The hidden key holds the stratum and
    coder 1's record number only, never a label."""
    path = Path(path)
    G.write_pilot_sheet(sample, str(path.parent), name=path.name)
    from openpyxl import load_workbook
    wb = load_workbook(path)
    key = wb["key_do_not_open"]
    key.cell(1, key.max_column + 1).value = "coder1_record_no"
    col = key.max_column
    m = dict(zip(sample.record_no, sample.coder1_record_no))
    for r in range(2, key.max_row + 1):
        key.cell(r, col).value = int(m.get(key.cell(r, 1).value, 0)) or None
    wb.save(path)
    return path


def _boot_kappa(a, b, reps=1000, seed=1):
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    rng = np.random.default_rng(seed)
    est = [G.cohen_kappa(list(a[i]), list(b[i])) for i in (rng.integers(0, len(a), len(a)) for _ in range(reps))]
    return float(np.nanquantile(est, .025)), float(np.nanquantile(est, .975))


def agreement(sheet1, sheet2) -> dict[str, pd.DataFrame]:
    """Coder 1's blind codes (before adjudication) vs coder 2's, on the records both coded."""
    c1 = pd.read_excel(sheet1, sheet_name="coding")[["oa_id", "class"]]
    c2 = pd.read_excel(sheet2, sheet_name="coding")[["oa_id", "class"]]
    m = c1.merge(c2, on="oa_id", suffixes=("_1", "_2"))
    for k in ("class_1", "class_2"):
        m[k] = m[k].astype(str).str.strip().str.lower()
    m = m[m.class_1.isin(G.CLASSES) & m.class_2.isin(G.CLASSES)]
    inc1, inc2 = m.class_1.isin(G.TICK_CLASSES), m.class_2.isin(G.TICK_CLASSES)
    rows = []
    for name, a, b in (("class (9 classes)", m.class_1, m.class_2), ("include / exclude", inc1, inc2)):
        lo, hi = _boot_kappa(list(a), list(b)) if len(m) > 1 else (np.nan, np.nan)
        rows.append({"level": name, "records": len(m), "agreement": round(float((a.values == b.values).mean()), 3) if len(m) else np.nan,
                     "kappa": round(G.cohen_kappa(list(a), list(b)), 3) if len(m) else np.nan,
                     "kappa_ci_low": round(lo, 3), "kappa_ci_high": round(hi, 3)})
    dis = m[m.class_1.ne(m.class_2)].assign(include_differs=lambda d: d.class_1.isin(G.TICK_CLASSES) != d.class_2.isin(G.TICK_CLASSES))
    conf = pd.crosstab(m.class_1, m.class_2, rownames=["coder 1"], colnames=["coder 2"]) if len(m) else pd.DataFrame()
    return {"kappa": pd.DataFrame(rows), "disagreements": dis.sort_values("include_differs", ascending=False),
            "confusion": conf}


# ---------------------------------------------------------------- B. fresh sample of the full run
def draw_fresh(papers: pd.DataFrame, exclude: set | None = None, n: int = 100, seed: int = 20261214,
               by: str = "parser") -> pd.DataFrame:
    """papers: oa_id + `by`. Proportional to the strata, at least 2 per stratum when it has them."""
    d = papers[~papers.oa_id.isin(exclude or set())].drop_duplicates("oa_id").copy()
    d[by] = d[by].fillna("unknown").astype(str)
    sizes = d[by].value_counts()
    alloc = (sizes / sizes.sum() * n).round().astype(int).clip(lower=2).clip(upper=sizes)
    while alloc.sum() > n:
        alloc[alloc.idxmax()] -= 1
    parts = [d[d[by] == s].sample(k, random_state=seed) for s, k in alloc.items() if k > 0]
    return pd.concat(parts).reset_index(drop=True)


_SKIP = {"oa_id", "parser", "included", "relabelled"}


def _view(d: pd.DataFrame, maxlen: int = 300) -> pd.DataFrame:
    cols = [c for c in d.columns if c not in _SKIP and c != "evidence"]
    out = d[cols].copy()
    for c in cols:
        if out[c].dtype == object:
            out[c] = out[c].map(lambda v: G.S(v)[:maxlen] if not isinstance(v, (list, dict)) else str(v)[:maxlen])
    if "evidence" in d:
        out["evidence"] = d.evidence.map(lambda v: G.S(v)[:500])
    return out


def _link(w: str, doi: dict) -> str:
    return f"https://doi.org/{doi[w]}" if doi.get(w) else f"https://openalex.org/{w}"


def fresh_sheets(sample: pd.DataFrame, tables: dict, occ: pd.DataFrame | None = None, doi: dict | None = None,
                 cap: int = 6, coord_papers: int = 30, seed: int = 20261214) -> dict[str, pd.DataFrame]:
    """tables = {"prevalence": df, "occurrences": df, ...} (private tables: they hold the evidence sentence).
    Up to `cap` random rows per paper and table. Coordinates: records with lat / lon from `coord_papers` papers
    (sample papers first, then other papers with coordinates)."""
    doi = doi or {}
    ids = list(sample.oa_id)
    par = dict(zip(sample.oa_id, sample.get("parser", pd.Series("", index=sample.index))))
    out = {}
    for name, t in tables.items():
        if t is None or not len(t) or "oa_id" not in t:
            continue
        x = t[t.oa_id.isin(ids)]
        if not len(x):
            continue
        x = x.sample(frac=1, random_state=seed)
        x = x[x.groupby("oa_id").cumcount() < cap].sort_values("oa_id", kind="stable")
        v = _view(x)
        v.insert(0, "link", x.oa_id.map(lambda w: _link(w, doi)).values)
        v.insert(0, "parser", x.oa_id.map(par).values)
        v.insert(0, "oa_id", x.oa_id.values)
        v.insert(0, "ok", "")
        v["note"] = ""
        out[name[:31]] = v.reset_index(drop=True)
    if occ is not None and len(occ) and {"lat", "lon"} <= set(occ.columns):
        hc = occ[pd.to_numeric(occ.lat, errors="coerce").notna() & pd.to_numeric(occ.lon, errors="coerce").notna()]
        have = list(dict.fromkeys(w for w in ids if w in set(hc.oa_id)))
        rest = [w for w in hc.oa_id.drop_duplicates().sample(frac=1, random_state=seed) if w not in set(have)]
        pick = (have + rest)[:coord_papers]
        x = hc[hc.oa_id.isin(pick)]
        x = x[x.groupby("oa_id").cumcount() < 5]
        keep = [c for c in ["n", "species", "scientificName", "place", "admin", "country", "lat", "lon", "coords_as_written",
                            "evidence"] if c in x]
        v = x[keep].copy()
        v["map"] = [f"https://www.google.com/maps?q={a},{b}" for a, b in zip(x.lat, x.lon)]
        if "evidence" in v:
            v["evidence"] = v.evidence.map(lambda s: G.S(s)[:500])
        v.insert(0, "link", x.oa_id.map(lambda w: _link(w, doi)).values)
        v.insert(0, "oa_id", x.oa_id.values)
        v.insert(0, "ok", "")
        v["note"] = ""
        out["coordinates"] = v.reset_index(drop=True)
    return out


INSTRUCTIONS = [
    "One tab per extractor; rows come from a fresh random sample of the full run (papers the prompts were not tuned on).",
    "ok = y when the row is right as a whole (organism, numbers, place, date: all of it); n when anything is wrong.",
    "note: what is wrong, or 'missing ...' for something the paper reports that the extractor left out.",
    "Unsure: write ? in ok. Open the paper with the link; the evidence column is the sentence the model used.",
    "coordinates tab: y when the point is where the paper says (open the map link); n when it is wrong (swapped, wrong sign, "
    "wrong place).",
    "Answers are kept when the notebook rebuilds the sheet. Notebook 26 turns them into precision with intervals.",
]


def write_workbook(path, sheets: dict[str, pd.DataFrame], key=("oa_id", "n")) -> Path:
    """Writes the tabs + an instructions tab; keeps ok / note already typed (matched on oa_id + n, or oa_id + row)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = {}
    if path.exists():
        xl = pd.ExcelFile(path)
        for sh in xl.sheet_names:
            if sh.lower().startswith("instruction"):
                continue
            o = pd.read_excel(xl, sheet_name=sh, dtype=str).fillna("")
            k = [c for c in key if c in o]
            o["_k"] = o[k].astype(str).agg("|".join, axis=1) if k else o.index.astype(str)
            o["_k"] = o["_k"] + "#" + o.groupby("_k").cumcount().astype(str)
            old[sh] = o.set_index("_k")[["ok", "note"]].to_dict("index")
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame({"instructions": INSTRUCTIONS}).to_excel(xw, sheet_name="instructions", index=False)
        for sh, d in sheets.items():
            d = d.copy()
            k = [c for c in key if c in d]
            kk = d[k].astype(str).agg("|".join, axis=1) if k else d.index.astype(str)
            kk = kk + "#" + kk.groupby(kk).cumcount().astype(str)
            prev = old.get(sh, {})
            d["ok"] = [prev.get(x, {}).get("ok", "") for x in kk]
            d["note"] = [prev.get(x, {}).get("note", "") for x in kk]
            d.to_excel(xw, sheet_name=sh, index=False)
    return path


def progress(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame([{"tab": k, "rows": len(d), "papers": d.oa_id.nunique(), "answered": int(d.ok.astype(str).ne("").sum())}
                         for k, d in sheets.items()])
