"""
Import full texts downloaded by older harvesters, so they are never downloaded twice.

Works with any folder that holds files named <id>.<ext> (raw/, raw2/ ...) and, optionally,
section JSON files (<id>.json in sections/) and old manifests (*manifest*.parquet).

    scan(dirs)                      -> one row per legacy file (id, kind guessed from the bytes later)
    crosswalk(store, legacy_ids, id_tables)
                                    -> legacy id -> work id: same id, else through DOI / PMID / PMCID
                                       found in any table you give (old input tables, old manifests)
    import_files(store, files, xwalk)
                                    -> each file is read, its real format sniffed (old runs saved HTML
                                       as .bin or .xml), validated like a fresh download (identity check
                                       included), and copied into the store; the best file per format wins
    import_sections(store, files, xwalk)
                                    -> old section JSON, only for works that got no raw file
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from . import validate as V
from .net import sniff
from .store import QUALITY
from .util import S, norm_doi, norm_openalex, norm_pmcid, norm_pmid

RAW_SUBDIRS = ("raw", "raw2", "raw3", "pdf", "xml", "html")
SECTION_SUBDIRS = ("sections",)


def scan(dirs, verbose: bool = True) -> pd.DataFrame:
    rows = []
    for d in dirs:
        d = Path(d)
        if not d.exists():
            print(f"  [legacy] not found: {d}")
            continue
        for sub in RAW_SUBDIRS + SECTION_SUBDIRS:
            p = d / sub
            if not p.is_dir():
                continue
            n = 0
            for e in os.scandir(p):
                if e.is_file() and not e.name.startswith("."):
                    lid = e.name.split(".")[0]
                    rows.append({"legacy_id": lid, "path": e.path, "ext": e.name[len(lid) + 1:].lower(),
                                 "bytes": e.stat().st_size, "origin": d.name, "role":
                                 "sections" if sub in SECTION_SUBDIRS else "raw"})
                    n += 1
            if verbose:
                print(f"  [legacy] {d.name}/{sub}: {n:,} files")
    return pd.DataFrame(rows, columns=["legacy_id", "path", "ext", "bytes", "origin", "role"])


def old_manifests(dirs) -> pd.DataFrame:
    """Old manifests (source per id), newest file first, so the latest decision wins."""
    out = []
    for d in dirs:
        for f in sorted(Path(d).glob("*manifest*.parquet"), key=lambda f: f.stat().st_mtime, reverse=True):
            try:
                m = pd.read_parquet(f)
            except Exception:
                continue
            if "oa_id" in m.columns:
                m = m.rename(columns={"oa_id": "legacy_id"})
            if "legacy_id" in m.columns:
                m["manifest"] = f"{Path(d).name}/{f.name}"
                out.append(m)
    if not out:
        return pd.DataFrame(columns=["legacy_id", "source", "ok"])
    m = pd.concat(out, ignore_index=True)
    m["legacy_id"] = m["legacy_id"].astype(str).str.rsplit("/", n=1).str[-1]
    m = m.sort_values("ok", ascending=False, kind="stable") if "ok" in m.columns else m
    return m.drop_duplicates("legacy_id")


def crosswalk(store, legacy_ids, id_tables=(), verbose: bool = True) -> dict[str, str]:
    """legacy id -> work id. id_tables: DataFrames with an id column (oa_id / openalex_id / id / work_id)
    and any of doi / pmid / pmcid."""
    rows = store.rows
    direct = {k: k for k in rows}
    by_oa = {norm_openalex(w): w for w in rows if norm_openalex(w)}
    by_doi = {S(r.get("doi")): w for w, r in rows.items() if S(r.get("doi"))}
    by_pmid = {S(r.get("pmid")): w for w, r in rows.items() if S(r.get("pmid"))}
    by_pmc = {S(r.get("pmcid")): w for w, r in rows.items() if S(r.get("pmcid"))}
    out, how = {}, {"same id": 0, "via ids": 0}
    for lid in set(legacy_ids):
        w = direct.get(lid) or by_oa.get(norm_openalex(lid))
        if w:
            out[lid] = w
            how["same id"] += 1
    rest = set(legacy_ids) - set(out)
    for t in id_tables:
        if not rest:
            break
        t = t.copy()
        idc = next((c for c in ("oa_id", "openalex_id", "legacy_id", "work_id", "id") if c in t.columns), None)
        if idc is None:
            continue
        t["_lid"] = t[idc].astype(str).str.rsplit("/", n=1).str[-1]
        t = t[t["_lid"].isin(rest)]
        for r in t.to_dict("records"):
            w = (by_doi.get(norm_doi(r.get("doi") or r.get("oa_doi"))) or
                 by_pmid.get(norm_pmid(r.get("pmid") or r.get("oa_pmid"))) or
                 by_pmc.get(norm_pmcid(r.get("pmcid") or r.get("oa_pmcid"))))
            if w and r["_lid"] in rest:
                out[r["_lid"]] = w
                rest.discard(r["_lid"])
                how["via ids"] += 1
    if verbose:
        print(f"  [legacy] {len(out):,} of {len(set(legacy_ids)):,} legacy ids match a work "
              f"(same id {how['same id']:,}, through DOI/PMID/PMCID {how['via ids']:,}); "
              f"{len(rest):,} belong to no work of this project")
    return out


def import_files(store, files: pd.DataFrame, xwalk: dict, sources: pd.DataFrame | None = None,
                 workers: int = 8, sync_every: int = 2000, verbose: bool = True) -> pd.DataFrame:
    """Validate and copy legacy raw files. Returns one row per file with the verdict."""
    raw = files[(files.role == "raw") & files.legacy_id.isin(xwalk)].copy()
    raw["work_id"] = raw.legacy_id.map(xwalk)
    src = dict(zip(sources.legacy_id, sources.source)) if sources is not None and "source" in sources else {}
    # skip formats the store already has for the work
    raw = raw[[not any(store.has(w, f) for f in ("jats", "pdf")) for w in raw.work_id]]
    # bigger files first within a work: a full PDF beats a stub
    raw = raw.sort_values(["work_id", "bytes"], ascending=[True, False])
    verdicts = []

    def one(r):
        w = r["work_id"]
        try:
            content = Path(r["path"]).read_bytes()
        except OSError as e:
            return {**r, "kind": "", "verdict": f"read_error:{e.errno}"}
        kind = sniff(content)
        kind = "jats" if kind == "xml" else kind
        if kind not in ("jats", "pdf", "html"):
            return {**r, "kind": kind, "verdict": "unknown_format"}
        if store.has(w, kind) or (kind == "html" and (store.has(w, "pdf") or store.has(w, "jats"))):
            return {**r, "kind": kind, "verdict": "already_have"}
        v = V.check(kind, content, S(store.get(w).get("title")), S(store.get(w).get("doi")))
        if not v["ok"]:
            return {**r, "kind": kind, "verdict": v["reason"]}
        q = {k: v[k] for k in ("title_match", "identity", "pdf_pages", "pdf_chars", "pdf_scanned", "html_chars", "html_kind")
             if v.get(k) is not None}
        store.put(w, kind, content, f"legacy:{r['origin']}:{src.get(r['legacy_id'], '') or r['ext']}", **q)
        return {**r, "kind": kind, "verdict": "imported"}

    recs = raw.to_dict("records")
    # one work at a time per thread, so two files of the same work never race
    groups = {}
    for r in recs:
        groups.setdefault(r["work_id"], []).append(r)

    def group(rs):
        return [one(r) for r in rs]

    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(group, groups.values()):
            verdicts.extend(res)
            done += 1
            if done % sync_every == 0:
                store.sync(verbose=False)
                if verbose:
                    print(f"  [legacy] {done:,}/{len(groups):,} works | imported "
                          f"{sum(v['verdict'] == 'imported' for v in verdicts):,}")
    store.sync(verbose=False)
    out = pd.DataFrame(verdicts)
    if verbose and not out.empty:
        print("  [legacy] files:", out.verdict.value_counts().to_dict())
        print("  [legacy] imported by format:", out[out.verdict == "imported"].kind.value_counts().to_dict())
    return out


def import_sections(store, files: pd.DataFrame, xwalk: dict, verbose: bool = True) -> int:
    """Old section JSON as a last resort (status 'partial'), only for works with no raw file."""
    sec = files[(files.role == "sections") & files.legacy_id.isin(xwalk)].copy()
    sec["work_id"] = sec.legacy_id.map(xwalk)
    sec = sec[[not any(store.has(w, f) for f in QUALITY) for w in sec.work_id]]
    sec = sec.sort_values("bytes", ascending=False).drop_duplicates("work_id")
    n = 0
    for r in sec.to_dict("records"):
        try:
            store.put(r["work_id"], "legacy_sections", Path(r["path"]).read_bytes(), f"legacy:{r['origin']}")
            n += 1
        except OSError:
            pass
    store.sync(verbose=False)
    if verbose:
        print(f"  [legacy] section JSON kept for {n:,} works that have no raw file")
    return n
