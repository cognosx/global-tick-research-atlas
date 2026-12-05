"""
Split every stored full text into sections, references and objects, with the best parser available.

    parse_work(store, work_id, grobid_url)   -> (document, tried)   one work
    run(store, out_dir, ...)                 -> all works, in chunks, resumable
    consolidate(out_dir)                     -> one parquet per table

Parser ladder per work (strategy "first_good": stop at the first document scoring >= min_q;
strategy "best": run every parser the files allow and keep the best score):

    JATS  >  GROBID TEI (stored, or made now from the PDF when a GROBID server is given)
          >  PyMuPDF layout parser on the PDF  >  HTML  >  old section JSON

A missing abstract or title in the chosen document is filled from another parser's output.

Output folder:
    documents.parquet   one row per work: parser, quality flags (has_methods, has_results, ...), title,
                        abstract, keywords, funders (JSON), body size, scores of every parser tried
    sections.parquet    one row per section: order, level, heading, canonical, inherited, source, text
    references.parquet  one row per reference: text, doi, pmid, year, title
    objects.parquet     one row per table / figure / supplementary item: label, caption, table text (TSV)
    parts/              chunk files (resume); consolidate() rebuilds the four tables from them
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ..util import S
from . import html as P_HTML
from . import jats as P_JATS
from . import legacy as P_LEG
from . import pdf as P_PDF
from . import tei as P_TEI
from .model import PARSER_VERSION, quality

TABLES = ("documents", "sections", "references", "objects")
_NUMERIC = ("q_score", "body_chars", "other_share", "n_sections", "n_references", "n_tables", "n_figures", "order",
            "level", "n_chars", "n_words", "year")


def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    """One type per column in every part file: flags as nullable booleans, counts as numbers, the rest text.
    (A part holding a 'none' row gets NaN in its flags, which pandas then stores as text: parts stopped merging.)"""
    df = df.copy()
    for c in df.columns:
        if c.startswith("has_") or c == "inherited":
            def flag(v):
                if v is None or v is pd.NA or (isinstance(v, float) and v != v):
                    return None
                if isinstance(v, (bool,)) or type(v).__name__ == "bool_":
                    return bool(v)
                t = str(v).strip().lower()
                return None if t in ("", "<na>", "nan", "none") else t in ("true", "1")
            df[c] = df[c].astype(object).map(flag).astype("boolean")
        elif c in _NUMERIC:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        elif df[c].dtype == object or str(df[c].dtype) == "string":
            df[c] = df[c].astype("string")
    return df


def parse_work(store, w: str, grobid_url: str | None = None, strategy: str = "first_good", min_q: float = 0.6,
               keep_tei: bool = True, grobid_token: str | None = None) -> tuple[dict | None, list[dict]]:
    tried, docs = [], []

    def take(doc, fmt):
        if not doc:
            tried.append({"parser": fmt, "q_score": 0.0})
            return False
        q = quality(doc)
        doc["quality"] = q
        doc["source_format"] = fmt
        docs.append(doc)
        tried.append({"parser": doc["parser"], "q_score": q["q_score"]})
        return strategy == "first_good" and q["q_score"] >= min_q

    def safe(fn, content):
        try:
            return fn(content, w)
        except Exception:
            return None

    if store.has(w, "jats") and take(safe(P_JATS.parse, store.read(w, "jats")), "jats"):
        return _choose(docs), tried
    pdf = store.read(w, "pdf") if store.has(w, "pdf") else None
    tei = store.read(w, "tei") if store.has(w, "tei") else None
    if tei is None and pdf and grobid_url:
        tei = P_TEI.grobid_pdf(pdf, grobid_url, token=grobid_token)
        if tei and keep_tei:
            store.put(w, "tei", tei, "grobid")
        if tei is None:                                   # never silent: the failure and its reason are kept
            tried.append({"parser": "grobid_failed", "q_score": 0.0, "error": P_TEI.LAST_ERROR["reason"]})
    if tei and take(safe(P_TEI.parse, tei), "tei"):
        return _choose(docs), tried
    if pdf and take(safe(P_PDF.parse, pdf), "pdf"):
        return _choose(docs), tried
    if store.has(w, "html") and take(safe(P_HTML.parse, store.read(w, "html")), "html"):
        return _choose(docs), tried
    if store.has(w, "legacy_sections"):
        take(safe(P_LEG.parse, store.read(w, "legacy_sections")), "legacy_sections")
    return _choose(docs), tried


def _choose(docs: list[dict]) -> dict | None:
    if not docs:
        return None
    best = max(docs, key=lambda d: (d["quality"]["q_score"], -docs.index(d)))
    # sections from the best split; the rest from whichever parser found most (GROBID often splits a PDF worse
    # than the layout parser - e.g. Portuguese headings - but still reads its references and tables far better)
    for key in ("references", "objects", "funders", "keywords"):
        richest = max(docs, key=lambda d: len(d[key]))
        if len(richest[key]) > len(best[key]):
            best[key] = richest[key]
            best.setdefault("borrowed", []).append(f"{key}:{richest['parser']}")
    for d in docs:
        if not best["abstract"] and d["abstract"]:
            best["abstract"] = d["abstract"]
        if not best["title"] and d["title"]:
            best["title"] = d["title"]
    best["quality"] = quality(best)
    return best


def _rows(doc: dict, tried: list[dict]) -> dict[str, list[dict]]:
    w = doc["work_id"]
    q = doc["quality"]
    d = {"work_id": w, "parser": doc["parser"], "parser_version": PARSER_VERSION, "source_format": doc["source_format"],
         "language": doc["language"], "title": doc["title"], "abstract": doc["abstract"],
         "keywords": "|".join(doc["keywords"]), "funders": json.dumps(doc["funders"], ensure_ascii=False),
         "parsers_tried": json.dumps(tried), "borrowed": "|".join(doc.get("borrowed", [])), **q}
    secs = [{"work_id": w, **{k: s[k] for k in ("order", "level", "heading", "canonical", "inherited", "source",
                                                 "n_chars", "n_words", "text")}} for s in doc["sections"]]
    refs = [{"work_id": w, **r} for r in doc["references"]]
    objs = [{"work_id": w, "order": i, **o} for i, o in enumerate(doc["objects"])]
    return {"documents": [d], "sections": secs, "references": refs, "objects": objs}


def done_ids(out_dir, exclude_parsers=()) -> set[str]:
    """Works already split with this parser version (latest part wins), minus those split by exclude_parsers."""
    # a work is redone only if it was split by an excluded parser WITHOUT GROBID having been tried on it
    # (when GROBID was tried and the layout parser still scored better, the split stands)
    parts = Path(out_dir) / "parts"
    last = {}
    for f in sorted(parts.glob("documents_*.parquet")):
        try:
            df = pd.read_parquet(f)
        except Exception:
            continue
        tried = df["parsers_tried"].astype("string").fillna("") if "parsers_tried" in df else pd.Series("", index=df.index)
        for w, v, p, t in zip(df.work_id, df.parser_version, df.parser, tried):
            last[w] = (v, p, _grobid_tried(t))
    ex = set(exclude_parsers)
    return {w for w, (v, p, g) in last.items() if v == PARSER_VERSION and not (p in ex and not g)}


def _grobid_tried(t: str) -> bool:
    """GROBID really answered for this work (a 'grobid_failed' attempt does not count)."""
    return '"grobid_tei"' in t or '"tei"' in t


def run(store, out_dir, work_ids=None, grobid_url: str | None = None, workers: int = 4, chunk: int = 500,
        strategy: str = "first_good", min_q: float = 0.6, rerun: bool = False, verbose: bool = True,
        grobid_token: str | None = None, redo_parsers: tuple = ()) -> dict:
    """redo_parsers: works already split by one of these parsers are split again (e.g. ("pymupdf",) once a
    GROBID server is available, to replace the PyMuPDF splits of PDFs by GROBID ones)."""
    out = Path(out_dir)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    ids = list(work_ids) if work_ids is not None else list(store.rows)
    has_file = [w for w in ids if S(store.get(w).get("formats"))]
    done = set() if rerun else done_ids(out, exclude_parsers=redo_parsers)
    todo = [w for w in has_file if w not in done]
    if verbose:
        print(f"  {len(has_file):,} works with a file | {len(done & set(has_file)):,} already split | {len(todo):,} to do"
              + (f" | GROBID {grobid_url}" if grobid_url else " | no GROBID: PDFs go to the PyMuPDF parser"))
    run_id = time.strftime("%Y%m%d%H%M%S")
    t0 = time.time()
    n_ok = 0
    from .. import grobid_server as GS
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        if grobid_url and not GS.is_alive(grobid_url, grobid_token):
            print(f"  [grobid] {grobid_url} stopped answering before batch {i // chunk + 1}")
            log = Path("/content/grobid/grobid.log")
            if log.exists():
                print("  [grobid] end of its log:\n" + "\n".join(log.read_text(errors="replace").splitlines()[-8:]))
            import re as _re
            port = int((_re.search(r":(\d+)", grobid_url) or [0, 8070])[1])
            restarted = GS.start_local(port=port) if "localhost" in grobid_url else None
            if not restarted:
                print("  [grobid] could not restart it: stopping here (nothing is lost; rerun cell 3 then cell 4 -"
                      " PDFs split without GROBID are redone automatically)")
                break

        def one(w):
            try:
                return parse_work(store, w, grobid_url, strategy, min_q, grobid_token=grobid_token)
            except Exception as e:
                return None, [{"parser": "error", "q_score": 0.0, "error": type(e).__name__}]

        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(one, part))
        tabs = {t: [] for t in TABLES}
        g_ok = sum(any(x.get("parser") in ("grobid_tei", "tei") for x in tried) for _, tried in res)
        g_fail = [x.get("error", "") for _, tried in res for x in tried if x.get("parser") == "grobid_failed"]
        for w, (doc, tried) in zip(part, res):
            if doc is None:
                tabs["documents"].append({"work_id": w, "parser": "none", "parser_version": PARSER_VERSION,
                                          "parsers_tried": json.dumps(tried), "q_score": 0.0})
                continue
            n_ok += 1
            for t, rows in _rows(doc, tried).items():
                tabs[t].extend(rows)
        for t, rows in tabs.items():
            if rows:
                df = _tidy(pd.DataFrame(rows))
                df.to_parquet(out / "parts" / f"{t}_{run_id}_{i // chunk:05d}.parquet", index=False)
        store.sync(verbose=False)
        if verbose:
            el = (time.time() - t0) / 60
            k = i + len(part)
            gtxt = ""
            if grobid_url:
                import collections
                why = ", ".join(f"{r or '?'} {n}" for r, n in collections.Counter(g_fail).most_common(3))
                gtxt = f" | GROBID ok {g_ok}" + (f", failed {len(g_fail)} ({why})" if g_fail else "")
            print(f"  {k:,}/{len(todo):,} split | {n_ok:,} parsed{gtxt} | {el:.1f} min | ETA "
                  f"{el / k * (len(todo) - k):.0f} min")
        if grobid_url and g_ok == 0 and len(g_fail) >= 20:
            alive = GS.is_alive(grobid_url, grobid_token)
            print(f"  [grobid] every GROBID request of this batch failed ({len(g_fail)}; server "
                  f"{'alive' if alive else 'not answering'}): stopping so the PDFs are not split without it.\n"
                  "  HTTP 500 from a live local server usually means its PDF reader cannot run: rerun cell 3 (it\n"
                  "  restores the permissions), then cell 4. These PDFs are redone automatically.")
            break
    return consolidate(out, verbose)


def consolidate(out_dir, verbose: bool = True) -> dict:
    out = Path(out_dir)
    res = {}
    docs = []
    for f in sorted((out / "parts").glob("documents_*.parquet")):
        d = _tidy(pd.read_parquet(f))
        d["_part"] = f.name
        docs.append(d)
    if not docs:
        return res
    D = pd.concat(docs, ignore_index=True)
    D = D.sort_values("_part").drop_duplicates("work_id", keep="last")
    keep_parts = dict(zip(D.work_id, D._part.str.replace("documents_", "", regex=False)))
    res["documents"] = D.drop(columns="_part")
    for t in TABLES[1:]:
        frames = []
        for f in sorted((out / "parts").glob(f"{t}_*.parquet")):
            x = _tidy(pd.read_parquet(f))
            suffix = f.name.replace(f"{t}_", "")
            x = x[x.work_id.map(keep_parts).eq(suffix)]          # only the latest parse of each work
            frames.append(x)
        res[t] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    for t, df in res.items():
        _tidy(df).to_parquet(out / f"{t}.parquet", index=False)
    if verbose:
        print("  tables: " + " | ".join(f"{t} {len(df):,}" for t, df in res.items()))
    return res
