"""
Generic LLM labeller (one label per record) with the screening engine's safety features:
cache keyed (oa_id, provider, version), failures never cached, record-number echo +
re-alignment, split fallback, local cache + Drive segments every BACKUP_SECONDS,
two models with a tie-break. Used for document types; reusable for other facets.

    lab = label(records, system_prompt, message_fn, labels, version,
                cache_dir=Path(".../lookups/llm"), providers=["gpt_6_luna", "deepseek"])
"""
from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import pandas as pd

from . import screen_llm as G

BATCH, WORKERS, BACKUP_SECONDS = 8, 5, 30
_LOCK = threading.Lock()


def _key(oa_id, provider, version):
    return f"{G.short_id(oa_id)}|{provider}|{version}"


class _Cache:
    def __init__(self, cache_dir: Path | None, name: str, local: str):
        self.dir = Path(cache_dir) / f"{name}.parts" if cache_dir else None
        self.local = Path(local)
        self.data: dict[str, dict] = {}
        self.offset, self.t = 0, 0.0
        on_drive = set()
        for f in (sorted(self.dir.glob("seg_*.jsonl")) if self.dir and self.dir.exists() else []):
            for line in open(f, encoding="utf-8"):
                try:
                    d = json.loads(line)
                    self.data[d["key"]] = d
                    on_drive.add(d["key"])
                except Exception:
                    pass
        if self.local.exists():                          # the local file is shared by every version: keep only this one
            for line in open(self.local, encoding="utf-8"):
                try:
                    d = json.loads(line)
                    if not str(d["key"]).endswith("|" + name):
                        continue
                    self.data[d["key"]] = d
                except Exception:
                    pass
            self.offset = self.local.stat().st_size
        missing = [d for k, d in self.data.items() if k not in on_drive]
        if self.dir and missing:
            self._write_seg("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in missing).encode(), "recovered")
        print(f"[llm cache {name}] {len(self.data):,} answers restored", file=sys.stderr)

    def _write_seg(self, b: bytes, tag: str):
        self.dir.mkdir(parents=True, exist_ok=True)
        f = self.dir / f"seg_{time.strftime('%Y%m%d_%H%M%S')}_{tag}_{self.offset:012d}.jsonl"
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(b)
        tmp.rename(f)

    def add(self, rows: list[dict]):
        with _LOCK:
            with open(self.local, "a", encoding="utf-8") as fh:
                for d in rows:
                    fh.write(json.dumps(d, ensure_ascii=False) + "\n")
                    self.data[d["key"]] = d

    def backup(self, force=False):
        if not self.dir or not self.local.exists():
            return
        if not force and time.time() - self.t < BACKUP_SECONDS:
            return
        with _LOCK:
            size = self.local.stat().st_size
            if size > self.offset:
                with open(self.local, "rb") as fh:
                    fh.seek(self.offset)
                    b = fh.read(size - self.offset)
                cut = b.rfind(b"\n") + 1
                if cut:
                    self._write_seg(b[:cut], "run")
                    self.offset += cut
            self.t = time.time()


def _call(provider, system, user, n, labels, field, max_retries=4):
    for attempt in range(max_retries):
        try:
            if G._COMPLETE is not None:
                txt = G._COMPLETE(provider, system, user)
            else:
                cfg = G.PROVIDERS[provider]
                kw = {k: cfg[k] for k in ("temperature", "max_tokens") if cfg.get(k) is not None}
                r = G.client_for(provider).chat.completions.create(
                    model=cfg["model"], messages=[{"role": "system", "content": system},
                                                  {"role": "user", "content": user}], **kw)
                txt = r.choices[0].message.content or ""
            arr = G._parse_array(txt)
            if not isinstance(arr, list):
                continue
            out = [None] * n
            for pos, o in enumerate(arr):
                if not isinstance(o, dict):
                    continue
                try:
                    i = int(o.get("i", pos + 1)) - 1
                except (TypeError, ValueError):
                    i = pos
                lab = G.S(o.get(field)).strip().lower().replace(" ", "_").replace("-", "_")
                if 0 <= i < n and out[i] is None and lab in labels:
                    conf = G.S(o.get("confidence")).lower()
                    out[i] = {"label": lab, "evidence": G.S(o.get("evidence"))[:300],
                              "confidence": conf if conf in ("high", "medium", "low") else "low"}
            if sum(x is not None for x in out) >= n - (1 if attempt else 0):
                return out
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"  [{provider}] batch failed: {type(e).__name__}: {str(e)[:100]}", file=sys.stderr)
            time.sleep(min(2 ** attempt, 20))
    return [None] * n


def label(records: pd.DataFrame, system_prompt: str, message_fn: Callable[[list[dict]], str],
          labels: list[str], version: str, cache_dir: Path | None = None,
          providers=("gpt_6_luna", "deepseek"), tiebreak="gpt_6_luna", field="type",
          local_cache: str = "/content/gtra_llm_label_cache.jsonl") -> pd.DataFrame:
    labels = set(labels)
    cache = _Cache(cache_dir, version, local_cache)
    recs = records.to_dict("records")
    try:
        for p in providers:
            todo = [r for r in recs if _key(r["oa_id"], p, version) not in cache.data]
            batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
            print(f"[{p}] {len(todo):,} records in {len(batches)} batches", file=sys.stderr)

            def job(b):
                res = _call(p, system_prompt, message_fn(b), len(b), labels, field)
                rows = [{"key": _key(r["oa_id"], p, version), "oa_id": G.short_id(r["oa_id"]), "provider": p, **a}
                        for r, a in zip(b, res) if a]
                if len(b) > 1 and len(rows) < len(b):         # split fallback for the misses
                    for r, a in zip(b, res):
                        if not a:
                            one = _call(p, system_prompt, message_fn([r]), 1, labels, field, 2)[0]
                            if one:
                                rows.append({"key": _key(r["oa_id"], p, version), "oa_id": G.short_id(r["oa_id"]),
                                             "provider": p, **one})
                cache.add(rows)
                return len(rows)

            with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                for fut in as_completed([ex.submit(job, b) for b in batches]):
                    fut.result()
                    cache.backup()
    finally:
        cache.backup(force=True)
    rows = []
    for r in recs:
        a = {p: cache.data.get(_key(r["oa_id"], p, version)) for p in providers}
        got = {p: x for p, x in a.items() if x}
        labs = {x["label"] for x in got.values()}
        final = (got[tiebreak]["label"] if tiebreak in got else next(iter(got.values()))["label"]) if got else None
        rows.append({"oa_id": G.short_id(r["oa_id"]), "label": final, "agree": len(got) == len(providers) and len(labs) == 1,
                     **{f"{p}_label": (a[p] or {}).get("label") for p in providers},
                     "evidence": (got.get(tiebreak) or next(iter(got.values()), {}) or {}).get("evidence") if got else None,
                     "version": version})
    out = pd.DataFrame(rows)
    print(f"answered {out['label'].notna().mean():.1%} | models agree {out['agree'].mean():.1%}", file=sys.stderr)
    return out


# =========================================================================== #
# Structured extraction: one JSON object per record (lists of entities, relations)
# =========================================================================== #
def _call_obj(provider, system, user, n, validate, max_retries=4):
    for attempt in range(max_retries):
        try:
            if G._COMPLETE is not None:
                txt = G._COMPLETE(provider, system, user)
            else:
                cfg = G.PROVIDERS[provider]
                kw = {k: cfg[k] for k in ("temperature", "max_tokens") if cfg.get(k) is not None}
                r = G.client_for(provider).chat.completions.create(
                    model=cfg["model"], messages=[{"role": "system", "content": system},
                                                  {"role": "user", "content": user}], **kw)
                txt = r.choices[0].message.content or ""
            arr = G._parse_array(txt)
            if not isinstance(arr, list):
                continue
            out = [None] * n
            for pos, o in enumerate(arr):
                if not isinstance(o, dict):
                    continue
                try:
                    i = int(o.get("i", pos + 1)) - 1
                except (TypeError, ValueError):
                    i = pos
                if 0 <= i < n and out[i] is None:
                    out[i] = validate(o)
            if sum(x is not None for x in out) >= n - (1 if attempt else 0):
                return out
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"  [{provider}] batch failed: {type(e).__name__}: {str(e)[:100]}", file=sys.stderr)
            time.sleep(min(2 ** attempt, 20))
    return [None] * n


def extract(records: pd.DataFrame, system_prompt: str, message_fn: Callable[[list[dict]], str],
            validate: Callable[[dict], dict | None], version: str, cache_dir: Path | None = None,
            providers=("gpt_6_luna",), batch: int = 4,
            local_cache: str = "/content/gtra_llm_extract_cache.jsonl") -> dict[str, dict[str, dict]]:
    """Returns {provider: {oa_id: validated object}}. Same cache/backup/resume as label()."""
    cache = _Cache(cache_dir, version, local_cache)
    recs = records.to_dict("records")
    try:
        for p in providers:
            todo = [r for r in recs if _key(r["oa_id"], p, version) not in cache.data]
            batches = [todo[i:i + batch] for i in range(0, len(todo), batch)]
            print(f"[{p}] {len(todo):,} records in {len(batches)} batches", file=sys.stderr)

            def job(b):
                res = _call_obj(p, system_prompt, message_fn(b), len(b), validate)
                if len(b) > 1:
                    for k, (r, a) in enumerate(zip(b, res)):
                        if a is None:
                            res[k] = _call_obj(p, system_prompt, message_fn([r]), 1, validate, 2)[0]
                cache.add([{"key": _key(r["oa_id"], p, version), "oa_id": G.short_id(r["oa_id"]),
                            "provider": p, "obj": a} for r, a in zip(b, res) if a is not None])

            with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                for fut in as_completed([ex.submit(job, b) for b in batches]):
                    fut.result()
                    cache.backup()
    finally:
        cache.backup(force=True)
    return {p: {G.short_id(r["oa_id"]): cache.data[_key(r["oa_id"], p, version)]["obj"]
                for r in recs if _key(r["oa_id"], p, version) in cache.data} for p in providers}


def cached_answers(records: pd.DataFrame, version: str, cache_dir: Path | None, provider: str = "gpt_6_luna",
                   local_cache: str = "/content/gtra_llm_extract_cache.jsonl") -> dict[str, dict[str, dict]]:
    """The answers already saved for these records (no API call): {provider: {oa_id: object}}."""
    c = _Cache(cache_dir, version, local_cache)
    out = {}
    for oid in records["oa_id"]:
        d = c.data.get(_key(oid, provider, version))
        if d and d.get("obj") is not None:
            out[G.short_id(oid)] = d["obj"]
    return {provider: out}
