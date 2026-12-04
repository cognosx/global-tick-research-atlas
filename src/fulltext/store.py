"""
The full-text store: one folder per project, raw files kept once, one manifest row per work.

    <root>/
      README.md                       what this folder is (written on first use)
      manifest.parquet                one row per work: ids, status, files, quality, history
      ids.parquet                     cached identifier / open-access lookups (resolve step)
      files/jats/<sh>/<key>.xml       JATS XML (PMC, Europe PMC, bioRxiv) - best structure
      files/pdf/<sh>/<key>.pdf        PDFs (publisher, repository, preprint server)
      files/html/<sh>/<key>.html      HTML full-text pages (only when they hold the full text)
      files/tei/<sh>/<key>.tei.xml    GROBID output, when a parser stores it (parse step)
      files/legacy_sections/<sh>/<key>.json   section JSON from old runs whose raw file was lost
      inbox/                          drop PDFs / XML here by hand (name = DOI with / -> _ , or work id)
      logs/attempts_<run>.jsonl       one line per download attempt (for coverage diagnostics)

<sh> = 2 hex characters of sha1(key): 256 folders, never tens of thousands of files in one.

Google Drive mounted in Colab fails on long series of small writes (OSError 5). Files are
therefore written to a local stage folder first and copied to the store in batches (sync()),
with retries; the manifest is written atomically (temp file + rename).
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .util import S, file_key, now_iso, shard

FORMATS = {"jats": "xml", "pdf": "pdf", "html": "html", "tei": "tei.xml", "legacy_sections": "json"}
QUALITY = ["jats", "tei", "pdf", "html", "legacy_sections"]        # best first

ID_COLS = ["work_id", "key", "doi", "pmid", "pmcid", "title", "year"]
FILE_COLS = [c for f in FORMATS for c in (f"path_{f}", f"source_{f}")]
QUAL_COLS = ["title_match", "identity", "pdf_pages", "pdf_chars", "pdf_scanned", "html_chars", "html_kind",
             "license", "version", "oa_status", "is_oa"]
STATE_COLS = ["status", "best_format", "formats", "n_runs", "last_try", "last_mode", "tried",
              "fail_reason", "harvested_at"]
MANIFEST_COLS = ID_COLS + STATE_COLS + FILE_COLS + QUAL_COLS

STATUS_HELP = {
    "ok": "full text stored (JATS, PDF, or an HTML page holding the full text)",
    "partial": "only a weak document: an HTML abstract page or old section JSON",
    "no_oa": "no open-access location known for this work",
    "failed": "open locations known, but none gave a valid full text (blocked, broken, wrong paper)",
    "pending": "not tried yet",
}

README = """# Full-text store

Made by the `fulltext` toolkit. Raw files are kept once; parsing writes elsewhere.

- `manifest.parquet`: one row per work. `status`: {status}
- `files/<format>/<2 hex>/<key>.<ext>`: raw files. Formats by quality: JATS > TEI > PDF > HTML.
- `inbox/`: put files you got by hand here (name them `<work id>.pdf` or `<DOI with / replaced by _>.pdf`);
  the next harvest run imports them.
- `logs/`: one JSON line per download attempt.

Full texts are copyrighted: keep this folder private, publish only derived fields.
"""


class Store:
    def __init__(self, root, stage: str | None = "/content/_ft_stage"):
        self.root = Path(root)
        self.stage = Path(stage) if stage else None
        for d in ("files", "inbox", "logs"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        if self.stage:
            (self.stage / "files").mkdir(parents=True, exist_ok=True)
        if not (self.root / "README.md").exists():
            (self.root / "README.md").write_text(README.format(status="; ".join(
                f"`{k}` {v}" for k, v in STATUS_HELP.items())))
        self.lock = threading.RLock()
        self.rows: dict[str, dict] = {}
        self._pending: list[str] = []          # staged relative paths not yet copied
        self.run_id = time.strftime("%Y%m%d-%H%M%S")
        self._log_buf: list[str] = []
        self.load()

    # ------------------------------------------------------------------ manifest
    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.parquet"

    def load(self):
        if self.manifest_path.exists():
            df = pd.read_parquet(self.manifest_path)
            for c in MANIFEST_COLS:
                if c not in df.columns:
                    df[c] = None
            self.rows = {r["work_id"]: r for r in df.to_dict("records")}

    def frame(self) -> pd.DataFrame:
        with self.lock:
            df = pd.DataFrame(list(self.rows.values()))
        if df.empty:
            return pd.DataFrame(columns=MANIFEST_COLS)
        for c in MANIFEST_COLS:
            if c not in df.columns:
                df[c] = None
        return df[MANIFEST_COLS + [c for c in df.columns if c not in MANIFEST_COLS]]

    def save(self):
        df = self.frame()
        for c in ("year", "n_runs", "pdf_pages", "pdf_chars", "html_chars"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        for c in ("title_match",):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        obj = [c for c in df.columns if df[c].dtype == object]
        df[obj] = df[obj].astype("string")
        tmp_local = (self.stage or self.root) / "manifest.tmp.parquet"
        df.to_parquet(tmp_local, index=False)
        tmp = self.root / "manifest.tmp.parquet"
        if tmp_local != tmp:
            _copy(tmp_local, tmp)
        os.replace(tmp, self.manifest_path)

    def register(self, works: pd.DataFrame):
        """Add works (columns work_id + any of doi, pmid, pmcid, title, year); ids refreshed, history kept."""
        from .util import norm_doi, norm_pmcid, norm_pmid
        with self.lock:
            for w in works.to_dict("records"):
                wid = S(w.get("work_id"))
                if not wid:
                    continue
                r = self.rows.get(wid) or {c: None for c in MANIFEST_COLS} | {
                    "work_id": wid, "key": file_key(wid), "status": "pending", "n_runs": 0, "tried": ""}
                for c, f in (("doi", norm_doi), ("pmid", norm_pmid), ("pmcid", norm_pmcid)):
                    v = f(w.get(c))
                    if v:
                        r[c] = v
                if S(w.get("title")):
                    r["title"] = S(w.get("title"))[:500]
                if S(w.get("year")):
                    r["year"] = pd.to_numeric(w.get("year"), errors="coerce")
                self.rows[wid] = r

    def get(self, work_id) -> dict:
        return self.rows.get(work_id, {})

    def update(self, work_id, **kw):
        with self.lock:
            self.rows.setdefault(work_id, {"work_id": work_id, "key": file_key(work_id)}).update(kw)

    def add_tried(self, work_id, name: str):
        with self.lock:
            r = self.rows[work_id]
            t = set(filter(None, S(r.get("tried")).split("|")))
            t.add(name)
            r["tried"] = "|".join(sorted(t))

    # ------------------------------------------------------------------ files
    def rel(self, work_id, fmt) -> str:
        k = file_key(work_id)
        return f"files/{fmt}/{shard(k)}/{k}.{FORMATS[fmt]}"

    def has(self, work_id, fmt) -> bool:
        return bool(S(self.rows.get(work_id, {}).get(f"path_{fmt}")))

    def abspath(self, rel: str) -> Path:
        if self.stage and (self.stage / rel).exists():
            return self.stage / rel
        return self.root / rel

    def read(self, work_id, fmt) -> bytes | None:
        rel = S(self.rows.get(work_id, {}).get(f"path_{fmt}"))
        if not rel:
            return None
        p = self.abspath(rel)
        return p.read_bytes() if p.exists() else None

    def put(self, work_id, fmt: str, content: bytes, source: str, **quality) -> str:
        rel = self.rel(work_id, fmt)
        base = self.stage or self.root
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
        with self.lock:
            self.update(work_id, **{f"path_{fmt}": rel, f"source_{fmt}": source}, **quality)
            if self.stage:
                self._pending.append(rel)
            self.refresh_status(work_id)
        return rel

    def put_file(self, work_id, fmt: str, src_path, source: str, **quality) -> str:
        """Copy an existing file (legacy import) straight into the store - no stage needed."""
        rel = self.rel(work_id, fmt)
        _copy(Path(src_path), self.root / rel)
        with self.lock:
            self.update(work_id, **{f"path_{fmt}": rel, f"source_{fmt}": source}, **quality)
            self.refresh_status(work_id)
        return rel

    def refresh_status(self, work_id):
        r = self.rows[work_id]
        have = [f for f in QUALITY if S(r.get(f"path_{f}"))]
        r["formats"] = "|".join(have)
        r["best_format"] = have[0] if have else ""
        good = [f for f in have if f in ("jats", "tei", "pdf") or (f == "html" and S(r.get("html_kind")) == "fulltext")]
        if good:
            r["status"] = "ok"
            r["harvested_at"] = r.get("harvested_at") or now_iso()
        elif have:
            r["status"] = "partial"

    def verify(self, verbose: bool = True) -> int:
        """Drop manifest paths whose file is missing (e.g. Colab disconnected between a download and its copy
        to Drive). Lists the store folders once, so it is fast even for tens of thousands of files."""
        present = set()
        for fmt in FORMATS:
            base = self.root / "files" / fmt
            if base.is_dir():
                for sub in os.scandir(base):
                    if sub.is_dir():
                        present.update(f"files/{fmt}/{sub.name}/{e.name}" for e in os.scandir(sub.path))
        if self.stage and (self.stage / "files").is_dir():
            for p in (self.stage / "files").rglob("*"):
                if p.is_file():
                    present.add(str(p.relative_to(self.stage)))
        lost = 0
        with self.lock:
            for w, r in self.rows.items():
                changed = False
                for fmt in FORMATS:
                    rel = S(r.get(f"path_{fmt}"))
                    if rel and rel not in present:
                        r[f"path_{fmt}"], r[f"source_{fmt}"] = None, None
                        lost += 1
                        changed = True
                if changed:
                    r["status"] = "pending"
                    self.refresh_status(w)
        if verbose:
            print(f"  [verify] {len(present):,} files in the store" + (f" | {lost:,} lost files: their works go back "
                  "to 'pending'" if lost else " | every manifest entry has its file"))
        if lost:
            self.save()
        return lost

    # ------------------------------------------------------------------ sync + logs
    def log(self, **rec):
        with self.lock:
            self._log_buf.append(json.dumps(rec, ensure_ascii=False, default=str))

    def sync(self, workers: int = 8, verbose: bool = True):
        """Copy staged files to the store, flush the attempt log, save the manifest."""
        with self.lock:
            todo, self._pending = list(dict.fromkeys(self._pending)), []
            logs, self._log_buf = self._log_buf, []
        failed = []
        if todo and self.stage:
            def cp(rel):
                try:
                    _copy(self.stage / rel, self.root / rel)
                    (self.stage / rel).unlink(missing_ok=True)
                    return None
                except Exception:
                    return rel
            with ThreadPoolExecutor(workers) as ex:
                failed = [r for r in ex.map(cp, todo) if r]
            with self.lock:
                self._pending.extend(failed)
        if logs:
            lp = (self.stage or self.root) / f"attempts_{self.run_id}.jsonl"
            with open(lp, "a", encoding="utf-8") as fh:
                fh.write("\n".join(logs) + "\n")
            if self.stage:
                _copy(lp, self.root / "logs" / lp.name)
        self.save()
        if verbose and (todo or failed):
            print(f"  [sync] {len(todo) - len(failed):,} files copied to the store"
                  + (f" | {len(failed)} will be retried" if failed else ""))

    def attempts(self) -> pd.DataFrame:
        rows = []
        for f in sorted((self.root / "logs").glob("attempts_*.jsonl")):
            with open(f, encoding="utf-8") as fh:
                rows.extend(json.loads(l) for l in fh if l.strip())
        return pd.DataFrame(rows)


def _copy(src: Path, dst: Path, tries: int = 4):
    dst.parent.mkdir(parents=True, exist_ok=True)
    for i in range(tries):
        try:
            shutil.copyfile(src, dst)
            return
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(1.5 * (i + 1))
