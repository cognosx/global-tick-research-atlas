"""
The harvest orchestrator.

    h = Harvester(store, client, keys, mailto, mode="balanced", workers=16)
    h.run(max_minutes=300)

Order of work (cheapest and best first):
    0. inbox      files you dropped by hand
    1. JATS lane  PMC efetch in batches of 100, Europe PMC, the PMC cloud copy (s3://pmc-oa-opendata, XML or
                  PDF), bioRxiv / medRxiv (API file, else the official .meca archive with AWS keys), preprints
                  whose text Europe PMC holds, PLOS / Pensoft XML                       (APIs, very fast)
    2. web lane   ranked candidates per work, in parallel; per-host rate limits; stops at the first
                  valid PDF (or HTML full text in "fast" mode)

Modes (speed <-> coverage):
    fast       JATS lane + direct PDF links from OpenAlex / Unpaywall / S2; no landing pages;
               up to 4 candidates per work; 20 s timeout
    balanced   + landing pages and PDF discovery, rewrites for 12 publisher families; 8 candidates
    max        + Crossref links, CORE, doi.org landing; 14 candidates; retries works that failed before

Resume: a work already "ok" is skipped (or only upgraded to JATS when a PMCID appears). A work that
failed is retried when you run a higher mode, or after RETRY_AFTER_DAYS. Every attempt is logged.
A site that refuses (403 / bot challenge / timeouts) N times in a row without one success is skipped
for the rest of the run, so one blocking publisher cannot eat hours. Sites are counted by registrable domain
(all wiley.com journal subdomains together), and doi.org links are followed to the publisher first.
"""
from __future__ import annotations

import collections
import re
import shutil
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import pandas as pd

from . import sources as SRC
from . import validate as V
from .net import Client
from .resolve import candidates, load_cache
from .util import S, file_key, host_of, norm_doi, now_iso, site_of

MODES = {
    "fast": {"rank": 0, "max_cand": 4, "timeout": 20, "landing": False, "work_budget_s": 60},
    "balanced": {"rank": 1, "max_cand": 8, "timeout": 30, "landing": True, "work_budget_s": 150},
    "max": {"rank": 2, "max_cand": 14, "timeout": 45, "landing": True, "work_budget_s": 300},
}
QUALITY_KEYS = ("title_match", "identity", "pdf_pages", "pdf_chars", "pdf_scanned", "html_chars", "html_kind")


class Harvester:
    def __init__(self, store, client: Client, keys: dict | None = None, mailto: str = "", mode: str = "balanced",
                 workers: int = 16, retry_after_days: int = 14, block_after: int = 25, upgrade_to_jats: bool = True,
                 keep_html_with_pdf: bool = False, verbose: bool = True, meca=None):
        assert mode in MODES, f"mode must be one of {list(MODES)}"
        self.s, self.c, self.keys, self.mailto = store, client, keys or {}, mailto
        self.mode, self.cfg = mode, MODES[mode]
        self.workers, self.retry_after_days, self.block_after = workers, retry_after_days, block_after
        self.upgrade, self.keep_html, self.verbose = upgrade_to_jats, keep_html_with_pdf, verbose
        self.meca = meca                       # fulltext.rxiv_meca.Meca (AWS keys) for bioRxiv / medRxiv archives
        self.c.timeout = self.cfg["timeout"]
        self.cache = load_cache(store)
        self.host_fail = collections.Counter()
        self.host_ok = collections.Counter()
        self.blocked: set[str] = set()
        self.lock = threading.Lock()
        self.stats = collections.Counter()

    # ------------------------------------------------------------------ selection
    def _due(self, r: dict) -> bool:
        st = S(r.get("status")) or "pending"
        if st == "ok":
            return False
        if st in ("pending", "partial"):
            return True
        last_rank = MODES.get(S(r.get("last_mode")), {"rank": -1})["rank"]
        if self.cfg["rank"] > last_rank:
            return True
        try:
            age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(S(r.get("last_try")))).days
        except Exception:
            return True
        return age >= self.retry_after_days

    def select(self, work_ids=None) -> list[str]:
        ids = list(work_ids) if work_ids is not None else list(self.s.rows)
        out = []
        for w in ids:
            r = self.s.get(w)
            if not r:
                continue
            if self._due(r):
                out.append(w)
            elif self.upgrade and not self.s.has(w, "jats") and (
                    (S(r.get("pmcid")) and ("pmc_jats" not in S(r.get("tried")) or
                                            "pmc_cloud" not in S(r.get("tried")))) or
                    (re.match(r"10\.(1371/journal|3897/)", S(r.get("doi"))) and "publisher_jats" not in S(r.get("tried")))):
                out.append(w)
        return out

    # ------------------------------------------------------------------ helpers
    def _log(self, w, cand_source, url, resp, verdict="", kind=""):
        self.s.log(run=self.s.run_id, t=now_iso(), work_id=w, source=cand_source, host=host_of(url) or cand_source,
                   status=resp.status if resp else "", code=resp.code if resp else 0, kind=kind or (resp.kind if resp else ""),
                   verdict=verdict, ms=resp.ms if resp else 0, note=resp.note if resp else "",
                   url=S(url)[:300])

    def _host_result(self, host, good: bool, refused: bool):
        with self.lock:
            if good:
                self.host_ok[host] += 1
                self.host_fail[host] = 0
            elif refused:
                self.host_fail[host] += 1
                if self.host_fail[host] >= self.block_after and self.host_ok[host] == 0 and host not in self.blocked:
                    self.blocked.add(host)
                    if self.verbose:
                        print(f"  [skip] {host}: refused {self.host_fail[host]} times in a row, skipped for this run")

    def _accept(self, w, kind, content, source) -> tuple[bool, str]:
        r = self.s.get(w)
        v = V.check(kind, content, S(r.get("title")), S(r.get("doi")))
        if not v["ok"]:
            if kind == "html" and v.get("html_kind") and not self.s.has(w, "html") and not self.s.has(w, "pdf"):
                self.s.update(w, html_kind=v.get("html_kind"), html_chars=v.get("html_chars"))
            return False, v["reason"]
        q = {k: v[k] for k in QUALITY_KEYS if k in v and v[k] is not None}
        if kind == "pdf" and S(r.get("html_kind")) and not self.keep_html:
            q.pop("html_kind", None)
        self.s.put(w, kind, content, source, **q)
        with self.lock:
            self.stats[f"got_{kind}"] += 1
        return True, "ok"

    # ------------------------------------------------------------------ lane 0: inbox
    def import_inbox(self) -> int:
        inbox = self.s.root / "inbox"
        done = inbox / "_imported"
        by_key = {file_key(w): w for w in self.s.rows}
        by_doi = {norm_doi(r.get("doi")).replace("/", "_"): w for w, r in self.s.rows.items() if S(r.get("doi"))}
        n = 0
        for f in sorted(p for p in inbox.iterdir() if p.is_file()):
            stem = f.name.split(".")[0] if not f.name.lower().startswith("10.") else f.name.rsplit(".", 1)[0]
            w = by_key.get(stem) or by_doi.get(stem.lower())
            if not w:
                continue
            content = f.read_bytes()
            from .net import sniff
            kind = sniff(content)
            kind = "jats" if kind == "xml" else kind
            ok, why = self._accept(w, kind, content, "manual") if kind in ("pdf", "jats", "html") else (False, kind)
            if ok:
                done.mkdir(exist_ok=True)
                shutil.move(str(f), str(done / f.name))
                n += 1
            elif self.verbose:
                print(f"  [inbox] {f.name}: not accepted ({why})")
        if self.verbose and n:
            print(f"  inbox: {n} files imported")
        return n

    # ------------------------------------------------------------------ lane 1: JATS
    def jats_lane(self, ids: list[str]):
        need = [w for w in ids if S(self.s.get(w).get("pmcid")) and not self.s.has(w, "jats")]
        t0 = time.time()
        key = self.keys.get("NCBI_API_KEY", "")
        batches = [need[i:i + 100] for i in range(0, len(need), 100)]

        def do_batch(b):
            got, resp = SRC.pmc_batch(self.c, [self.s.get(w)["pmcid"] for w in b], key)
            for w in b:
                pmcid = self.s.get(w)["pmcid"]
                self.s.add_tried(w, "pmc_jats")
                content = got.get(pmcid)
                ok, why = self._accept(w, "jats", content, "pmc_efetch") if content else (False, "pmc_not_returned")
                self._log(w, "pmc_jats", "eutils.ncbi.nlm.nih.gov", resp, why, "jats")

        with ThreadPoolExecutor(3) as ex:
            list(ex.map(do_batch, batches))
        n1 = sum(self.s.has(w, "jats") for w in need)
        # Europe PMC only where it may hold the text: its search said open access, or we do not know
        rest = [w for w in need if not self.s.has(w, "jats") and
                (((self.cache.get(w) or {}).get("epmc")) or {}).get("is_oa", True) is not False]

        def do_epmc(w):
            docs, resp = SRC.epmc_jats(self.c, self.s.get(w)["pmcid"])
            self.s.add_tried(w, "epmc_jats")
            why = "not_found"
            for kind, content, note in docs:
                ok, why = self._accept(w, kind, content, "epmc_fulltextxml")
            self._log(w, "epmc_jats", "ebi.ac.uk", resp, why, "jats")

        with ThreadPoolExecutor(min(self.workers, 8)) as ex:
            list(ex.map(do_epmc, rest))
        n2 = sum(self.s.has(w, "jats") for w in rest)
        cloud = [w for w in need if not self.s.has(w, "jats") and "pmc_cloud" not in S(self.s.get(w).get("tried"))]

        def do_cloud(w):
            docs, resp = SRC.pmc_cloud(self.c, self.s.get(w)["pmcid"])
            self.s.add_tried(w, "pmc_cloud")
            why = resp.status if not docs else ""
            for kind, content, note in docs:
                if kind == "pdf" and self.s.has(w, "jats"):
                    continue
                if self.s.has(w, kind):
                    continue
                ok, why = self._accept(w, kind, content, note)
            self._log(w, "pmc_cloud", "pmc-oa-opendata.s3.amazonaws.com", resp, why, "jats")

        with ThreadPoolExecutor(min(self.workers, 8)) as ex:
            list(ex.map(do_cloud, cloud))
        n6 = sum(self.s.has(w, "jats") or self.s.has(w, "pdf") for w in cloud)
        pre = [(w, c["url"], c.get("version") or "") for w in ids if not self.s.has(w, "jats")
               for c in candidates(self.s.get(w), self.cache.get(w) or {}, self.mode) if c["source"] == "biorxiv_jats"]

        def do_bx(item):
            w, doi, version = item
            if self.s.has(w, "jats"):
                return
            docs, resp = SRC.biorxiv_jats(self.c, doi, self.meca)
            self.s.add_tried(w, "biorxiv_jats")
            why = "not_found"
            for kind, content, note in docs:
                if self.s.has(w, kind) or (kind == "pdf" and self.s.has(w, "jats")):
                    continue
                ok, why = self._accept(w, kind, content, f"{note}_{kind}" + (":preprint" if version == "preprint" else ""))
                if ok and version:
                    self.s.update(w, version=version)
            self._log(w, "biorxiv_jats", "api.biorxiv.org", resp, why, "jats")

        with ThreadPoolExecutor(2) as ex:
            list(ex.map(do_bx, pre))
        n3 = len({w for w, _, _ in pre if self.s.has(w, "jats")})
        ppr = [(w, c) for w in ids if not self.s.has(w, "jats")
               for c in candidates(self.s.get(w), self.cache.get(w) or {}, self.mode) if c["source"] == "epmc_ppr_jats"]

        def do_ppr(wc):
            w, c = wc
            if self.s.has(w, "jats"):
                return
            docs, resp = SRC.epmc_fulltext(self.c, c["url"])
            self.s.add_tried(w, "epmc_ppr_jats")
            why = "not_found"
            for kind, content, note in docs:
                ok, why = self._accept(w, kind, content, "epmc_preprint_xml")
                if ok:
                    self.s.update(w, version=c.get("version"))
            self._log(w, "epmc_ppr_jats", "ebi.ac.uk", resp, why, "jats")

        with ThreadPoolExecutor(4) as ex:
            list(ex.map(do_ppr, ppr))
        n5 = len({w for w, _ in ppr if self.s.has(w, "jats")})
        pub = [(w, c) for w in ids if not self.s.has(w, "jats")
               for c in candidates(self.s.get(w), self.cache.get(w) or {}, self.mode) if c["source"] == "publisher_jats"]

        def do_pub(wc):
            w, c = wc
            docs, resp = SRC.web(self.c, c["url"], "jats")
            self.s.add_tried(w, "publisher_jats")
            why = resp.status if not docs else "not_jats"
            for kind, content, note in docs:
                if kind == "jats":
                    ok, why = self._accept(w, kind, content, f"publisher_jats:{host_of(c['url'])}")
            self._log(w, "publisher_jats", c["url"], resp, why, "jats")

        with ThreadPoolExecutor(4) as ex:
            list(ex.map(do_pub, pub))
        n4 = sum(self.s.has(w, "jats") for w, _ in pub)
        self.s.sync(verbose=False)
        if self.verbose:
            print(f"  JATS lane: PMC {n1:,} + Europe PMC {n2:,} + PMC cloud {n6:,} + bioRxiv {n3:,} "
                  f"+ preprints in Europe PMC {n5:,} "
                  f"+ publishers {n4:,} of {len(need) + len(pre) + len(ppr) + len(pub):,} tried "
                  f"| {(time.time() - t0) / 60:.1f} min")

    # ------------------------------------------------------------------ lane 2: web
    def _one(self, w: str) -> str:
        r = self.s.get(w)
        cands = [c for c in candidates(r, self.cache.get(w) or {}, self.mode) if c["kind"] != "jats"]
        if not self.cfg["landing"]:
            cands = [c for c in cands if c["kind"] != "landing"]
        if self.s.has(w, "pdf"):
            return "has_pdf"
        if not cands:
            return "no_candidate"
        reasons = []
        t_end = time.time() + self.cfg["work_budget_s"]
        for c in cands[: self.cfg["max_cand"]]:
            if time.time() > t_end:
                reasons.append("time_budget")
                break
            url = c["url"]
            if host_of(url) in ("doi.org", "dx.doi.org"):
                url = SRC.follow_doi(self.c, url)           # the publisher behind the DOI, before downloading
            host = host_of(url) or ("zenodo.org" if c["kind"] == "zenodo" else "")
            if site_of(host) in self.blocked:
                reasons.append("host_skipped")
                continue
            docs, resp = (SRC.zenodo(self.c, url) if c["kind"] == "zenodo" else SRC.web(self.c, url, c["kind"]))
            refused = resp.status in ("denied", "timeout", "ratelimited")
            got_pdf = False
            if not docs:
                self._log(w, c["source"], url, resp, resp.status)
                reasons.append(resp.status)
            for kind, content, note in docs:
                if kind == "html" and (self.s.has(w, "html") or self.s.has(w, "pdf")):
                    continue
                ok, why = self._accept(w, kind, content, f"{c['source']}:{host}")
                self._log(w, c["source"], url, resp, why, kind)
                if ok and kind == "pdf":
                    got_pdf = True
                    self.s.update(w, license=c.get("license") or self.s.get(w).get("license"),
                                  version=c.get("version") or self.s.get(w).get("version"))
                if not ok:
                    reasons.append(why)
                    refused = refused or why in ("bot_challenge", "paywall")
            self._host_result(site_of(host), got_pdf, refused)
            self.s.add_tried(w, c["source"])
            if got_pdf:
                return "ok"
            if self.mode == "fast" and self.s.has(w, "html"):
                return "ok"
        return "ok" if self.s.has(w, "html") and S(self.s.get(w).get("html_kind")) == "fulltext" else (
            _main_reason(reasons))

    def web_lane(self, ids: list[str], max_minutes: float | None, sync_every_s: int):
        todo = [w for w in ids if not self.s.has(w, "pdf") and not self.s.has(w, "jats")]
        if not todo:
            return
        t0 = time.time()
        last_sync, last_print, done = t0, t0, 0
        deadline = t0 + max_minutes * 60 if max_minutes else None
        it = iter(todo)
        with ThreadPoolExecutor(self.workers) as ex:
            running = {}
            while True:
                while len(running) < self.workers * 2 and (deadline is None or time.time() < deadline):
                    w = next(it, None)
                    if w is None:
                        break
                    running[ex.submit(self._one, w)] = w
                if not running:
                    break
                fin, _ = wait(running, timeout=30, return_when=FIRST_COMPLETED)
                for f in fin:
                    w = running.pop(f)
                    try:
                        res = f.result()
                    except Exception as e:
                        res = f"error:{type(e).__name__}"
                    self._finish(w, res)
                    done += 1
                now = time.time()
                if now - last_sync > sync_every_s:
                    self.s.sync(verbose=False)
                    last_sync = now
                if self.verbose and now - last_print > 60:
                    rate = done / max((now - t0) / 60, 1e-6)
                    eta = (len(todo) - done) / max(rate, 1e-6)
                    print(f"  web lane {done:,}/{len(todo):,} | pdf {self.stats['got_pdf']:,} html {self.stats['got_html']:,}"
                          f" | {rate:.0f} works/min | ETA {eta:.0f} min")
                    last_print = now
            if deadline and time.time() >= deadline and self.verbose:
                print(f"  time budget reached: {len(todo) - done:,} works left for the next run")
        self.s.sync(verbose=False)

    def _finish(self, w, res: str):
        r = self.s.get(w)
        self.s.refresh_status(w) if any(S(r.get(f"path_{f}")) for f in ("jats", "pdf", "html", "tei")) else None
        if S(self.s.get(w).get("status")) != "ok":
            has_pmc = bool(S(r.get("pmcid")))
            st = ("partial" if any(S(r.get(f"path_{f}")) for f in ("html", "legacy_sections")) else
                  "no_oa" if res == "no_candidate" and not has_pmc else "failed")
            self.s.update(w, status=st, fail_reason=res if res not in ("ok", "has_pdf") else "")
        else:
            self.s.update(w, fail_reason="")
        self.s.update(w, n_runs=int(pd.to_numeric(r.get("n_runs"), errors="coerce") or 0) + 1,
                      last_try=now_iso(), last_mode=self.mode)

    # ------------------------------------------------------------------ run
    def run(self, work_ids=None, max_minutes: float | None = None, sync_every_s: int = 300) -> pd.DataFrame:
        t0 = time.time()
        self.import_inbox()
        ids = self.select(work_ids)
        if self.verbose:
            print(f"  {len(ids):,} works to try in mode '{self.mode}' ({self.workers} workers)")
        self.jats_lane(ids)
        left = None if max_minutes is None else max(1.0, max_minutes - (time.time() - t0) / 60)
        self.web_lane(ids, left, sync_every_s)
        for w in ids:                                   # works fully handled by the JATS lane
            if S(self.s.get(w).get("last_try")) < pd.Timestamp(t0, unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"):
                if self.s.has(w, "jats") or self.s.has(w, "pdf"):
                    self._finish(w, "ok")
        self.s.sync()
        df = self.s.frame()
        if self.verbose:
            sub = df[df.work_id.isin(ids)]
            print(f"  done in {(time.time() - t0) / 60:.1f} min | this run: " +
                  ", ".join(f"{k} {v:,}" for k, v in sub.status.value_counts().items()))
        return df


def _main_reason(reasons: list[str]) -> str:
    """The most telling failure cause for a work (for the coverage notebook)."""
    if not reasons:
        return "no_candidate"
    order = ["wrong_doc", "paywall", "bot_challenge", "denied", "abstract_page", "pdf_unreadable",
             "pdf_one_page_stub", "notfound", "timeout", "ratelimited", "toolarge", "host_skipped", "time_budget",
             "error"]
    for o in order:
        if o in reasons:
            return o
    return reasons[-1]
