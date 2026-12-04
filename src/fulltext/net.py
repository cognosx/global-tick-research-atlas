"""
HTTP client for harvesting: thread-safe, polite, fast.

- one requests.Session per thread (connection reuse without sharing a session across threads)
- per-host limits: minimum interval between requests AND maximum parallel requests per host,
  so 16 workers never hit the same publisher 16 times at once
- retries with back-off on 429 / 5xx / timeouts, honouring Retry-After (capped)
- streamed downloads with a size cap; content sniffed from the bytes, not trusted from headers
- every response is a Resp with a short status word, so callers never parse exceptions
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field

import requests
import urllib3

from .util import host_of

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# requests per second and parallel requests, by host suffix (most specific wins)
HOST_LIMITS = {
    "": (1.0, 2),                                   # any publisher site: 1 req/s, 2 at a time
    "api.openalex.org": (8.0, 4),
    "eutils.ncbi.nlm.nih.gov": (2.5, 2),            # 3/s without key; set_ncbi_key() raises it
    "pmc.ncbi.nlm.nih.gov": (2.5, 2),
    "ebi.ac.uk": (8.0, 6),                          # Europe PMC
    "api.unpaywall.org": (8.0, 6),
    "api.crossref.org": (5.0, 4),
    "api.semanticscholar.org": (0.9, 1),            # shared pool without a key
    "api.biorxiv.org": (2.0, 2),
    "arxiv.org": (0.33, 1),                         # arXiv asks for 1 request / 3 s
    "export.arxiv.org": (0.33, 1),
    "api.core.ac.uk": (1.0, 1),
    "pmc-oa-opendata.s3.amazonaws.com": (10.0, 8),  # PMC cloud copy (Amazon S3)
    "doi.org": (8.0, 6),                            # the DOI resolver only redirects: it can take more
    "dx.doi.org": (8.0, 6),
}


def set_rate(host_suffix: str, per_second: float, parallel: int):
    HOST_LIMITS[host_suffix] = (per_second, parallel)
    _LIMITERS.pop(host_suffix, None)


def set_ncbi_key(has_key: bool):
    r = (9.0, 3) if has_key else (2.5, 2)
    for h in ("eutils.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov"):
        set_rate(h, *r)


class _Limiter:
    def __init__(self, per_second: float, parallel: int):
        self.gap = 1.0 / max(per_second, 1e-6)
        self.sem = threading.Semaphore(parallel)
        self.lock = threading.Lock()
        self.next_t = 0.0

    def __enter__(self):
        self.sem.acquire()
        with self.lock:
            t = time.monotonic()
            wait = max(0.0, self.next_t - t)
            self.next_t = max(t, self.next_t) + self.gap
        if wait:
            time.sleep(wait)
        return self

    def __exit__(self, *a):
        self.sem.release()


_LIMITERS: dict[str, _Limiter] = {}
_LIM_LOCK = threading.Lock()


def _limiter(host: str) -> _Limiter:
    suffix = max((s for s in HOST_LIMITS if s == "" or host == s or host.endswith("." + s)), key=len)
    key = suffix or host            # generic sites: one limiter per host, not one for all of them
    with _LIM_LOCK:
        if key not in _LIMITERS:
            _LIMITERS[key] = _Limiter(*HOST_LIMITS[suffix])
        return _LIMITERS[key]


@dataclass
class Resp:
    status: str                     # ok | notfound | denied | ratelimited | toolarge | timeout | error
    code: int = 0
    url: str = ""                   # final URL after redirects
    content: bytes = b""
    ctype: str = ""
    kind: str = ""                  # sniffed: pdf | jats | tei | xml | html | json | text | other
    ms: int = 0
    note: str = ""
    headers: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.status == "ok"

    def text(self) -> str:
        return self.content.decode("utf-8", "replace")

    def json(self):
        import json
        return json.loads(self.content)


def sniff(content: bytes, ctype: str = "") -> str:
    head = content[:4096].lstrip()
    low = head.lower()
    if head.startswith(b"%PDF") or b"%PDF-" in content[:1024]:
        return "pdf"
    if low.startswith((b"{", b"[")) and "json" in ctype:
        return "json"
    if b"<tei" in low or b"tei-c.org/ns" in low:
        return "tei"
    if (b"<article" in low or b"<pmc-articleset" in low or b"jats" in low) and b"<html" not in low:
        return "jats"
    if b"<html" in low or b"<!doctype html" in low or "html" in ctype:
        return "html"
    if low.startswith(b"<?xml") or "xml" in ctype:
        return "xml"
    if low.startswith((b"{", b"[")):
        return "json"
    if "text/plain" in ctype:
        return "text"
    return "other"


class Client:
    def __init__(self, mailto: str, user_agent: str = "sos-fulltext/1.0", timeout: float = 30,
                 max_bytes: int = 40_000_000, tries: int = 3, allow_insecure: bool = True):
        self.mailto, self.timeout, self.max_bytes, self.tries = mailto, timeout, max_bytes, tries
        self.allow_insecure = allow_insecure
        self.ua = f"{user_agent} (mailto:{mailto})"
        self._tl = threading.local()

    def _sess(self) -> requests.Session:
        s = getattr(self._tl, "s", None)
        if s is None:
            s = requests.Session()
            s.headers.update({"User-Agent": self.ua, "Accept-Language": "en;q=0.9,*;q=0.5",
                              "Accept": "text/html,application/xhtml+xml,application/xml,application/pdf;q=0.9,*/*;q=0.8"})
            ad = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=0)
            s.mount("http://", ad)
            s.mount("https://", ad)
            self._tl.s = s
        return s

    def request(self, method: str, url: str, params=None, data=None, json_body=None, headers=None,
                timeout: float | None = None, max_bytes: int | None = None, tries: int | None = None,
                allow_redirects: bool = True) -> Resp:
        host = host_of(url)
        cap = max_bytes or self.max_bytes
        tries = tries or self.tries
        verify = True
        t0 = time.monotonic()
        last = Resp("error", url=url)
        for attempt in range(tries):
            try:
                with _limiter(host):
                    r = self._sess().request(method, url, params=params, data=data, json=json_body,
                                             headers=headers, timeout=(10, timeout or self.timeout),
                                             allow_redirects=allow_redirects, stream=True, verify=verify)
                code = r.status_code
                if not allow_redirects and code in (301, 302, 303, 307, 308):
                    loc = r.headers.get("Location", "")
                    r.close()
                    return Resp("redirect", code, requests.compat.urljoin(url, loc), ms=int((time.monotonic() - t0) * 1000))
                if code == 200:
                    buf, size = [], 0
                    for chunk in r.iter_content(65536):
                        buf.append(chunk)
                        size += len(chunk)
                        if size > cap:
                            r.close()
                            return Resp("toolarge", code, r.url, b"", ms=int((time.monotonic() - t0) * 1000))
                    body = b"".join(buf)
                    ct = (r.headers.get("content-type") or "").lower()
                    return Resp("ok", code, r.url, body, ct, sniff(body, ct),
                                int((time.monotonic() - t0) * 1000), headers=dict(r.headers))
                r.close()
                if code in (404, 410):
                    return Resp("notfound", code, r.url, ms=int((time.monotonic() - t0) * 1000))
                if code in (401, 402, 403, 451):
                    return Resp("denied", code, r.url, ms=int((time.monotonic() - t0) * 1000))
                if code == 429 or code >= 500:
                    ra = r.headers.get("Retry-After", "")
                    wait = float(ra) if re.fullmatch(r"\d+(\.\d+)?", ra or "") else 2 ** attempt * 2
                    last = Resp("ratelimited" if code == 429 else "error", code, r.url)
                    time.sleep(min(wait, 60))
                    continue
                return Resp("error", code, r.url, ms=int((time.monotonic() - t0) * 1000))
            except requests.exceptions.SSLError as e:
                if self.allow_insecure and verify:
                    verify = False
                    continue
                last = Resp("error", 0, url, note=f"ssl: {str(e)[:80]}")
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                last = Resp("timeout" if isinstance(e, requests.exceptions.Timeout) else "error", 0, url,
                            note=type(e).__name__)
                time.sleep(1.5 * (attempt + 1))
            except requests.exceptions.RequestException as e:
                return Resp("error", 0, url, note=str(e)[:100])
        last.ms = int((time.monotonic() - t0) * 1000)
        return last

    def get(self, url, params=None, **kw) -> Resp:
        return self.request("GET", url, params=params, **kw)

    def post(self, url, data=None, json_body=None, params=None, **kw) -> Resp:
        return self.request("POST", url, params=params, data=data, json_body=json_body, **kw)
