"""
GROBID for abstracts: open-access PDF -> GROBID header extraction -> abstract.

1. A server
     find_server(url, hf_token)   your server (GROBID_URL secret) if /api/isalive answers "true"
     start_local(...)             otherwise install and run GROBID inside Colab (no Docker there):
                                  Java + the GROBID source release + `./gradlew run`, in the
                                  background, port 8070. First start takes ~10-15 min.
   The public demo (lfoppiano-grobid.hf.space) has quotas: use it only to try one PDF.

2. PDF links
     pdf_links_from_raw(raw_dir)  OpenAlex best_oa_location + every location's pdf_url (no network)
     unpaywall(dois)              url_for_pdf for DOIs that OpenAlex gave no PDF for

3. Extraction
     header_abstracts(...)        download each PDF (<= 25 MB, must start with %PDF), POST it to
                                  /api/processHeaderDocument with Accept: application/xml (TEI),
                                  parse title + abstract. Cached in lookups/ as "grobid_pdf".
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from . import lookups as L

TEI = {"t": "http://www.tei-c.org/ns/1.0"}
MAX_PDF_BYTES = 25_000_000


# --------------------------------------------------------------------------- server
def _headers(hf_token=None):
    return {"Authorization": f"Bearer {hf_token}"} if hf_token else {}


def is_alive(url: str, hf_token=None, timeout=20) -> bool:
    import requests
    if not url:
        return False
    try:
        r = requests.get(url.rstrip("/") + "/api/isalive", headers=_headers(hf_token), timeout=timeout)
        return r.ok and r.text.strip().lower().startswith("true")
    except Exception:
        return False


def find_server(url: str | None, hf_token=None, wait_s: int = 120) -> str | None:
    """Your server, waiting up to wait_s for a sleeping Hugging Face Space to wake up."""
    if not url:
        return None
    url = url.strip().rstrip("/")
    if not url.startswith("http"):
        url = ("http://" if url.startswith(("localhost", "127.")) else "https://") + url
    if "localhost" in url or "127.0.0.1" in url:
        # a local address means THIS machine (Colab), not your laptop: check once, no waiting
        if is_alive(url, hf_token):
            print(f"[grobid] server alive: {url}")
            return url
        print(f"[grobid] {url} is a local address and nothing runs here yet")
        return None
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if is_alive(url, hf_token):
            print(f"[grobid] server alive: {url}")
            return url
        print("[grobid] not answering yet (a sleeping Space takes 1-2 min to wake)...")
        time.sleep(15)
    print(f"[grobid] {url} did not answer /api/isalive")
    return None


def start_local(home: str = "/content/grobid", version: str | None = None, port: int = 8070,
                wait_min: int = 25) -> str | None:
    """Install and start GROBID in Colab. Returns the local URL, or None (log in home/grobid.log)."""
    import requests
    url = f"http://localhost:{port}"
    if is_alive(url):
        print("[grobid] local server already running")
        return url
    sh = lambda c: subprocess.run(c, shell=True, check=False, capture_output=True, text=True)
    # Java: GROBID moved to JDK 21; 17 still works for some releases
    if sh("java -version").returncode != 0 or "version \"1" in sh("java -version 2>&1").stdout:
        print("[grobid] installing Java (2-3 min)...")
        r = sh("apt-get -qq update && (apt-get -qq install -y openjdk-21-jdk-headless || apt-get -qq install -y openjdk-17-jdk-headless)")
        if r.returncode != 0:
            print(r.stderr[-800:])
            return None
    if not version:
        try:
            version = requests.get("https://api.github.com/repos/grobidOrg/grobid/releases/latest", timeout=30).json()["tag_name"]
        except Exception:
            version = "0.8.2"
    src = Path(home) / f"grobid-{version}"
    if not src.exists():
        print(f"[grobid] downloading GROBID {version}...")
        Path(home).mkdir(parents=True, exist_ok=True)
        r = sh(f"cd {home} && wget -q https://github.com/grobidOrg/grobid/archive/refs/tags/{version}.zip -O g.zip "
               f"&& unzip -q g.zip && rm g.zip")
        if r.returncode != 0 or not src.exists():
            cand = sorted(Path(home).glob("grobid-*"))
            if not cand:
                print("[grobid] download failed:", r.stderr[-500:])
                return None
            src = cand[-1]
    log = Path(home) / "grobid.log"
    print(f"[grobid] building and starting (first time 10-15 min); log: {log}")
    subprocess.Popen(f"cd {src} && nohup ./gradlew run --no-daemon > {log} 2>&1 &", shell=True)
    t0 = time.time()
    while time.time() - t0 < wait_min * 60:
        if is_alive(url):
            print(f"[grobid] local server ready after {(time.time() - t0) / 60:.1f} min: {url}")
            return url
        time.sleep(20)
    print(f"[grobid] not ready after {wait_min} min; last log lines:\n" + "".join(open(log).readlines()[-15:]))
    return None


# --------------------------------------------------------------------------- PDF links
def pdf_links_from_raw(raw_dir) -> pd.DataFrame:
    """oa_id -> list of PDF URLs from the harvest's raw OpenAlex JSON (best location first)."""
    rf = L.raw_fields(raw_dir, ("best_oa_location", "locations"))
    rows = []
    for r in rf.itertuples():
        urls = []
        best = r.best_oa_location if isinstance(r.best_oa_location, dict) else {}
        if best.get("pdf_url"):
            urls.append(best["pdf_url"])
        for loc in r.locations if isinstance(r.locations, list) else []:
            u = (loc or {}).get("pdf_url")
            if u and u not in urls:
                urls.append(u)
        if urls:
            rows.append({"oa_id": r.oa_id, "pdf_urls": urls[:4]})
    return pd.DataFrame(rows, columns=["oa_id", "pdf_urls"])


def _unpaywall(dois, email=L.EMAIL) -> pd.DataFrame:
    sess = L._session()
    rows = []
    for k, d in enumerate(dois):
        j = L._get_json(sess, f"https://api.unpaywall.org/v2/{d}", params={"email": email}, tries=3)
        if j is None:
            L._fail([d])
        if isinstance(j, dict):
            urls = []
            for loc in [j.get("best_oa_location")] + (j.get("oa_locations") or []):
                u = (loc or {}).get("url_for_pdf")
                if u and u not in urls:
                    urls.append(u)
            if urls:
                rows.append({"doi": d, "up_pdf_urls": "|".join(urls[:4])})
        time.sleep(0.11)
        if k % 500 == 0:
            print(f"  [unpaywall] {k + 1:,}/{len(dois):,} -> {len(rows):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["doi", "up_pdf_urls"])


def unpaywall(dois) -> pd.DataFrame:
    return L.cached("unpaywall", [L.norm_doi(d) for d in dois], _unpaywall, "doi")


# --------------------------------------------------------------------------- extraction
def parse_tei_header(xml_bytes: bytes) -> tuple[str, str]:
    root = ET.fromstring(xml_bytes)
    t = root.find(".//t:teiHeader//t:titleStmt/t:title", TEI)
    a = root.find(".//t:profileDesc/t:abstract", TEI)
    title = " ".join(" ".join(t.itertext()).split()) if t is not None else ""
    abstract = " ".join(" ".join(a.itertext()).split()) if a is not None else ""
    return title, abstract


def _one(sess, server, hf_token, oa_id, urls):
    """Header of the first PDF that works. A GROBID server error marks the record failed
    (retried next run); a PDF that cannot be downloaded is a normal 'not found'."""
    server_failed = False
    for u in urls:
        try:
            r = sess.get(u, timeout=60, stream=True, allow_redirects=True)
            if not r.ok:
                continue
            data = r.raw.read(MAX_PDF_BYTES + 1, decode_content=True)
            if len(data) > MAX_PDF_BYTES or not data[:1024].lstrip().startswith(b"%PDF"):
                continue
            for attempt in range(4):
                g = sess.post(server.rstrip("/") + "/api/processHeaderDocument",
                              files={"input": ("paper.pdf", data, "application/pdf")},
                              data={"consolidateHeader": "0"},
                              headers={"Accept": "application/xml", **_headers(hf_token)}, timeout=120)
                if g.status_code == 503:            # server busy: wait and retry
                    time.sleep(2 + 2 * attempt)
                    continue
                if g.ok and g.content.lstrip().startswith(b"<"):
                    title, abstract = parse_tei_header(g.content)
                    return {"oa_id": oa_id, "gp_title": title, "gp_abstract": abstract, "gp_pdf_url": u}
                if g.status_code >= 500 or g.status_code == 503:
                    server_failed = True
                break
        except Exception:
            continue
    if server_failed:
        L._fail([oa_id])
    return None


def header_abstracts(links: pd.DataFrame, server: str, hf_token=None, workers: int = 4,
                     max_records: int | None = None) -> pd.DataFrame:
    """links: oa_id, pdf_urls (list). Cached per oa_id (asked once, found or not)."""
    by_id = {r.oa_id: list(r.pdf_urls) for r in links.itertuples()}
    ids = list(by_id)[:max_records] if max_records else list(by_id)

    def fetch(keys):
        sess = L._session()
        rows = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_one, sess, server, hf_token, k, by_id[k]) for k in keys]
            for i, f in enumerate(as_completed(futs)):
                r = f.result()
                if r:
                    rows.append(r)
                if i % 200 == 0:
                    print(f"  [grobid] {i + 1:,}/{len(keys):,} PDFs -> {len(rows):,} headers", file=sys.stderr)
        return pd.DataFrame(rows, columns=["oa_id", "gp_title", "gp_abstract", "gp_pdf_url"])
    return L.cached("grobid_pdf", ids, fetch, "oa_id", save_every=500)
