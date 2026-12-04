"""Start GROBID inside Colab (no Docker there) or check a remote server.

    url = start_local()            Java + GROBID release + ./gradlew run, port 8070 (first time 10-15 min)
    is_alive(url)                  /api/isalive answers "true"
A GPU is not needed. Parsing speed is about 1-3 s per PDF with 4 parallel requests on a Colab CPU.
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path


def is_alive(url: str, timeout: int = 15) -> bool:
    import requests
    if not url:
        return False
    try:
        r = requests.get(url.rstrip("/") + "/api/isalive", timeout=timeout)
        return r.ok and r.text.strip().lower().startswith("true")
    except Exception:
        return False


def start_local(home: str = "/content/grobid", version: str = "0.8.2", port: int = 8070, wait_min: int = 25):
    url = f"http://localhost:{port}"
    if is_alive(url):
        print("[grobid] already running:", url)
        return url
    sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True)
    if sh("java -version").returncode != 0:
        print("[grobid] installing Java (2-3 min)...")
        r = sh("apt-get -qq update && (apt-get -qq install -y openjdk-21-jdk-headless || "
               "apt-get -qq install -y openjdk-17-jdk-headless)")
        if r.returncode != 0:
            print(r.stderr[-600:])
            return None
    src = Path(home) / f"grobid-{version}"
    if not src.exists():
        Path(home).mkdir(parents=True, exist_ok=True)
        print(f"[grobid] downloading GROBID {version}...")
        sh(f"cd {home} && wget -q https://github.com/grobidOrg/grobid/archive/refs/tags/{version}.zip -O g.zip "
           f"&& unzip -q g.zip && rm g.zip")
        if not src.exists():
            print("[grobid] download failed")
            return None
    log = Path(home) / "grobid.log"
    print(f"[grobid] building and starting (first time 10-15 min); log: {log}")
    subprocess.Popen(f"cd {src} && nohup ./gradlew run --no-daemon > {log} 2>&1 &", shell=True)
    t0 = time.time()
    while time.time() - t0 < wait_min * 60:
        if is_alive(url):
            print(f"[grobid] ready after {(time.time() - t0) / 60:.1f} min: {url}")
            return url
        time.sleep(20)
    print("[grobid] not ready; last log lines:\n" + "".join(open(log).readlines()[-15:]))
    return None
