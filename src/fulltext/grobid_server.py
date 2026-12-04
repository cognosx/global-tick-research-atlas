"""GROBID for the section parser: your own server first, else one started inside Colab.

    url = connect(KEYS)            "auto": your GROBID_URL secret if it answers (a sleeping Hugging Face Space
                                   is woken: up to 2 min; HF_TOKEN is sent for private Spaces), else start_local()
    start_local()                  Java 17+ (Colab ships Java 11, too old for GROBID 0.8: the build then fails in
                                   seconds) + GROBID release + ./gradlew run, port 8070; first time 10-15 min
    headers(token)                 Authorization header for private Spaces (used by parse.tei.grobid_pdf)
A GPU is not needed. About 1-3 s per PDF with 4 parallel requests.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path


def headers(token: str | None = None) -> dict:
    return {"Authorization": f"Bearer {token}"} if token else {}


def is_alive(url: str, token: str | None = None, timeout: int = 20) -> bool:
    import requests
    if not url:
        return False
    try:
        r = requests.get(url.rstrip("/") + "/api/isalive", headers=headers(token), timeout=timeout)
        return r.ok and r.text.strip().lower().startswith("true")
    except Exception:
        return False


def find_server(url: str | None, token: str | None = None, wait_s: int = 120) -> str | None:
    if not url:
        return None
    url = url.strip().rstrip("/")
    if not url.startswith("http"):
        url = ("http://" if url.startswith(("localhost", "127.")) else "https://") + url
    local = "localhost" in url or "127.0.0.1" in url
    t0 = time.time()
    while True:
        if is_alive(url, token):
            print(f"[grobid] your server answers: {url}")
            return url
        if local or time.time() - t0 > wait_s:
            print(f"[grobid] {url} does not answer /api/isalive")
            return None
        print("[grobid] not answering yet (a sleeping Hugging Face Space takes 1-2 min to wake)...")
        time.sleep(15)


def _java_major(java: str = "java") -> int:
    r = subprocess.run(f"{java} -version 2>&1", shell=True, capture_output=True, text=True)
    m = re.search(r'version "(\d+)(?:\.(\d+))?', r.stdout)
    if not m:
        return 0
    major = int(m.group(1))
    return int(m.group(2) or 0) if major == 1 else major


def _java17_home() -> str | None:
    """A JDK >= 17 home, installing OpenJDK 17 when only an older Java exists (Colab: Java 11)."""
    cands = sorted(Path("/usr/lib/jvm").glob("java-*-openjdk-*")) if Path("/usr/lib/jvm").exists() else []
    for c in reversed(cands):
        if _java_major(str(c / "bin" / "java")) >= 17:
            return str(c)
    print("[grobid] installing Java 17 (2-3 min; Colab's Java 11 is too old for GROBID 0.8)...")
    r = subprocess.run("apt-get -qq update && apt-get -qq install -y openjdk-17-jdk-headless", shell=True,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-600:])
        return None
    for c in sorted(Path("/usr/lib/jvm").glob("java-17-openjdk-*")):
        return str(c)
    return None


def _log_summary(log: Path) -> str:
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    i = next((k for k, l in enumerate(lines) if "What went wrong" in l), None)
    part = lines[i:i + 12] if i is not None else [l for l in lines if re.search(r"error|exception|FAIL", l, re.I)][-12:]
    return "\n".join(part or lines[-15:])


def start_local(home: str = "/content/grobid", version: str = "0.8.2", port: int = 8070, wait_min: int = 25):
    url = f"http://localhost:{port}"
    if is_alive(url):
        print("[grobid] already running:", url)
        return url
    jhome = _java17_home()
    if not jhome:
        return None
    src = Path(home) / f"grobid-{version}"
    if not src.exists():
        Path(home).mkdir(parents=True, exist_ok=True)
        print(f"[grobid] downloading GROBID {version}...")
        subprocess.run(f"cd {home} && wget -q https://github.com/grobidOrg/grobid/archive/refs/tags/{version}.zip "
                       f"-O g.zip && unzip -q -o g.zip && rm g.zip", shell=True)
        if not src.exists():
            print("[grobid] download failed")
            return None
    log = Path(home) / "grobid.log"
    env = dict(os.environ, JAVA_HOME=jhome, PATH=f"{jhome}/bin:" + os.environ.get("PATH", ""))
    print(f"[grobid] building and starting with Java {_java_major(jhome + '/bin/java')} "
          f"(first time 10-15 min); log: {log}")
    subprocess.Popen(f"cd {src} && nohup ./gradlew run --no-daemon -Dorg.gradle.java.home={jhome} > {log} 2>&1 &",
                     shell=True, env=env)
    t0 = time.time()
    while time.time() - t0 < wait_min * 60:
        if is_alive(url):
            print(f"[grobid] ready after {(time.time() - t0) / 60:.1f} min: {url}")
            return url
        if log.exists() and "BUILD FAILED" in log.read_text(errors="replace"):
            print("[grobid] build failed:\n" + _log_summary(log))
            return None
        time.sleep(20)
    print("[grobid] not ready in time:\n" + _log_summary(log))
    return None


def connect(keys: dict, mode: str = "auto") -> tuple[str | None, str | None]:
    """(url, token). mode: auto | secret | local | off."""
    token = keys.get("HF_TOKEN")
    if mode in ("auto", "secret"):
        url = find_server(keys.get("GROBID_URL"), token)
        if url or mode == "secret":
            return url, token
    if mode in ("auto", "local"):
        return start_local(), None
    return None, None
