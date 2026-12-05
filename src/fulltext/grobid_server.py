"""GROBID for the section parser: your own server first, else one started inside Colab.

    url = connect(KEYS)            "auto": your GROBID_URL secret if it answers (a sleeping Hugging Face Space
                                   is woken: up to 2 min; HF_TOKEN is sent for private Spaces), else start_local()
    start_local()                  latest GROBID release (0.9+: Gradle 9, runs on Colab's Java 21) + ./gradlew run,
                                   port 8070; first time 10-15 min. GROBID 0.8.x needs Java 17 (Gradle 7.2 fails on 21)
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


def latest_version(default: str = "0.9.1") -> str:
    """Latest GROBID release tag (GitHub API, else git tags, else default). Since 0.9 GROBID builds with
    Gradle 9, which runs on Colab's Java 21; 0.8.x (Gradle 7.2) needs Java 17 exactly."""
    import requests
    try:
        t = requests.get("https://api.github.com/repos/grobidOrg/grobid/releases/latest", timeout=20).json()["tag_name"]
        if re.fullmatch(r"\d+\.\d+\.\d+", t):
            return t
    except Exception:
        pass
    r = subprocess.run("git ls-remote --tags https://github.com/grobidOrg/grobid.git", shell=True,
                       capture_output=True, text=True)
    tags = re.findall(r"refs/tags/(\d+\.\d+\.\d+)$", r.stdout, re.M)
    return max(tags, key=lambda v: tuple(map(int, v.split(".")))) if tags else default


def _jdk_home(major: int) -> str | None:
    """Home of an installed JDK of that major version, installing OpenJDK <major> if needed."""
    def find():
        for c in sorted(Path("/usr/lib/jvm").glob("java-*")) if Path("/usr/lib/jvm").exists() else []:
            if (c / "bin" / "java").exists() and _java_major(str(c / "bin" / "java")) == major:
                return str(c)
        return None
    home = find()
    if home:
        return home
    print(f"[grobid] installing Java {major} (2-3 min)...")
    r = subprocess.run(f"apt-get -qq update && apt-get -qq install -y openjdk-{major}-jdk-headless", shell=True,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-600:])
    return find()


def _log_summary(log: Path) -> str:
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    i = next((k for k, l in enumerate(lines) if "What went wrong" in l), None)
    part = lines[i:i + 12] if i is not None else [l for l in lines if re.search(r"error|exception|FAIL", l, re.I)][-12:]
    return "\n".join(part or lines[-15:])


def _make_executable(src: Path):
    """gradlew and GROBID's native PDF reader must be executable (lost when a zip is unpacked by Python)."""
    for p in [src / "gradlew", *(src / "grobid-home" / "pdfalto").glob("*/pdfalto*")]:
        if p.exists() and not p.name.endswith(("xpdfrc", ".exe")):
            p.chmod(p.stat().st_mode | 0o111)


def start_local(home: str = "/content/grobid", version: str | None = None, port: int = 8070, wait_min: int = 30,
                retries: int = 4):
    """Build and run GROBID in Colab. version=None: the latest release (as notebook 02c did, which worked).
    Java: the system Java when it is 17+ and GROBID >= 0.9 (Gradle 9); Java 17 for GROBID 0.8.x (Gradle 7.2
    cannot run on Java 21: "Unsupported class file major version 65")."""
    url = f"http://localhost:{port}"
    for d in Path(home).glob("grobid-*"):                 # a server already running from an earlier unpack
        _make_executable(d)
    if is_alive(url):
        print("[grobid] already running:", url)
        return url
    version = version or latest_version()
    old = tuple(map(int, version.split(".")[:2])) < (0, 9)
    sys_major = _java_major()
    if old:
        jhome = _jdk_home(17)
    elif sys_major >= 17:
        jhome = None                                   # the system Java (Colab: 21) is fine
    else:
        jhome = _jdk_home(21) or _jdk_home(17)
    if old and not jhome:
        print("[grobid] Java 17 is needed for GROBID", version)
        return None
    src = Path(home) / f"grobid-{version}"
    if not src.exists():
        Path(home).mkdir(parents=True, exist_ok=True)
        print(f"[grobid] downloading GROBID {version}...")
        zurl = f"https://github.com/grobidOrg/grobid/archive/refs/tags/{version}.zip"
        z = Path(home) / "g.zip"
        subprocess.run(f"wget -q {zurl} -O {z}", shell=True)
        try:
            if not z.exists() or z.stat().st_size < 1_000_000:      # wget missing or blocked: Python download
                import requests
                with requests.get(zurl, stream=True, timeout=120) as r:
                    r.raise_for_status()
                    with open(z, "wb") as fh:
                        for ch in r.iter_content(1 << 20):
                            fh.write(ch)
            # `unzip` keeps the executable bits; Python's zipfile drops them, and GROBID then answers HTTP 500 to
            # every PDF because it cannot run its PDF reader (grobid-home/pdfalto/lin-64/pdfalto)
            if subprocess.run(f"unzip -q -o {z} -d {home}", shell=True).returncode != 0:
                import zipfile
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(home)
        except Exception:                                            # archive blocked: shallow git clone
            subprocess.run(f"git clone -q --depth 1 --branch {version} https://github.com/grobidOrg/grobid.git {src}",
                           shell=True)
        z.unlink(missing_ok=True)
        subprocess.run(f"chmod +x {src}/gradlew", shell=True)
        if not src.exists():
            print("[grobid] download failed")
            return None
    _make_executable(src)
    log = Path(home) / "grobid.log"
    env = dict(os.environ)
    extra = ""
    if jhome:
        env.update(JAVA_HOME=jhome, PATH=f"{jhome}/bin:" + os.environ.get("PATH", ""))
        extra = f" -Dorg.gradle.java.home={jhome}"
    java_used = _java_major(f"{jhome}/bin/java") if jhome else sys_major
    print(f"[grobid] building GROBID {version} with Java {java_used} and starting it (first time 10-15 min); log: {log}")
    t0 = time.time()
    for attempt in range(1, retries + 1):
        subprocess.Popen(f"cd {src} && nohup ./gradlew run --no-daemon{extra} > {log} 2>&1 &", shell=True, env=env)
        while time.time() - t0 < wait_min * 60:
            time.sleep(20)
            if is_alive(url):
                print(f"[grobid] ready after {(time.time() - t0) / 60:.1f} min: {url}")
                return url
            txt = log.read_text(errors="replace") if log.exists() else ""
            if "BUILD FAILED" in txt or "FAILURE:" in txt:
                break
        else:
            print("[grobid] not ready in time:\n" + _log_summary(log))
            return None
        throttled = re.search(r"status code (429|5\d\d)|Could not GET|Read timed out|Connection reset", txt)
        if throttled and attempt < retries:
            # Maven Central throttles busy shared IPs (Colab too): what was downloaded stays in ~/.gradle,
            # so each retry needs fewer requests
            print(f"[grobid] library download throttled ({throttled.group(0)}): retry {attempt + 1}/{retries} in 60 s")
            time.sleep(60)
            continue
        print("[grobid] build failed:\n" + _log_summary(log))
        return None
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
