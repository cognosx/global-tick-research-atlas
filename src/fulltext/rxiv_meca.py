"""
bioRxiv / medRxiv full text through their official text-and-data-mining archive (the route openRxiv asks
miners to use; the www.biorxiv.org / www.medrxiv.org pages sit behind a bot wall).

    s3://biorxiv-src-monthly   and   s3://medrxiv-src-monthly        (AWS, us-east-1, "requester pays")
      Current_Content/<Month>_<Year>/<hash>.meca     monthly deposits since 2019
      Back_Content/Batch_<nn>/<hash>.meca            older content (not indexed here: no date to find it)

A .meca file is a zip: manifest.xml, content/<name>.xml (JATS full text), content/<name>.pdf, figures.
There is no official DOI -> file lookup, so:
  1. the bioRxiv API gives the posting date of the DOI's version  -> month folder
  2. each .meca of that month is opened with two small ranged reads (zip directory, then the XML header),
     its DOI read, and the month's DOI -> file index cached in <store>/meca_index/<server>_<month>.parquet
  3. the matching .meca's XML (and PDF) are read with ranged reads; the whole zip is never downloaded

Costs (paid by your AWS account): about 2 requests and ~60 KB per .meca indexed (a month holds a few thousand),
i.e. a few US cents per month folder, once; then ~1 MB per paper. Needs AWS_ACCESS_KEY_ID and
AWS_SECRET_ACCESS_KEY (an IAM user with s3:GetObject / s3:ListBucket is enough) and `pip install boto3`.
Terms: text mining only; no redistribution of the files (keep them in the private store).
"""
from __future__ import annotations

import io
import re
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .util import S, norm_doi

BUCKETS = {"biorxiv": "biorxiv-src-monthly", "medrxiv": "medrxiv-src-monthly"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


class Meca:
    def __init__(self, store_root, key_id: str, secret: str, workers: int = 16, verbose: bool = True):
        import boto3
        self.s3 = boto3.client("s3", region_name="us-east-1", aws_access_key_id=key_id,
                               aws_secret_access_key=secret)
        self.dir = Path(store_root) / "meca_index"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.workers, self.verbose = workers, verbose
        self._folders: dict[str, list[str]] = {}

    # ---------------------------------------------------------------- S3 primitives (requester pays)
    def _range(self, bucket, key, start, end=None) -> bytes:
        rng = f"bytes={start}-" + ("" if end is None else str(end))
        return self.s3.get_object(Bucket=bucket, Key=key, Range=rng, RequestPayer="requester")["Body"].read()

    def _tail(self, bucket, key, n=65536) -> bytes:
        return self.s3.get_object(Bucket=bucket, Key=key, Range=f"bytes=-{n}", RequestPayer="requester")["Body"].read()

    def _list(self, bucket, prefix, delimiter=None):
        kw = {"Bucket": bucket, "Prefix": prefix, "RequestPayer": "requester"}
        if delimiter:
            kw["Delimiter"] = delimiter
        tok = None
        while True:
            if tok:
                kw["ContinuationToken"] = tok
            r = self.s3.list_objects_v2(**kw)
            yield r
            if not r.get("IsTruncated"):
                break
            tok = r.get("NextContinuationToken")

    def month_folder(self, server: str, date: str) -> str | None:
        """'2025-12-03' -> 'Current_Content/December_2025/' as named in the bucket (case and spacing vary)."""
        b = BUCKETS[server]
        if server not in self._folders:
            names = []
            for r in self._list(b, "Current_Content/", "/"):
                names += [p["Prefix"] for p in r.get("CommonPrefixes", [])]
            self._folders[server] = names
        m = re.match(r"(\d{4})-(\d{2})", S(date))
        if not m:
            return None
        want = f"{MONTHS[int(m.group(2)) - 1]}_{m.group(1)}".lower()
        return next((f for f in self._folders[server] if f.rstrip("/").split("/")[-1].lower().replace(" ", "_") == want),
                    None)

    # ---------------------------------------------------------------- zip reading with ranged requests
    @staticmethod
    def _parse_cd(cd: bytes) -> list[dict]:
        entries, p = [], 0
        while p + 46 <= len(cd) and cd[p:p + 4] == b"PK\x01\x02":
            (_, _, _, _, method, _, _, _, csize, usize, nlen, xlen, clen, _, _, _, off) = struct.unpack(
                "<IHHHHHHIIIHHHHHII", cd[p:p + 46])
            name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
            entries.append({"name": name, "method": method, "csize": csize, "usize": usize, "offset": off})
            p += 46 + nlen + xlen + clen
        return entries

    @staticmethod
    def _eocd(tail: bytes) -> tuple[int, int] | None:
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            return None
        _, _, _, _, _, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[i:i + 22])
        return cd_off, cd_size

    def _entries(self, bucket, key, size) -> list[dict]:
        """Zip directory of a .meca: one ranged read of the tail (holds the directory for these small zips),
        a second one only when the directory starts before that tail."""
        n = min(size, 262144)
        tail = self._tail(bucket, key, n)
        loc = self._eocd(tail)
        if not loc:
            return []
        off, length = loc
        start_of_tail = size - len(tail)
        if off >= start_of_tail:
            cd = tail[off - start_of_tail: off - start_of_tail + length]
        else:
            cd = self._range(bucket, key, off, off + length - 1)
        return self._parse_cd(cd)

    def _member(self, bucket, key, entry, limit: int | None = None) -> bytes:
        head = self._range(bucket, key, entry["offset"], entry["offset"] + 29)
        nlen, xlen = struct.unpack("<HH", head[26:30])
        start = entry["offset"] + 30 + nlen + xlen
        n = entry["csize"] if limit is None else min(entry["csize"], limit)
        raw = self._range(bucket, key, start, start + n - 1)
        if entry["method"] == 0:
            return raw
        d = zlib.decompressobj(-15)
        return d.decompress(raw) + (d.flush() if limit is None else b"")

    # ---------------------------------------------------------------- month index
    def index_month(self, server: str, folder: str) -> pd.DataFrame:
        path = self.dir / f"{server}_{folder.strip('/').split('/')[-1]}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        b = BUCKETS[server]
        objs = [(o["Key"], o["Size"]) for r in self._list(b, folder) for o in r.get("Contents", [])
                if o["Key"].endswith(".meca")]

        def one(ks):
            key, size = ks
            try:
                ents = self._entries(b, key, size)
                xml = next((e for e in ents if re.match(r"content/[^/]+\.xml$", e["name"]) and
                            "manifest" not in e["name"]), None)
                pdf = next((e for e in ents if re.match(r"content/[^/]+\.pdf$", e["name"])), None)
                doi = ""
                if xml:
                    headxml = self._member(b, key, xml, limit=20000)
                    m = re.search(rb'pub-id-type="doi"[^>]*>\s*([^<\s]+)', headxml)
                    doi = norm_doi(m.group(1).decode()) if m else ""
                return {"key": key, "size": size, "doi": doi, "xml": xml["name"] if xml else "",
                        "pdf": pdf["name"] if pdf else ""}
            except Exception as ex:
                return {"key": key, "size": size, "doi": "", "xml": "", "pdf": "", "error": type(ex).__name__}

        with ThreadPoolExecutor(self.workers) as ex:
            rows = list(ex.map(one, objs))
        df = pd.DataFrame(rows)
        df.to_parquet(path, index=False)
        if self.verbose:
            print(f"  [meca] indexed {server} {folder}: {len(df):,} files, {int((df.doi != '').sum()):,} with a DOI")
        return df

    # ---------------------------------------------------------------- one paper
    def fetch(self, server: str, doi: str, date: str) -> list[tuple[str, bytes, str]]:
        """[('jats', xml, 'meca'), ('pdf', pdf, 'meca')] for a DOI posted on `date`, or []."""
        folder = self.month_folder(server, date)
        if not folder:
            return []
        idx = self.index_month(server, folder)
        hit = idx[idx.doi == norm_doi(doi)]
        if hit.empty:
            return []
        r = hit.iloc[0]
        b = BUCKETS[server]
        ents = {e["name"]: e for e in self._entries(b, r["key"], int(r["size"]))}
        out = []
        if r["xml"] in ents:
            out.append(("jats", self._member(b, r["key"], ents[r["xml"]]), "meca"))
        if r["pdf"] in ents:
            out.append(("pdf", self._member(b, r["key"], ents[r["pdf"]]), "meca"))
        return out


def zip_selftest() -> bool:
    """Check the ranged zip reader on an in-memory zip (no AWS needed)."""
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.xml", "<manifest/>")
        z.writestr("content/123.xml", '<article><article-id pub-id-type="doi">10.1101/2024.01.01.123</article-id>'
                   + "<p>x</p>" * 2000 + "</article>")
        z.writestr("content/123.pdf", b"%PDF-1.4 " + b"0" * 5000)
    data = buf.getvalue()

    class Fake(Meca):
        def __init__(self):
            pass

        def _range(self, bucket, key, start, end=None):
            return data[start:(None if end is None else end + 1)]

        def _tail(self, bucket, key, n=65536):
            return data[-n:]

    f = Fake()
    ents = {e["name"]: e for e in f._entries("b", "k", len(data))}
    Fake._tail = lambda self, b, k, n=65536: data[-30:]          # directory outside the tail: second read
    ents2 = {e["name"]: e for e in f._entries("b", "k", len(data))}
    assert ents2.keys() == ents.keys()
    xml = f._member("b", "k", ents["content/123.xml"])
    pdf = f._member("b", "k", ents["content/123.pdf"])
    part = f._member("b", "k", ents["content/123.xml"], limit=200)
    return xml.startswith(b"<article>") and pdf.startswith(b"%PDF") and b"10.1101/2024.01.01.123" in part
