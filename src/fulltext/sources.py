"""
Fetchers. Each returns a list of (kind, content, note) documents found, best first, or [] with a reason.

    pmc_batch(pmcids)      NCBI efetch db=pmc, up to 100 articles per request (JATS) - the fast lane
    epmc_jats(pmcid)       Europe PMC fullTextXML (open-access subset; also some PMC gaps)
    biorxiv_jats(doi)      bioRxiv / medRxiv JATS via api.biorxiv.org
    web(url, expect)       any URL: a PDF, or an HTML page from which the PDF link is discovered
                           (citation_pdf_url meta tags, <link type=application/pdf>, PDF-looking anchors);
                           the HTML itself is returned too, in case it holds the full text
"""
from __future__ import annotations

import re
from urllib.parse import urljoin

from .net import Client, Resp
from .util import S, norm_pmcid


def pmc_batch(client: Client, pmcids: list[str], api_key: str = "") -> tuple[dict[str, bytes], Resp]:
    """{PMCID: JATS bytes} for one efetch call (<= 100 ids). Articles without a body are still returned:
    the validator decides."""
    from lxml import etree
    ids = [norm_pmcid(p)[3:] for p in pmcids if norm_pmcid(p)]
    data = {"db": "pmc", "id": ",".join(ids), "retmode": "xml", "tool": "sos-fulltext"}
    if api_key:
        data["api_key"] = api_key
    r = client.post("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", data=data, timeout=120,
                    max_bytes=400_000_000)
    out = {}
    if not r.ok:
        return out, r
    try:
        root = etree.fromstring(re.sub(rb"<!DOCTYPE[^>]*>", b"", r.content),
                                parser=etree.XMLParser(recover=True, resolve_entities=False, huge_tree=True))
    except Exception:
        return out, r
    arts = [root] if etree.QName(root).localname == "article" else list(root.iterchildren("{*}article", "article"))
    for a in arts:
        pid = ""
        for el in a.iter("{*}article-id", "article-id"):
            if S(el.get("pub-id-type")) in ("pmc", "pmcid", "pmcaid"):
                pid = norm_pmcid(el.text)
                if pid:
                    break
        if pid:
            out[pid] = etree.tostring(a, encoding="utf-8", xml_declaration=True)
    return out, r


def epmc_jats(client: Client, pmcid: str) -> tuple[list, Resp]:
    # Europe PMC answers 500 after ~20 s for articles outside its open-access subset: one try only
    r = client.get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{norm_pmcid(pmcid)}/fullTextXML",
                   tries=1, timeout=40)
    return ([("jats", r.content, "epmc")] if r.ok and r.kind in ("jats", "xml") else []), r


def epmc_fulltext(client: Client, epmc_id: str) -> tuple[list, Resp]:
    """Europe PMC full text for any of its ids (PMC... or PPR... for preprints it holds the text of)."""
    r = client.get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{S(epmc_id).upper()}/fullTextXML",
                   tries=1, timeout=40)
    return ([("jats", r.content, "epmc")] if r.ok and r.kind in ("jats", "xml") else []), r


def biorxiv_details(client: Client, doi: str) -> dict:
    """{server, date, version, jatsxml} of the latest version, from api.biorxiv.org ({} when unknown)."""
    for server in ("biorxiv", "medrxiv"):
        r = client.get(f"https://api.biorxiv.org/details/{server}/{doi}", tries=2)
        if not r.ok:
            continue
        try:
            coll = r.json().get("collection", [])
        except Exception:
            coll = []
        if coll:
            c = coll[-1]
            return {"server": server, "date": S(c.get("date")), "version": S(c.get("version")),
                    "jatsxml": S(c.get("jatsxml")), "license": S(c.get("license"))}
    return {}


def biorxiv_jats(client: Client, doi: str, meca=None) -> tuple[list, Resp]:
    """bioRxiv / medRxiv: 1) the JATS file named by the API (often behind a bot wall for scripts),
    2) the official text-mining archive (.meca on S3) when a Meca reader (AWS keys) is given."""
    d = biorxiv_details(client, doi)
    if not d:
        return [], Resp("notfound", 404, note="not in the bioRxiv/medRxiv API")
    last = Resp("notfound")
    if d.get("jatsxml"):
        x = client.get(d["jatsxml"], tries=1)
        if x.ok and x.kind in ("jats", "xml"):
            return [("jats", x.content, d["server"])], x
        last = x
    if meca is not None:
        try:
            docs = meca.fetch(d["server"], doi, d["date"])
            if docs:
                return [(k, c, f"{d['server']}_meca") for k, c, _ in docs], Resp("ok", 200, f"s3://{d['server']}-src-monthly")
            last = Resp("notfound", 404, note="not in the month's archive")
        except Exception as e:
            last = Resp("error", 0, note=f"meca: {type(e).__name__}: {str(e)[:80]}")
    return [], last


def pmc_cloud(client: Client, pmcid: str) -> tuple[list, Resp]:
    """PMC Article Datasets on AWS (s3://pmc-oa-opendata, world-readable, no account): XML and PDF of every
    version of the open-access and author-manuscript articles. The official bulk route since PMC retired its FTP
    service (Aug 2026); also a second chance when efetch returns a record without body."""
    p = norm_pmcid(pmcid)
    r = client.get("https://pmc-oa-opendata.s3.amazonaws.com/", params={"list-type": "2", "prefix": p + ".",
                                                                     "max-keys": "100"}, tries=2)
    if not r.ok:
        return [], r
    keys = re.findall(r"<Key>([^<]+)</Key>", r.text())
    versions = sorted({k.split("/")[0] for k in keys}, key=lambda v: int(v.rsplit(".", 1)[-1]) if v.rsplit(".", 1)[-1].isdigit() else 0)
    if not versions:
        return [], Resp("notfound", 404, r.url, note="not in the PMC open-data bucket")
    v = versions[-1]
    docs = []
    for ext, kind in (("xml", "jats"), ("pdf", "pdf")):
        if f"{v}/{v}.{ext}" in keys:
            x = client.get(f"https://pmc-oa-opendata.s3.amazonaws.com/{v}/{v}.{ext}", tries=2)
            if x.ok and (x.kind == kind or (kind == "jats" and x.kind == "xml")):
                docs.append((kind, x.content, f"pmc_cloud:{v}"))
                last = x
    return docs, (last if docs else Resp("notfound", 404, r.url))


_META_PDF = ("citation_pdf_url", "wkhealth_pdf_url", "bepress_citation_pdf_url", "eprints.document_url",
             "dc.identifier.pdf")
_HREF_PDF = re.compile(r"(\.pdf($|[?#])|/pdf/|/pdfdirect/|/epdf/|/doi/pdf/|article/download|/download/pdf|"
                       r"downloadpdf|viewcontent\.cgi|/bitstream/|type=printable|/counter/pdf/|blobtype=pdf)", re.I)


def follow_doi(client: Client, url: str, hops: int = 4) -> str:
    """Where a doi.org link leads (Location headers only, nothing downloaded), so a blocked publisher behind it
    is skipped before any download and refusals are counted for the publisher, not for doi.org."""
    from .util import host_of
    cur = url
    for _ in range(hops):
        if host_of(cur) not in ("doi.org", "dx.doi.org"):
            return cur
        r = client.request("GET", cur, allow_redirects=False, tries=2, timeout=20)
        if r.status != "redirect" or not r.url:
            return cur
        cur = r.url
    return cur


def discover_pdf_links(html: bytes, base_url: str, limit: int = 4) -> list[str]:
    try:
        import warnings
        from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
            soup = BeautifulSoup(html, "lxml")
    except Exception:
        return []
    found = []
    for m in soup.find_all("meta"):
        if S(m.get("name")).lower() in _META_PDF or S(m.get("property")).lower() in ("og:pdf",):
            if m.get("content"):
                found.append(urljoin(base_url, m["content"]))
    for l in soup.find_all("link", href=True):
        if "pdf" in S(l.get("type")).lower():
            found.append(urljoin(base_url, l["href"]))
    for a in soup.find_all("a", href=True):
        h = a["href"].strip()
        label = (a.get_text(" ") or "").lower()
        if _HREF_PDF.search(h) or ("pdf" in label and len(label) < 40 and not h.startswith("#")):
            found.append(urljoin(base_url, h))
    seen, out = set(), []
    for u in found:
        if u.startswith("http") and u not in seen and u != base_url:
            seen.add(u)
            out.append(u)
    return out[:limit]


def web(client: Client, url: str, expect: str = "pdf") -> tuple[list, Resp]:
    """Returns documents found at url: [("pdf", bytes, note)] and/or [("html", bytes, note)]."""
    r = client.get(url, tries=2)                 # publisher sites: one retry; APIs keep their own
    if not r.ok:
        return [], r
    if r.kind == "pdf":
        return [("pdf", r.content, "direct")], r
    docs = []
    if r.kind == "html":
        for link in discover_pdf_links(r.content, r.url):
            p = client.get(link, tries=2)
            if p.ok and p.kind == "pdf":
                docs.append(("pdf", p.content, "discovered"))
                break
        docs.append(("html", r.content, "page"))
    elif r.kind in ("jats", "xml"):
        docs.append(("jats", r.content, "xml_link"))
    return docs, r


def zenodo(client: Client, record_id: str) -> tuple[list, Resp]:
    """Zenodo record -> its first PDF file (records often hold data, so non-PDF files are ignored)."""
    r = client.get(f"https://zenodo.org/api/records/{record_id}", tries=2)
    if not r.ok:
        return [], r
    try:
        files = r.json().get("files", [])
    except Exception:
        return [], r
    for f in files:
        key = S(f.get("key") or f.get("filename"))
        link = S((f.get("links") or {}).get("self") or (f.get("links") or {}).get("download"))
        if key.lower().endswith(".pdf") and link:
            p = client.get(link, tries=2)
            if p.ok and p.kind == "pdf":
                return [("pdf", p.content, "zenodo")], p
            return [], p
    return [], Resp("notfound", 404, r.url, note="no pdf in record")
