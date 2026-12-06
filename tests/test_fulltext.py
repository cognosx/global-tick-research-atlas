"""Tests for the reusable full-text toolkit (no network)."""
import json

import pandas as pd

from fulltext import coverage as CV
from fulltext import legacy as LG
from fulltext import resolve as R
from fulltext import validate as V
from fulltext.net import sniff
from fulltext.parse import jats as PJ
from fulltext.parse import split as SP
from fulltext.parse import taxonomy as TX
from fulltext.store import Store
from fulltext.util import file_key, identity, norm_doi, norm_pmcid, norm_pmid, shard

JATS = b"""<?xml version="1.0"?><!DOCTYPE article PUBLIC "-//NLM//DTD JATS" "x.dtd">
<article xmlns:xlink="http://www.w3.org/1999/xlink" xml:lang="en"><front><article-meta>
<article-id pub-id-type="pmc">PMC123</article-id>
<title-group><article-title>Ixodes ricinus ticks carry Borrelia in urban parks of Vienna</article-title></title-group>
<abstract><p>We sampled ticks in parks.</p></abstract>
<kwd-group><kwd>ticks</kwd><kwd>Borrelia</kwd></kwd-group>
<funding-group><award-group><funding-source>Austrian Science Fund<institution-id>10.13039/501100002428</institution-id></funding-source>
<award-id>P 36130</award-id></award-group></funding-group></article-meta></front>
<body><sec sec-type="intro"><title>Introduction</title><p>""" + b"Ticks matter. " * 80 + b"""</p></sec>
<sec sec-type="materials|methods"><title>Materials and methods</title>
<sec><title>2.1 Tick collection</title><p>""" + b"We dragged blankets. " * 60 + b"""</p>
<table-wrap><label>Table 1</label><caption><p>Ticks per park</p></caption><table><tr><td>Park</td><td>n</td></tr>
<tr><td>A</td><td>12</td></tr></table></table-wrap></sec></sec>
<sec><title>Results</title><p>""" + b"We found many ticks. " * 60 + b"""</p></sec>
<sec><title>Discussion</title><p>""" + b"This is important. " * 40 + b"""</p></sec></body>
<back><ack><p>We thank the park staff.</p></ack>
<fn-group><fn fn-type="conflict"><p>The authors declare no conflict of interest.</p></fn></fn-group>
<sec sec-type="data-availability"><title>Data availability</title><p>Data are on Zenodo.</p></sec>
<ref-list><ref id="r1"><mixed-citation>Smith J. Ticks. 2019. <pub-id pub-id-type="doi">10.1000/ABC</pub-id></mixed-citation></ref></ref-list>
</back></article>"""
TITLE = "Ixodes ricinus ticks carry Borrelia in urban parks of Vienna"


def test_identifiers():
    assert norm_doi("https://doi.org/10.1186/S13071-019-3418-7.") == "10.1186/s13071-019-3418-7"
    assert norm_doi("not a doi") == ""
    assert norm_pmid("12345.0") == "12345" and norm_pmid("0") == ""
    assert norm_pmcid("6444572") == "PMC6444572" and norm_pmcid("PMC1") == "PMC1"
    assert file_key("https://openalex.org/W123") == "W123" and file_key("10.1/a b") == "10.1_a_b"
    assert len(shard("W123")) == 2


def test_identity_is_language_aware():
    assert identity(TITLE, "Ixodes ricinus ticks carry Borrelia in urban parks of Vienna. Abstract")[1] == "confirmed"
    # English title stored for a Spanish paper: uncertain, never a mismatch
    es = "Evaluación de los garrapaticidas actualmente disponibles en Uruguay para su utilización en los despachos"
    assert identity("Evaluation of currently available acaricides in Uruguay for use in troops", es)[1] != "mismatch"
    other = "The economics of the housing market in the United States of America and the role of interest rates"
    assert identity(TITLE, other)[1] == "mismatch"
    assert identity(TITLE, "doi 10.1/xyz nothing else", doi="10.1/xyz")[1] == "confirmed"


def test_sniff_and_validate():
    assert sniff(b"%PDF-1.7 ...") == "pdf"
    assert sniff(JATS) == "jats"
    assert sniff(b"<!DOCTYPE html><html><body>x</body></html>") == "html"
    assert V.jats(JATS, TITLE)["ok"]
    shell = JATS.split(b"<body>")[0] + b"<body></body></article>"
    assert V.jats(shell, TITLE)["reason"] == "jats_no_body"
    pay = b"<html><body><h1>" + TITLE.encode() + b"</h1><p>Access through your institution. Buy article.</p></body></html>"
    v = V.html(pay, TITLE)
    assert not v["ok"] and v["html_kind"] in ("paywall", "abstract_page")


def test_taxonomy():
    assert TX.classify("2. Materials and Methods") == "methods"
    assert TX.classify("RESULTS AND DISCUSSION") == "results_discussion"
    assert TX.classify("Matériel et méthodes") == "methods"
    assert TX.classify("Ethical approval and consent to participate") == "ethics"
    assert TX.classify("3.2 Tick collection") is None
    assert TX.classify("Funding of tick control programmes in Africa") is None
    assert TX.classify_prefix("Funding: This work was supported by the NIH.") == "funding"
    secs = TX.propagate([{"level": 1, "canonical": "methods"}, {"level": 2, "canonical": None},
                         {"level": 1, "canonical": None}])
    assert [s["canonical"] for s in secs] == ["methods", "methods", "other"] and secs[1]["inherited"]


def test_jats_parser():
    d = PJ.parse(JATS, "W1")
    cats = [s["canonical"] for s in d["sections"]]
    assert {"introduction", "methods", "results", "discussion", "acknowledgements", "conflicts",
            "data_availability"} <= set(cats)
    sub = next(s for s in d["sections"] if "Tick collection" in s["heading"])
    assert sub["canonical"] == "methods" and sub["inherited"] and "Park" not in sub["text"]   # table kept out
    assert d["objects"][0]["kind"] == "table" and "A\t12" in d["objects"][0]["text"]
    assert d["funders"][0] == {"name": "Austrian Science Fund", "funder_id": "10.13039/501100002428", "award": "P 36130"}
    assert d["references"][0]["doi"] == "10.1000/abc" and d["references"][0]["year"] == 2019
    assert d["abstract"].startswith("We sampled") and d["keywords"] == ["ticks", "Borrelia"]


def test_candidates_rank_and_rewrite():
    w = {"pmcid": "PMC1", "doi": "10.1101/2020.01.01.123"}
    cache = {"openalex": {"locations": [
        {"pdf": "", "landing": "https://link.springer.com/article/10.1007/x", "version": "publishedVersion", "is_oa": True},
        {"pdf": "https://repo.org/a.pdf", "landing": "", "version": "acceptedVersion", "is_oa": True},
        {"pdf": "https://closed.org/a.pdf", "landing": "", "version": "publishedVersion", "is_oa": False}]}}
    c = R.candidates(w, cache, "balanced")
    assert [x["source"] for x in c[:3]] == ["pmc_jats", "epmc_jats", "biorxiv_jats"]
    urls = [x["url"] for x in c]
    assert "https://link.springer.com/content/pdf/10.1007/x.pdf" in urls
    assert "https://closed.org/a.pdf" not in urls                       # not open: never tried
    assert all(x["kind"] != "landing" for x in R.candidates(w, cache, "fast"))
    assert R.rewrite("https://arxiv.org/abs/2101.00001") == ["https://export.arxiv.org/pdf/2101.00001"]


def test_store_legacy_and_split(tmp_path):
    st = Store(tmp_path / "store", stage=str(tmp_path / "stage"))
    st.register(pd.DataFrame([{"work_id": "W1", "doi": "10.1/a", "title": TITLE, "year": 2020},
                              {"work_id": "W2", "doi": "10.1/b", "title": "Another tick paper on Dermacentor in Spain"}]))
    old = tmp_path / "old"
    (old / "raw").mkdir(parents=True)
    (old / "sections").mkdir()
    (old / "raw" / "W1.bin").write_bytes(JATS)                       # old runs saved odd extensions
    (old / "raw" / "OLD9.pdf").write_bytes(b"%PDF-1.4 junk")
    (old / "sections" / "W2.json").write_text(json.dumps({"sections": [
        {"type": "methods", "title": "2. Methods", "text": "We sampled. " * 80}], "refs": []}))
    files = LG.scan([old], verbose=False)
    xw = LG.crosswalk(st, files.legacy_id.unique(), [pd.DataFrame({"oa_id": ["OLD9"], "doi": ["10.1/b"]})], verbose=False)
    assert xw == {"W1": "W1", "W2": "W2", "OLD9": "W2"}
    v = LG.import_files(st, files, xw, verbose=False)
    assert set(v.verdict) <= {"imported", "pdf_unreadable", "not_pdf", "pdf_too_small"}
    LG.import_sections(st, files, xw, verbose=False)
    st.sync(verbose=False)
    m = st.frame().set_index("work_id")
    assert m.loc["W1", "status"] == "ok" and m.loc["W1", "best_format"] == "jats"
    assert m.loc["W2", "status"] == "partial"
    assert (tmp_path / "store" / st.rel("W1", "jats")).exists()       # synced from the stage
    res = SP.run(st, tmp_path / "parsed", workers=1, verbose=False)
    D = res["documents"].set_index("work_id")
    assert D.loc["W1", "parser"] == "jats" and bool(D.loc["W1", "has_methods"])
    assert D.loc["W2", "parser"] == "legacy_json"
    assert SP.done_ids(tmp_path / "parsed") == {"W1", "W2"}               # resume
    d = CV.joined(st.frame(), None)
    assert d.covered.sum() == 1
    assert CV.publisher_of("10.1016/j.x") == "Elsevier"


def test_publisher_jats_candidates():
    c = R.candidates({"doi": "10.1371/journal.pntd.0003779"}, {}, "fast")
    assert c[0]["source"] == "publisher_jats" and "plosone/article/file?id=10.1371/journal.pntd.0003779" in c[0]["url"]
    c = R.candidates({"doi": "10.3897/zookeys.569.7221"}, {}, "fast")
    assert c[0]["url"] == "https://zookeys.pensoft.net/article/7221/download/xml/"


def test_pmcid_from_openalex_url_and_store_verify(tmp_path):
    assert norm_pmcid("https://www.ncbi.nlm.nih.gov/pmc/articles/7900554") == "PMC7900554"
    assert norm_pmcid("https://pmc.ncbi.nlm.nih.gov/articles/PMC55/pdf/") == "PMC55"
    assert norm_pmcid("https://doi.org/10.1/123") == ""
    st = Store(tmp_path / "s", stage=None)
    st.register(pd.DataFrame([{"work_id": "W1", "title": TITLE}, {"work_id": "W2", "title": TITLE}]))
    st.put("W1", "jats", JATS, "test")
    st.put("W2", "jats", JATS, "test")
    (tmp_path / "s" / st.rel("W2", "jats")).unlink()             # lost before reaching Drive
    assert st.verify(verbose=False) == 1
    assert st.get("W1")["status"] == "ok" and st.get("W2")["status"] == "pending" and not st.has("W2", "jats")


def test_preprint_servers_and_candidates():
    from fulltext.util import preprint_server
    assert preprint_server("10.21203/rs.3.rs-123/v1") == "research_square"
    assert preprint_server("10.64898/2026.08.17.745364") == "biorxiv_medrxiv"
    assert preprint_server("10.31730/osf.io/abc12") == "osf"
    assert preprint_server("10.2139/ssrn.3816043") == "ssrn"
    assert preprint_server("10.1186/s13071-019-3418-7") == ""
    assert R.preprint_urls("10.20944/preprints202509.1824.v1")[0] == (
        "pdf", "https://www.preprints.org/manuscript/202509.1824/v1/download")
    assert R.preprint_urls("10.2139/ssrn.3816043")[0][1].endswith("abstractid=3816043")
    cache = {"preprints": {"preprints": [{"id": "PPR1", "doi": "10.21203/rs.3.rs-9583918/v1",
                                          "server": "research_square", "pdf": [], "in_epmc": True}]}}
    c = R.candidates({"doi": "10.1186/x"}, cache, "balanced")
    assert c[0] == {"source": "epmc_ppr_jats", "url": "PPR1", "kind": "jats", "rank": 4, "version": "preprint"}
    assert any(x["url"] == "https://www.researchsquare.com/article/rs-9583918/v1" for x in c)
    own = R.candidates({"doi": "10.64898/2026.08.17.745364"}, {}, "fast")
    assert own[0]["source"] == "biorxiv_jats"


def test_site_of():
    from fulltext.util import site_of
    assert site_of("resjournals.onlinelibrary.wiley.com") == "wiley.com"
    assert site_of("www.scielo.org.co") == "scielo.org.co"
    assert site_of("jstage.jst.go.jp") == "jst.go.jp"


def test_meca_zip_reader_and_arxiv_host():
    from fulltext.rxiv_meca import zip_selftest
    assert zip_selftest()
    c = R.candidates({"doi": "10.48550/arxiv.2101.00001"}, {}, "fast")
    assert c[0]["url"] == "https://export.arxiv.org/pdf/2101.00001"


def test_done_ids_redo_parsers(tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()
    pd.DataFrame({"work_id": ["W1", "W2", "W3", "W4"], "parser_version": ["1.0"] * 4,
                  "parser": ["jats", "pymupdf", "pymupdf", "pymupdf"],
                  "parsers_tried": ['[{"parser": "jats"}]', '[{"parser": "pymupdf"}]',
                                    '[{"parser": "grobid_tei"}, {"parser": "pymupdf"}]',
                                    '[{"parser": "grobid_failed", "error": "ConnectionError"}, {"parser": "pymupdf"}]']}
                 ).to_parquet(parts / "documents_1_00000.parquet")
    assert SP.done_ids(tmp_path) == {"W1", "W2", "W3", "W4"}
    # W2 split without GROBID and W4 with GROBID down: redo; W3 had GROBID answer and PyMuPDF won: keep
    assert SP.done_ids(tmp_path, exclude_parsers=("pymupdf",)) == {"W1", "W3"}


def test_taxonomy_russian_chinese():
    assert TX.classify("Введение.") == "introduction"
    assert TX.classify("Материалы и методы") == "methods"
    assert TX.classify("Результаты и обсуждение") == "results_discussion"
    assert TX.classify("材料与方法") == "methods"
    assert TX.classify("参考文献") == "references"


def test_consolidate_mixed_part_types(tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()
    a = pd.DataFrame({"work_id": ["W1"], "parser": ["jats"], "parser_version": ["1.0"], "has_introduction": [True],
                      "q_score": [0.9]})
    b = pd.DataFrame({"work_id": ["W2", "W3"], "parser": ["pymupdf", "none"], "parser_version": ["1.0", "1.0"],
                      "has_introduction": [False, None], "q_score": [0.5, 0.0]})
    b["has_introduction"] = b.has_introduction.astype(object).astype("string")     # how the old code stored it
    a.to_parquet(parts / "documents_1_00000.parquet")
    b.to_parquet(parts / "documents_1_00001.parquet")
    res = SP.consolidate(tmp_path, verbose=False)
    d = pd.read_parquet(tmp_path / "documents.parquet").set_index("work_id")
    assert d.loc["W1", "has_introduction"] == True and d.loc["W2", "has_introduction"] == False   # noqa: E712
    assert pd.isna(d.loc["W3", "has_introduction"]) and len(res["documents"]) == 3


def test_grobid_executables_restored(tmp_path):
    from fulltext.grobid_server import _make_executable
    b = tmp_path / "grobid-0.9.1" / "grobid-home" / "pdfalto" / "lin-64"
    b.mkdir(parents=True)
    for n in ("pdfalto", "pdfalto_server", "xpdfrc"):
        (b / n).write_text("x")
        (b / n).chmod(0o644)                                   # as Python's zipfile leaves them
    (tmp_path / "grobid-0.9.1" / "gradlew").write_text("x")
    _make_executable(tmp_path / "grobid-0.9.1")
    assert (b / "pdfalto").stat().st_mode & 0o111 and (b / "pdfalto_server").stat().st_mode & 0o111
    assert not (b / "xpdfrc").stat().st_mode & 0o111


def test_fulltext_extraction_pilot_helpers():
    import gtra.fulltext_extract as F
    msg = F.message_ft([{"oa_title": "T", "abstract": "A", "methods": "M" * 20000, "results": "R", "back": ""}])
    assert "METHODS" not in msg          # old capped blocks are never sent; only full_text from sections
    import pandas as pd
    secs = pd.DataFrame({"work_id": ["W1"] * 5, "order": [2, 0, 1, 3, 4],
                         "canonical": ["results", "introduction", "methods", "discussion", "references"],
                         "heading": ["Results", "Intro", "Methods", "Discussion", "References"],
                         "text": ["R" * 50000, "Intro text", "M", "Disc text", "Smith 2001 Ixodes"]})
    objs = pd.DataFrame({"work_id": ["W1"], "order": [0], "kind": ["table"], "label": ["Table 1"],
                         "caption": ["Ticks per site"], "text": ["site\tspecies\nA\tHyalomma"]})
    ft = F.full_text(secs)["W1"]
    assert ft.index("## Methods") < ft.index("## Results") and ft.count("R") >= 50000
    assert "Intro text" not in ft and "Disc text" not in ft and "Smith 2001" not in ft and "Hyalomma" not in ft
    assert "Hyalomma" in F.full_text(secs, objects=objs)["W1"]
    msg = F.message_ft([{"oa_title": "T", "abstract": "A", "kw_author": "ticks", "full_text": ft, "methods": "old"}])
    assert "METHODS AND RESULTS:" in msg and "KEYWORDS: ticks" in msg and "METHODS:\nold" not in msg
    sample = pd.DataFrame({"oa_id": ["W1", "W2"], "oa_title": ["T1", "T2"], "abstract": ["A" * 150, ""],
                           "methods": ["capped", "capped"]})
    docs = pd.DataFrame({"work_id": ["W1", "W2"], "abstract": ["doc abs 1", "Own abstract of W2"],
                         "keywords": ["k1|k2", "tick|Kenya"]})
    kw = pd.DataFrame({"oa_id": ["W1", "W2"], "kw_author": ["Ixodes; Lyme", ""]})
    P = F.prepare(sample, secs, docs, kw).set_index("oa_id")
    assert P.loc["W1", "abstract"] == "A" * 150 and P.loc["W2", "abstract"] == "Own abstract of W2"
    assert P.loc["W1", "kw_author"] == "Ixodes; Lyme" and P.loc["W2", "kw_author"] == "tick; Kenya"
    assert P.loc["W1", "full_text"].count("R") >= 50000 and P.loc["W2", "full_text"] == "" and "methods" not in P
    m = F.message_ft([P.reset_index().iloc[1].to_dict()])
    assert "Own abstract of W2" in m and "KEYWORDS: tick; Kenya" in m and "METHODS AND RESULTS" not in m
    many = {"tick_mentions": [{"as_written": f"Ixodes sp{i}", "level": "species"} for i in range(45)],
            "pathogens": [f"P{i}" for i in range(45)], "study_design": "field_survey"}
    E = __import__("gtra.entities", fromlist=["x"])
    capped, full = E.llm_validate_v11(dict(many)), F.validate_ft(dict(many))
    assert len(capped["tick_taxa"]) == 30 and len(full["tick_taxa"]) == 45 and len(full["detail"]["tick_mentions"]) == 45 and len(full["pathogens"]) == 45
    assert len(E.llm_validate_v11(dict(many))["pathogens"]) == 30                    # abstract run unchanged
    a = {"W1": {"tick_taxa": ["Ixodes ricinus"], "detail": {"tick_mentions": [{"as_written": "Ixodes ricinus"}]},
                "pathogens": ["Babesia"]}}
    f = {"W1": {"detail": {"tick_mentions": [{"as_written": "Ixodes ricinus"}, {"as_written": "Dermacentor reticulatus"}]},
                "pathogens": []}}
    c = F.compare(a, f).set_index("field")
    assert c.loc["tick_mentions", "gained"] == ["dermacentor reticulatus"] and c.loc["pathogens", "lost"] == ["babesia"]
    v11 = __import__("gtra.entities", fromlist=["x"]).ENTITY_PROMPT_V11
    assert F.FT_PROMPT_V6.startswith(v11) and F.FT_PROMPT.startswith(v11[:300])


def test_fulltext_compare_with_resolver():
    import pandas as pd
    import gtra.fulltext_extract as F
    from gtra import taxa_lexicon as T
    cols = ["key", "name", "taxid", "facet", "cls", "rank", "level", "accepted", "display", "genus", "host_group"]
    lex = pd.DataFrame([
        ("rhipicephalus microplus", "Rhipicephalus microplus", 6941, "tick_taxa", "scientific name", "species", "species", "Rhipicephalus microplus", "Rhipicephalus microplus", "Rhipicephalus", ""),
        ("boophilus microplus", "Boophilus microplus", 6941, "tick_taxa", "synonym", "species", "species", "Rhipicephalus microplus", "Rhipicephalus microplus", "Rhipicephalus", ""),
        ("ixodes", "Ixodes", 6944, "tick_taxa", "scientific name", "genus", "genus", "Ixodes", "Ixodes", "Ixodes", ""),
        ("ixodes ricinus", "Ixodes ricinus", 34613, "tick_taxa", "scientific name", "species", "species", "Ixodes ricinus", "Ixodes ricinus", "Ixodes", ""),
        ("hyalomma dromedarii", "Hyalomma dromedarii", 34627, "tick_taxa", "scientific name", "species", "species", "Hyalomma dromedarii", "Hyalomma dromedarii", "Hyalomma", ""),
        ("hyalomma", "Hyalomma", 34626, "tick_taxa", "scientific name", "genus", "genus", "Hyalomma", "Hyalomma", "Hyalomma", ""),
    ], columns=cols)
    R = T.Resolver(lex)
    tm = lambda *n: {"detail": {"tick_mentions": [{"as_written": x} for x in n]}}
    a = {"W1": {**tm("Boophilus microplus", "Ixodes", "Hyalomma dromedarii"), "study_places": ["Nakuru"]}}
    f = {"W1": {**tm("R. microplus", "Rhipicephalus microplus", "Ixodes ricinus", "Hyalomma"), "study_regions": ["Nakuru"],
                "study_places": ["Njoro"]}}
    c = F.compare(a, f, resolver=R).set_index("field")
    t = c.loc["tick_mentions"]
    assert "rhipicephalus microplus" not in t["gained"] + t["lost"]                   # synonym + abbreviation match
    assert t["refined"] == ["ixodes"] and t["refines"] == ["ixodes ricinus"] and "ixodes" not in t["lost"]
    assert t["generalised"] == ["hyalomma dromedarii"]
    assert c.loc["study_places", "lost"] == [] and c.loc["study_places", "gained"] == ["njoro"]
    c0 = F.compare(a, f).set_index("field")                                             # without resolver: raw strings
    assert "boophilus microplus" in c0.loc["tick_mentions", "lost"]


def test_fulltext_review_sheet_keeps_answers(tmp_path):
    import pandas as pd
    import gtra.fulltext_extract as F
    S = pd.DataFrame({"oa_id": ["W1"], "oa_title": ["T"], "count_as_study": [True]})
    c1 = F.compare({"W1": {"pathogens": ["A"]}}, {"W1": {"pathogens": ["B", "C"]}}, S)
    p = tmp_path / "r.xlsx"
    r = F.review_sheet(c1, S, p)
    r.loc[r.item == "b", "correct"] = "yes"; r.loc[r.item == "a", "correct"] = "no"
    with pd.ExcelWriter(p) as xw:
        r.to_excel(xw, sheet_name="review", index=False)
    c2 = F.compare({"W1": {"pathogens": ["C"]}}, {"W1": {"pathogens": ["B", "C"]}}, S)        # 'a' gone
    r2 = F.review_sheet(c2, S, p).set_index("item")
    assert r2.loc["b", "correct"] == "yes" and r2.loc["a", "correct"] == "no"
    assert "no longer" in r2.loc["a", "change"] and r2.loc["b", "study"] == "yes"


def test_fulltext_v4_rules():
    import gtra.fulltext_extract as F
    a = {"W1": {"study_places": ["Hokkaido Japan", "Japan", "Latvia", "municipality of Seropédica RJ", "Atlantis"],
                "detail": {"tick_mentions": [{"as_written": "Ixodida"}]}, "pathogens": ["virus", "Borrelia lusitaniae"]}}
    f = {"W1": {"study_places": ["Hokkaido", "central Japan", "Kurzeme", "Seropédica"], "study_countries": ["LVA", "JPN"],
                "detail": {"tick_mentions": [{"as_written": "Ixodes ricinus"}]}, "pathogens": ["Rickettsia helvetica"]}}
    c = F.compare(a, f).set_index("field")
    assert c.loc["study_places", "lost"] == ["atlantis"]
    assert set(c.loc["study_places", "refined"]) >= {"hokkaido japan", "japan", "latvia"}
    assert c.loc["tick_mentions", "lost"] == [] and c.loc["tick_mentions", "refined"] == ["ixodida"]
    assert c.loc["pathogens", "lost"] == ["borrelia lusitaniae"]
    o = F.validate_ft({"pathogens": ["Rickettsia", "uncultured bacterium 7", "OTU 12", "plastid clone"],
                       "study_design": "field_survey"})
    assert o["pathogens"] == ["Rickettsia"]
    assert "Escherichia coli DH5a" in F.FT_PROMPT_V6 and "E. coli DH5a" in F.FT_PROMPT and F.FT_VERSION.endswith("v8")


def test_fulltext_review_flag(tmp_path):
    import pandas as pd
    import gtra.fulltext_extract as F
    assert F.is_review({"study_designs": ["field_survey", "review_synthesis"]}) and not F.is_review({"study_design": ["field_survey"]}, None)
    S = pd.DataFrame({"oa_id": ["W1"], "oa_title": ["T"]})
    c = F.compare({"W1": {"pathogens": ["A"]}}, {"W1": {"pathogens": ["B"]}}, S)
    c["study"] = False
    assert set(F.review_sheet(c, S, tmp_path / "r.xlsx").study) == {"no (review)"}


def test_ft_clean():
    import gtra.fulltext_extract as F
    o = F.clean({"study_places": ["Nakuru", "Department of Chemistry, Federal University of Mato Grosso do Sul"],
                 "pathogens": ["Rickettsia africae", "Dermacentor variabilis"], "detail": {"tick_mentions": []}})
    assert o["study_places"] == ["Nakuru"] and o["pathogens"] == ["Rickettsia africae"]
    assert o["detail"]["tick_mentions"][0]["as_written"] == "Dermacentor variabilis"


def test_group_words_not_gained_and_place_grounding():
    import pandas as pd
    import gtra.fulltext_extract as F
    c = F.compare({"W1": {"detail": {"tick_mentions": [{"as_written": "Ixodes ricinus"}]}}},
                  {"W1": {"detail": {"tick_mentions": [{"as_written": "Ixodes ricinus"}, {"as_written": "Ixodida"}]}}})
    assert c.set_index("field").loc["tick_mentions", "gained"] == []
    g = F.grounding(pd.DataFrame({"oa_id": ["W1"], "field": ["study_places"], "gained": [["santa maria rio grande do sul"]]}),
                    {"W1": "Ticks from Santa Maria, Rio Grande do Sul, Brazil."}, fields=("study_places",))
    assert g.loc["study_places", "in_text"] == 1


def test_v7_roles_split_and_quotes():
    import gtra.fulltext_extract as F
    o = {"study_design": "field_survey",
         "tick_mentions": [{"as_written": "Ixodes ricinus", "level": "species", "role": "detected", "quote": "312 I. ricinus"},
                           {"as_written": "Hyalomma marginatum", "level": "species", "role": "background",
                            "quote": "Hyalomma ticks are vectors of CCHF virus"}],
         "pathogens": [{"as_written": "R. raoultii", "en": "Rickettsia raoultii", "role": "detected",
                        "quote": "sequences were 100% identical to R. raoultii"},
                       {"as_written": "E. coli DH5a", "role": "lab_tool", "quote": "cloned in E. coli DH5a"},
                       {"as_written": "Anaplasma phagocytophilum", "role": "Tested negative", "quote": "no A. phagocytophilum"},
                       {"as_written": "Coxiella burnetii", "role": "reference", "quote": "C. burnetii RSA493 (AE016828)"},
                       "Babesia"]}                                  # no role: an older answer, kept
    v = F.validate_ft(o)
    assert v["pathogens"] == ["Rickettsia raoultii", "Anaplasma phagocytophilum", "Babesia"]
    assert [t["as_written"] for t in v["detail"]["tick_mentions"]] == ["Ixodes ricinus"]
    R = F.roles_table({"W1": v})
    assert R.set_index("as_written").loc["Anaplasma phagocytophilum", "role"] == "tested_negative"
    assert R.set_index("as_written").loc["Babesia", "role"] == "unlabelled"
    assert R.included.tolist().count(False) == 3
    text = "Title. We collected 312 I. ricinus. Our sequences were 100 % identical to R. raoultii; cloned in E. coli DH5a."
    q = F.quote_check(R, {"W1": text}).set_index("as_written")
    assert q.loc["R. raoultii", "quote_in_text"] and q.loc["R. raoultii", "name_in_quote"]
    assert not q.loc["Coxiella burnetii", "quote_in_text"] and not q.loc["Coxiella burnetii", "name_in_text"]
    assert q.loc["Ixodes ricinus", "name_in_text"]                  # abbreviated in the text
    s = F.role_summary(F.quote_check(R, {"W1": text}))
    assert s.loc[("pathogens", "detected"), "items"] == 1


def test_specificity_panel_is_lab_tool():
    import gtra.fulltext_extract as F
    v = F.validate_ft({"study_design": "method_development", "pathogens": [
        {"as_written": "Babesia gibsoni", "role": "detected", "quote": "detected B. gibsoni in 22 of 180"},
        {"as_written": "Babesia canis", "role": "tested_negative",
         "quote": "Specificity was tested with DNA of Babesia canis"},
        {"as_written": "Anaplasma platys", "role": "tested_negative", "quote": "no dog was positive for A. platys"}]})
    assert v["pathogens"] == ["Babesia gibsoni", "Anaplasma platys"]
    assert {r["as_written"]: r["role"] for r in v["detail"]["organism_roles"]}["Babesia canis"] == "lab_tool"


def test_clean_keeps_abbreviated_pathogens_and_repairs_old_answers():
    import gtra.fulltext_extract as F
    v = F.validate_ft({"study_design": "field_survey", "pathogens": [
        {"as_written": "A. marginale St. Maries", "role": "studied"}, {"as_written": "R. africae", "role": "detected"},
        {"as_written": "Ixodes scapularis mononegavirales", "role": "detected"},
        {"as_written": "Ixodes ricinus", "role": "detected"}]})
    assert v["pathogens"] == ["A. marginale St. Maries", "R. africae", "Ixodes scapularis mononegavirales"]
    assert [t["as_written"] for t in v["detail"]["tick_mentions"]] == ["Ixodes ricinus"]
    old = {"pathogens": [], "tick_taxa": ["Dermacentor andersoni", "R. africae"],
           "detail": {"pathogens": [{"as_written": "R. africae", "en": "R. africae"}],
                      "tick_mentions": [{"as_written": "Dermacentor andersoni"}, {"as_written": "R. africae", "level": "species"}]}}
    c = F.clean(old)
    assert c["pathogens"] == ["R. africae"] and c["tick_taxa"] == ["Dermacentor andersoni"]
    assert [t["as_written"] for t in c["detail"]["tick_mentions"]] == ["Dermacentor andersoni"]
    assert F.clean(c) == c                                         # idempotent
