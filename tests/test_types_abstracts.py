import json, os, re, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
import gtra.doc_types as T
import gtra.abstract_enrich as A
import gtra.lookups as L
import gtra.llm_label as LL
import gtra.screen_llm as G


def rec(**k):
    base = dict(oa_id="W1", oa_title="Ixodes ricinus in Norway", oa_doi="10.1/a", oa_type="article", type_crossref="journal-article",
                oa_source_type="journal", oa_first_page="1", oa_last_page="12", oa_abstract="x" * 200, pm_pubtypes="", s2_types="",
                dc_type_general="", oa_is_retracted=False)
    base.update(k)
    return base


def test_rules():
    c = T.classify_row
    assert c(rec())["doc_type_l2"] == "original_article"
    assert c(rec(pm_pubtypes="Journal Article|Systematic Review|Review"))["doc_type_l2"] == "systematic_review"
    assert c(rec(pm_pubtypes="Review", oa_title="Ticks of cattle: a scoping review"))["doc_type_l2"] == "scoping_review"
    assert c(rec(pm_pubtypes="Journal Article|Case Reports"))["doc_type_l1"] == "research"
    assert c(rec(pm_pubtypes="Published Erratum"))["doc_type_l2"] == "erratum"
    assert c(rec(oa_title="Amblyomma ovale Koch 1844", oa_doi="10.5281/zenodo.1"))["doc_type_l2"] == "taxonomic_treatment"
    assert c(rec(oa_title="Front matter"))["doc_type_l2"] == "paratext"
    assert c(rec(oa_title="Reply to: Tick vaccines revisited"))["doc_type_l2"] == "reply"
    assert c(rec(type_crossref="proceedings-article"))["doc_type_l2"] == "conference_paper"
    assert c(rec(oa_source_type="conference", oa_first_page="5", oa_last_page="5", oa_abstract=""))["doc_type_l2"] == "conference_abstract"
    assert c(rec(oa_type="review"))["doc_type_l2"] == "narrative_review"
    assert c(rec(oa_title="Revisão sistemática de carrapatos no Brasil"))["doc_type_l2"] == "systematic_review"
    # "review of" in a research title with an abstract and no review signal stays research
    assert c(rec(oa_title="A review of tick records at our clinic, 2010-2020"))["doc_type_l1"] == "research"
    d = c(rec(oa_type="review"))
    assert T.needs_llm(rec(oa_type="review"), d) == "review_subtype"
    d = c(rec(oa_abstract="", oa_first_page="3", oa_last_page="3"))
    assert T.needs_llm(rec(oa_abstract="", oa_first_page="3", oa_last_page="3"), d) == "short_or_no_abstract"


def test_classify_frame_and_llm():
    df = pd.DataFrame([rec(oa_id="W1"), rec(oa_id="W2", oa_type="review"), rec(oa_id="W3", oa_type="preprint")])
    t = T.classify(df)
    assert t.loc[2, "is_preprint"] and t.loc[1, "doctype_needs_llm"] == "review_subtype"

    def fake(provider, system, user):
        n = len(re.findall(r"^\d+\. TITLE", user, flags=re.M))
        return json.dumps([{"i": i + 1, "type": "systematic_review", "evidence": "metadata", "confidence": "low"} for i in range(n)])
    G._COMPLETE = fake
    lab = LL.label(df.iloc[[1]], T.DOCTYPE_PROMPT, T.llm_message, T.DOCTYPE_LLM_TYPES, "test-v",
                   cache_dir=None, local_cache=tempfile.mktemp())
    G._COMPLETE = None
    t2 = T.apply_llm(t, lab)
    assert t2.loc[1, "doc_type_l2"] == "systematic_review" and t2.loc[1, "doctype_rule"] == "llm"
    assert t2.loc[0, "doc_type_l2"] == "original_article"


def test_enricher_acceptance(monkeypatch, tmp_path):
    L.LOOKUP_DIR = tmp_path
    works = pd.DataFrame([
        dict(oa_id="W1", oa_title="Rickettsia in Ixodes ricinus ticks from Norway", oa_year=2015, oa_doi="10.1/a", oa_pmid="", oa_abstract=""),
        dict(oa_id="W2", oa_title="Tick burden on cattle in Kenya", oa_year=2015, oa_doi="10.1/b", oa_pmid="", oa_abstract=""),
        dict(oa_id="W3", oa_title="Ticks and Lyme disease", oa_year=2010, oa_doi="", oa_pmid="", oa_abstract=""),
    ])
    good = "We collected 500 questing ticks by flagging in Norway and tested them for Rickettsia by PCR. " * 2
    def fake_ep(dois):
        return pd.DataFrame([{"doi": "10.1/a", "ep_title": "Rickettsia in Ixodes ricinus ticks from Norway.", "ep_abstract": good,
                              "ep_source": "MED", "ep_pmid": "", "ep_year": "2015", "ep_pubtypes": ""},
                             {"doi": "10.1/b", "ep_title": "Completely different paper on mosquitoes", "ep_abstract": good,
                              "ep_source": "MED", "ep_pmid": "", "ep_year": "2015", "ep_pubtypes": ""}])
    monkeypatch.setattr(L, "_europepmc_doi", fake_ep)
    e = A.Enricher(works)
    assert e.europepmc() == 1                                   # W2 rejected: titles do not match
    def fake_title(source, recs, key=None):
        return pd.DataFrame([{"oa_id": "W3", "t_title": "Ticks and Lyme disease", "t_abstract": good, "t_year": 2011}])
    monkeypatch.setattr(L, "title_search", fake_title)
    assert e.title_search("europepmc_title") == 1               # exact title, year within 1: accepted
    r = e.result().set_index("oa_id")
    assert r.loc["W1", "abstract_source"] == "europepmc" and not r.loc["W2", "has_abstract"]
    assert not A.usable("No abstract available.") and not A.usable("short")
    rep = e.report()
    assert rep["steps"]["added"].tolist()[-2:] == [1, 1]
    # cache: asked keys are stored, a second call asks nothing
    calls = []
    monkeypatch.setattr(L, "_europepmc_doi", lambda d: calls.append(d) or pd.DataFrame())
    L.europepmc_doi(["10.1/a", "10.1/b"])
    assert calls == []
    L.LOOKUP_DIR = None


def test_grobid_parse_and_one(monkeypatch):
    import gtra.grobid as GB
    tei = b'''<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc><titleStmt><title level="a" type="main">Ticks on cattle in Kenya</title></titleStmt></fileDesc>
    <profileDesc><abstract><div><p>We counted ticks on 400 cattle in three counties of Kenya over two years and identified them.</p></div></abstract></profileDesc></teiHeader></TEI>'''
    t, a = GB.parse_tei_header(tei)
    assert t == "Ticks on cattle in Kenya" and a.startswith("We counted ticks")

    class R:
        def __init__(self, content, status=200):
            self.content, self.status_code, self.ok = content, status, status == 200
            class Raw:
                def read(s, n, decode_content=True): return content
            self.raw = Raw()
    class Sess:
        def get(self, u, **k): return R(b"%PDF-1.7 fake" if "good" in u else b"<html>")
        def post(self, u, **k):
            assert k["headers"]["Accept"] == "application/xml" and u.endswith("/api/processHeaderDocument")
            return R(tei)
    out = GB._one(Sess(), "http://x", None, "W1", ["http://bad/landing", "http://good/paper.pdf"])
    assert out["gp_abstract"].startswith("We counted") and out["gp_pdf_url"].endswith("paper.pdf")


def test_secrets_grobid_alias(monkeypatch):
    from gtra.secrets import load_keys
    monkeypatch.setenv("GROBID_SERVER", "https://me-grobid.hf.space")
    assert load_keys(["GROBID_URL"], verbose=False)["GROBID_URL"] == "https://me-grobid.hf.space"


def test_failed_calls_are_not_cached(tmp_path):
    L.LOOKUP_DIR = tmp_path
    state = {"up": False}

    def fetch(keys):
        if not state["up"]:
            L._fail(keys)                       # outage: everything fails
            return pd.DataFrame(columns=["doi", "x"])
        return pd.DataFrame({"doi": keys, "x": ["ok"] * len(keys)})
    r1 = L.cached("t", ["10.1/a", "10.1/b"], fetch, "doi")
    assert r1.empty
    state["up"] = True
    r2 = L.cached("t", ["10.1/a", "10.1/b"], fetch, "doi")
    assert sorted(r2["doi"]) == ["10.1/a", "10.1/b"]       # retried after the outage
    # repair helper: forget asked-but-not-found keys
    L.cached("u", ["k1"], lambda ks: pd.DataFrame(columns=["doi"]), "doi")
    assert L.reask_missing("u", "doi") == 1
    L.LOOKUP_DIR = None


def test_pages_article_numbers():
    assert T._pages("e0123456", "e0123456") is None
    assert T._pages("105839", "105839") is None
    assert T._pages("5", "5") == 1 and T._pages("101", "112") == 12
    assert T.classify_row(rec(oa_first_page="105839", oa_last_page="105839"))["doc_type_l2"] == "original_article"
