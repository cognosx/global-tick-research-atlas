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
