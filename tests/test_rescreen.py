import json, os, re, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
import gtra.screen_llm as G
import gtra.rescreen as R

RECS = pd.DataFrame([
    dict(oa_id="W1", oa_title="Should we be afraid of ticks?", oa_abstract="", oa_journal="Revue X", oa_type="article"),
    dict(oa_id="W2", oa_title="Ticks and Lyme disease", oa_abstract="", oa_journal="Ticks and Tick-borne Diseases", oa_type="article"),
    dict(oa_id="W3", oa_title="Annual report 2011", oa_abstract="", oa_journal="", oa_type="article"),
])
seen = []


def fake(provider, system, user):
    seen.append((provider, "SECOND PASS" in system, "JOURNAL:" in user))
    out = []
    for i, b in enumerate(user.split("\n\n")[1:], 1):
        t = re.search(r"TITLE: (.*)", b).group(1)
        cls = "uncertain" if "report" in t else "tick_organism"
        if provider == "deepseek" and "Lyme" in t:
            cls = "disease_only"
        out.append({"i": i, "class": cls, "review": False, "tick_examined": False, "field_collection": "unclear",
                    "setting": "none", "tick_taxa": [], "evidence": t[:20], "confidence": "low", "rationale": ""})
    return json.dumps(out)


def test_pass2_end_to_end():
    G._COMPLETE, G.DRIVE_CACHE = fake, None
    G.LOCAL_CACHE = tempfile.mktemp(suffix=".jsonl")
    codes = pd.DataFrame({"oa_id": ["W1", "W2", "W3", "W4"], "gtra_class": ["uncertain"] * 3 + ["tick_control"],
                          "gtra_status": ["agree"] * 4, "gtra_layer": ["uncertain"] * 3 + ["core"],
                          "gtra_include": [False] * 3 + [True]})
    todo = R.select_uncertain(codes)
    assert set(todo["oa_id"]) == {"W1", "W2", "W3"}
    p2 = R.run_pass2(G.prepare(RECS))
    assert G.PROMPT_VERSION == "gtra-screen-v1" and G.USER_FIELDS == []           # override restored
    assert all(sp and jf for _, sp, jf in seen)                                     # pass-2 prompt + extra fields
    out = R.merge_pass2(codes, p2).set_index("oa_id")
    assert out.loc["W1", "gtra_layer"] == "core" and out.loc["W1", "gtra_pass"] == 2
    assert out.loc["W2", "gtra_status"] == "tiebreak"
    assert out.loc["W2", "gtra_needs_human"]                                         # split + low confidence
    assert out.loc["W3", "gtra_needs_human"]                                         # still uncertain
    assert out.loc["W4", "gtra_pass"] == 1 and not out.loc["W4", "gtra_needs_human"]
    # pass-1 cache untouched: pass-1 keys for these ids do not exist
    c = G.restore_cache()
    assert all(k.endswith("|gtra-screen-v1-pass2") for k in c)
    lab = pd.DataFrame({"oa_id": ["W1", "W2", "W3"], "final_class": ["tick_organism", "tick_organism", "not_tick"]})
    t = R.score_pass2(p2, lab).iloc[0]
    assert t["tick_papers_kept"] == 2 and t["still_uncertain"] == 1
    G._COMPLETE = None


def test_attach_extra_abstracts():
    d = G.prepare(RECS.assign(oa_doi=["10.1/a", "", "10.1/c"]))
    extra = pd.DataFrame({"doi": ["10.1/a"], "abstract": ["Ticks were collected from 30 sites in a long survey."],
                          "abstract_from": ["crossref"]})
    d2 = R.attach_extra_abstracts(d, extra).set_index("oa_id")
    assert d2.loc["W1", "coding_abstract_from"] == "crossref" and d2.loc["W1", "screen_input"] == "title_abstract"
