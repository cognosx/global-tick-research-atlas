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


def test_apply_final_and_check(tmp_path):
    import pandas as pd
    from gtra import rescreen as R
    scr = pd.DataFrame({"oa_id": ["W1", "W2", "W3", "W4"], "oa_title": ["a", "b", "c", "d"], "oa_type": "article", "oa_doi": "", "oa_journal": "",
                        "gtra_class": ["uncertain", "not_tick", "tick_organism", "not_tick"],
                        "gtra_layer": ["uncertain", "excluded", "core", "excluded"],
                        "gtra_include": [False, False, True, False],
                        "gtra_status": ["agree", "agree", "agree", "inherited_version"],
                        "version_group": ["", "g1", "", "g1"]})
    merged = scr.drop(columns=["oa_title", "oa_type", "version_group"]).iloc[:3].copy()
    merged["gtra_decision_from"] = ["pass2", "v1abs", "v1"]
    merged.loc[0, ["gtra_class", "gtra_layer", "gtra_include"]] = ["tick_control", "core", True]
    merged.loc[1, ["gtra_class", "gtra_layer", "gtra_include"]] = ["pathogen_in_tick", "core", True]
    f = R.apply_final(scr, merged)
    assert list(f["gtra_class"]) == ["tick_control", "pathogen_in_tick", "tick_organism", "pathogen_in_tick"]
    assert f.loc[3, "gtra_decision_from"] == "inherited_v1abs"
    (tmp_path / "pass2").mkdir()
    merged.iloc[[1]][["oa_id", "gtra_class"]].to_parquet(tmp_path / "rescreen_new_abstracts.parquet")
    merged.iloc[[0]][["oa_id", "gtra_class"]].to_parquet(tmp_path / "pass2" / "pass2_decisions.parquet")
    assert R.check_final(f, tmp_path).empty
    assert len(R.check_final(scr, tmp_path)) == 2


def test_apply_human(tmp_path):
    import pandas as pd
    from gtra import rescreen as R
    f = pd.DataFrame({"oa_id": ["W1", "W2", "W3"], "oa_title": "x", "oa_type": "article", "oa_doi": "", "oa_journal": "",
                      "gtra_class": ["tick_organism", "tick_control", "tick_organism"], "gtra_layer": "core",
                      "gtra_include": True, "gtra_review": False, "gtra_decision_from": ["pass2", "pass2", "inherited_pass2"],
                      "gtra_status": ["agree", "agree", "inherited_version"], "version_group": ["g", "", "g"]})
    (tmp_path / "pass2").mkdir()
    pd.DataFrame({"oa_id": ["W1", "W2"], "your_class": ["not_tick", ""], "memo": ""}).to_excel(tmp_path / "pass2" / R.HUMAN_FILE, index=False)
    out = R.apply_human(f, tmp_path / "pass2" / R.HUMAN_FILE)
    assert list(out["gtra_class"]) == ["not_tick", "tick_control", "not_tick"]
    assert list(out["gtra_decision_from"]) == ["human", "pass2", "inherited_human"]
    assert not out.loc[0, "gtra_include"] and out.loc[0, "gtra_class_model"] == "tick_organism"
    bad = R.check_final(out, tmp_path)
    assert bad.empty
