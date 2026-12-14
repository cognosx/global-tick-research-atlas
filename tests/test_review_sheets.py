"""Second-coder sheet and fresh full-run sample (no network)."""
import pandas as pd
from openpyxl import Workbook

from gtra import review_sheets as RS


def _coder1(tmp_path):
    p = tmp_path / "c1.xlsx"
    wb = Workbook(); ws = wb.active; ws.title = "coding"
    ws.append(["record_no", "oa_id", "year", "title", "abstract", "class"])
    classes = ["tick_organism", "not_tick", "disease_only", "pathogen_in_tick"] * 10
    for i, c in enumerate(classes, start=1):
        ws.append([i, f"W{i}", 2020, f"title {i}", "[no abstract]" if i % 5 == 0 else f"abs {i}", c])
    k = wb.create_sheet("key_do_not_open"); k.append(["record_no", "oa_id", "_stratum", "_weight"])
    for i in range(1, 41):
        k.append([i, f"W{i}", "a" if i <= 30 else "b", 2.0])
    wb.save(p)
    return p


def test_second_coder(tmp_path):
    p1 = _coder1(tmp_path)
    s = RS.second_coder_sample(p1, n=20)
    assert len(s) == 20 and set(s._stratum.value_counts().items()) == {("a", 15), ("b", 5)}
    assert "class" not in s.columns and s.coding_abstract.str.contains("no abstract").sum() == 0
    p2 = RS.write_second_sheet(s, tmp_path / "c2.xlsx")
    c2 = pd.read_excel(p2, sheet_name="coding")
    assert c2["class"].isna().all() and set(pd.read_excel(p2, sheet_name="key_do_not_open").columns) >= {"_stratum", "coder1_record_no"}
    # coder 2 agrees except on two records, one of which flips include / exclude
    c1 = pd.read_excel(p1, sheet_name="coding").set_index("oa_id")["class"]
    from openpyxl import load_workbook
    wb = load_workbook(p2); ws = wb["coding"]
    for row in ws.iter_rows(min_row=2):
        w = row[1].value
        row[5].value = c1[w]
    ws.cell(2, 6).value = "not_tick" if c1[ws.cell(2, 2).value] != "not_tick" else "tick_organism"
    wb.save(p2)
    a = RS.agreement(p1, p2)
    k = a["kappa"].set_index("level")
    assert k.loc["include / exclude", "records"] == 20 and 0.6 < k.loc["class (9 classes)", "kappa"] < 1
    assert len(a["disagreements"]) == 1


def test_fresh(tmp_path):
    papers = pd.DataFrame({"oa_id": [f"W{i}" for i in range(50)], "parser": ["jats"] * 40 + ["grobid"] * 10})
    s = RS.draw_fresh(papers, exclude={"W0", "W1"}, n=10)
    assert len(s) == 10 and "W0" not in set(s.oa_id) and (s.parser == "grobid").sum() == 2
    ids = list(s.oa_id)
    prev = pd.DataFrame({"oa_id": ids * 3, "n": list(range(30)), "pathogen": "Rickettsia", "n_tested": 10,
                         "evidence": "x" * 900})
    occ = pd.DataFrame({"oa_id": ids[:2] + ["W45"], "n": [1, 2, 3], "species": "I. ricinus", "place": "p", "country": "FR",
                        "lat": [45.1, 46.0, 47.0], "lon": [2.0, 3.0, 4.0], "evidence": "e"})
    sh = RS.fresh_sheets(s, {"prevalence": prev}, occ=occ, doi={ids[0]: "10.1/x"}, cap=2, coord_papers=3)
    assert len(sh["prevalence"]) == 20 and sh["prevalence"].evidence.str.len().max() == 500
    assert list(sh["prevalence"].columns[:4]) == ["ok", "oa_id", "parser", "link"]
    assert len(sh["coordinates"]) == 3 and sh["coordinates"]["map"].str.contains("maps").all()
    f = RS.write_workbook(tmp_path / "fresh.xlsx", sh)
    d = pd.read_excel(f, sheet_name="prevalence", dtype=str).fillna("")
    d.loc[0, "ok"] = "y"
    with pd.ExcelWriter(f, engine="openpyxl", mode="a", if_sheet_exists="replace") as xw:
        d.to_excel(xw, sheet_name="prevalence", index=False)
    RS.write_workbook(f, sh)                                        # rebuilt: the answer is kept
    assert pd.read_excel(f, sheet_name="prevalence", dtype=str).fillna("").ok.tolist().count("y") == 1
