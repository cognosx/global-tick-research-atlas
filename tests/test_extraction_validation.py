import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from gtra import extraction_validation as V


def test_verdict_wilson():
    assert [V.verdict(x) for x in ("Yes", "no.", "unsure", "", "partly right", "oui", "No, it is cited")] == \
        [1, 0, "unsure", None, "unsure", 1, 0]
    lo, hi = V.wilson(45, 50)
    assert 0.78 < lo < 0.8 and 0.95 < hi < 0.97


def test_load_score(tmp_path):
    p = tmp_path / "entities_pilot/fulltext_facts"; p.mkdir(parents=True)
    with pd.ExcelWriter(p / "facts_pilot_review.xlsx") as xw:
        pd.DataFrame({"oa_id": ["W1", "W1", "W2", "W3"], "n": [1, 2, 1, 1], "correct": ["yes", "no", "yes", ""],
                      "fix": ["", "n_tested is 40", "", ""]}).to_excel(xw, sheet_name="prevalence", index=False)
        pd.DataFrame({"oa_id": ["W4"], "correct": ["unsure"], "fix": ["missing second site"]}).to_excel(xw, sheet_name="sampling", index=False)
        pd.DataFrame({"how to fill": ["x"]}).to_excel(xw, sheet_name="instructions", index=False)
    q = tmp_path / "patents"; q.mkdir()
    pd.DataFrame({"family": ["a", "b", "c"], "kept": [True, True, False], "relevance": ["core", "pathogen", "none"],
                  "is_tick_patent": ["yes", "no", "yes"]}).to_excel(q / "patents_review.xlsx", index=False)
    D = V.load(tmp_path)
    T = V.score(D, by=("extractor",))
    f = T[T.extractor.str.startswith("facts")].iloc[0]
    assert (f.checked, f.yes, f.no, f.unsure, f.papers, f.missed_noted) == (4, 2, 1, 1, 2, 1)
    S = V.score(D, by=("extractor", "stratum"))
    pt = S[S.extractor.str.startswith("patents")].set_index("stratum")
    assert pt.loc["kept / core"].precision == 1 and pt.loc["moved_apart / none"].precision == 0   # a tick patent moved apart
    assert V.progress(D).left.sum() == 1 and len(V.errors(D)) == 4
    assert "precision 67%" in V.methods_text(T)
