import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from gtra import coverage_weights as CW


def _corpus(n=4000, seed=0):
    r = np.random.default_rng(seed)
    inc = r.choice(["high", "lmic"], n, p=[0.6, 0.4])
    dec = r.choice([2000, 2010, 2020], n)
    p = np.where(inc == "high", 0.7, 0.3) * np.where(dec == 2020, 1.2, 0.8)
    ft = r.random(n) < np.clip(p, 0, 1)
    y = (r.random(n) < np.where(inc == "lmic", 0.2, 0.6)).astype(int)      # outcome differs by region
    return pd.DataFrame({"study_income": inc, "decade": dec, "has_ft": ft, "y": y})


def test_coverage_and_weights():
    d = _corpus()
    lv, sm = CW.coverage_table(d, "has_ft", ["study_income", "decade", "missing_col"])
    assert sm.iloc[0].covariate == "study_income" and sm.iloc[0].spread > 0.3 and sm.iloc[0].chi2_p < 1e-6
    w, cell, level = CW.poststrat_weights(d, "has_ft", ["study_income", "decade"], min_cell=20)
    assert (w[~d.has_ft] == 0).all() and abs(w.sum() - len(d)) < 1e-6 and level.max() == 2
    b = CW.balance(d, "has_ft", w, ["study_income"])
    assert b.std_diff_before.abs().max() > 0.3 and b.std_diff_after.abs().max() < 0.05
    c = CW.compare(d, "has_ft", w, "y", by="study_income")
    true = d.y.mean()
    a = c[c.group.eq("all")].iloc[0]
    assert abs(a.weighted - true) < abs(a.unweighted - true)
    assert 0 < CW.kish_ess(w) <= d.has_ft.sum()


def test_small_cells_merge():
    d = _corpus(300, 1)
    d.loc[d.index[:5], "study_income"] = "rare"
    w, cell, level = CW.poststrat_weights(d, "has_ft", ["study_income", "decade"], min_cell=20)
    assert (level[d.study_income.eq("rare")] < 2).all()
