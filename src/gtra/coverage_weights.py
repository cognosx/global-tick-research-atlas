"""
Is the full-text subset like the whole corpus, and weights that make it so. No LLM, no API.

Everything extracted from full texts (facts, sequences, occurrences, gaps, clinical cases...) covers only the papers
with a parsed full text. If that subset over-represents some regions, decades or journals, a share computed on it
is biased. This module measures the gap and builds post-stratification weights.

    coverage_table(df, flag, covariates)
                             per covariate level: papers, with full text, share, ratio to the overall share; per
                             covariate: spread (max - min share over levels with >= 50 papers), chi-square p, Cramer's V
    poststrat_weights(df, flag, strata, min_cell, trim)
                             weight of a full-text paper = papers in its cell / full-text papers in its cell. Cells
                             with fewer than min_cell full texts are merged by dropping the last stratum variable
                             (then the next...). Weights are trimmed at the `trim` quantile and rescaled so that they sum
                             to the number of papers. Returns (weights, cell used, level of merging)
    kish_ess(w)              effective sample size of the weighted full-text subset
    balance(df, flag, w, covariates)
                             share of each level in the corpus, in the full-text subset without and with weights, and
                             the standardised difference (|d| < 0.1 = balanced)
    compare(df, flag, w, outcome, by)
                             an outcome's mean among full-text papers, without and with weights (overall and by group)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _lvl(s: pd.Series) -> pd.Series:
    out = s.astype(object).where(s.notna(), "unknown").map(str)
    return out.replace({"": "unknown", "nan": "unknown", "<NA>": "unknown", "None": "unknown"}).astype(object)


def coverage_table(df: pd.DataFrame, flag: str, covariates, min_n: int = 50) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall = df[flag].mean()
    rows, summ = [], []
    for c in covariates:
        if c not in df:
            continue
        lv = _lvl(df[c])
        t = df.assign(_lv=lv).groupby("_lv")[flag].agg(papers="size", with_fulltext="sum").reset_index().rename(columns={"_lv": "level"})
        t["share"] = t.with_fulltext / t.papers
        t["ratio_to_overall"] = t.share / overall if overall else np.nan
        t.insert(0, "covariate", c)
        rows.append(t)
        big = t[t.papers >= min_n]
        p, v = _chi2(t)
        summ.append({"covariate": c, "levels": len(t), "spread": round(big.share.max() - big.share.min(), 3) if len(big) > 1 else 0.0,
                     "lowest": big.sort_values("share").level.iloc[0] if len(big) else "",
                     "highest": big.sort_values("share").level.iloc[-1] if len(big) else "",
                     "chi2_p": p, "cramers_v": v})
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(),
            pd.DataFrame(summ).sort_values("spread", ascending=False).reset_index(drop=True))


def _chi2(t: pd.DataFrame) -> tuple[float, float]:
    obs = np.vstack([t.with_fulltext.to_numpy(float), (t.papers - t.with_fulltext).to_numpy(float)])
    obs = obs[:, obs.sum(0) > 0]
    n = obs.sum()
    if obs.shape[1] < 2 or n == 0 or (obs.sum(1) == 0).any():
        return (float("nan"), float("nan"))
    exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / n
    chi = float(((obs - exp) ** 2 / exp).sum())
    dof = obs.shape[1] - 1
    try:
        from scipy.stats import chi2
        p = float(chi2.sf(chi, dof))
    except Exception:
        p = float("nan")
    return (p, round(math.sqrt(chi / n), 3))


def poststrat_weights(df: pd.DataFrame, flag: str, strata, min_cell: int = 20, trim: float = 0.99):
    d = df.copy()
    strata = [s for s in strata if s in d]
    for s in strata:
        d[s] = _lvl(d[s])
    ft = d[flag].astype(bool)
    cell = pd.Series(index=d.index, dtype=object)
    level = pd.Series(len(strata), index=d.index)
    todo = pd.Series(True, index=d.index)
    for k in range(len(strata), -1, -1):
        keys = strata[:k]
        key = d[keys].astype(str).agg(" | ".join, axis=1) if keys else pd.Series("all", index=d.index)
        n_ft = ft.groupby(key).transform("sum")
        ok = todo & ((n_ft >= min_cell) | (k == 0))
        cell[ok], level[ok] = key[ok], k
        todo &= ~ok
    big = d.assign(_c=cell.values).groupby("_c")
    w = (big[flag].transform("size") / big[flag].transform(lambda s: max(int(s.sum()), 1))).where(ft, 0.0).astype(float)
    if trim and ft.any():
        cap = float(w[ft].quantile(trim))
        w = w.clip(upper=cap)
    if w.sum() > 0:
        w = w * len(d) / w.sum()
    return w, cell, level


def kish_ess(w) -> float:
    w = np.asarray(w, float)
    w = w[w > 0]
    return float(w.sum() ** 2 / (w ** 2).sum()) if len(w) else 0.0


def _sd(p1, p0):
    s = math.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
    return (p1 - p0) / s if s > 0 else 0.0


def balance(df: pd.DataFrame, flag: str, w, covariates) -> pd.DataFrame:
    ft = df[flag].astype(bool)
    w = pd.Series(np.asarray(w, float), index=df.index)
    out = []
    for c in covariates:
        if c not in df:
            continue
        lv = _lvl(df[c])
        for v in lv.unique():
            x = lv.eq(v)
            pc = x.mean()
            pu = x[ft].mean() if ft.any() else np.nan
            pw = (w[ft] * x[ft]).sum() / w[ft].sum() if w[ft].sum() > 0 else np.nan
            out.append({"covariate": c, "level": v, "corpus": round(pc, 4), "fulltext": round(pu, 4),
                        "fulltext_weighted": round(pw, 4), "std_diff_before": round(_sd(pu, pc), 3),
                        "std_diff_after": round(_sd(pw, pc), 3)})
    return pd.DataFrame(out)


def compare(df: pd.DataFrame, flag: str, w, outcome: str, by: str | None = None) -> pd.DataFrame:
    d = df.assign(_w=np.asarray(w, float))
    d = d[d[flag].astype(bool) & d[outcome].notna()]
    d["_y"] = pd.to_numeric(d[outcome], errors="coerce").astype(float)
    d = d[d._y.notna()]
    groups = [("all", d)] + ([(g, x) for g, x in d.groupby(_lvl(d[by]))] if by else [])
    out = []
    for g, x in groups:
        sw = x._w.sum()
        out.append({"group": g, "papers": len(x), "unweighted": round(x._y.mean(), 4) if len(x) else np.nan,
                    "weighted": round((x._w * x._y).sum() / sw, 4) if sw > 0 else np.nan})
    t = pd.DataFrame(out)
    t["difference"] = (t.weighted - t.unweighted).round(4)
    t.insert(0, "outcome", outcome)
    return t
