"""
Accuracy of every extractor (the screening has its own module: validation.py) from the check sheets you filled by hand. No LLM, no API.

    SHEETS                       the check sheets: where they are (relative to PRE), the column you fill, the columns that
                                 split the results (strata), and what one row is
    verdict(x)                   yes / y / 1 / true / ok / correct -> 1; no / n / 0 / false / wrong -> 0;
                                 unsure / partly / ? -> "unsure"; empty -> not checked
    load(pre)                    all sheets found, one row per checked item (sheet tabs read, "instructions" skipped)
    score(df, by)                per extractor (and stratum): rows checked, yes, no, unsure, precision with a Wilson 95 %
                                 interval and a paper-level bootstrap 95 % interval (rows of one paper are not
                                 independent), papers, missed items you noted in 'fix', and "too few" below MIN_N
    progress(df)                 rows filled / rows to fill, per sheet
    errors(df)                   every 'no' with your fix: what to correct in the prompts / rules
    methods_text(table)          one sentence per extractor for the methods section

Precision = share of extracted items that are right. Recall needs items the extractor missed: the sheets catch some
(a 'fix' that says missing / not extracted / omitted), counted as missed_noted; a full recall estimate needs a sample
of papers read from start to end (not built here).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import screen_llm as G

MIN_N = 50

SHEETS = [
    # extractor, notebook, path under PRE, column to fill, strata, one row is
    {"extractor": "full-text items (gained / lost vs abstract)", "nb": "11",
     "path": "entities_pilot/fulltext_pilot/fulltext_pilot_review.xlsx", "judge": "correct",
     "by": ["field", "change"], "row": "item gained or lost with the full text"},
    {"extractor": "organism roles (left out / unclear)", "nb": "11",
     "path": "entities_pilot/fulltext_pilot/organism_roles_review.xlsx", "judge": "correct",
     "by": ["field", "change"], "row": "organism left out or unclear"},
    {"extractor": "facts (prevalence, sampling, infestation, lab work, control)", "nb": "12",
     "path": "entities_pilot/fulltext_facts/facts_pilot_review.xlsx", "judge": "correct",
     "by": ["sheet"], "row": "fact row"},
    {"extractor": "occurrence records", "nb": "14",
     "path": "entities_pilot/occurrence_pilot/occurrence_review.xlsx", "judge": "correct",
     "by": ["status", "stage"], "row": "occurrence record"},
    {"extractor": "claims (first records, new species...)", "nb": "16",
     "path": "entities_pilot/claims_pilot/claims_review.xlsx", "judge": "correct",
     "by": ["kind", "claim_type", "type"], "row": "claim"},
    {"extractor": "funding and equity (authors, study countries, funders)", "nb": "17",
     "path": "funding_equity/equity_funding_review.xlsx", "judge": "correct",
     "by": [], "row": "paper"},
    {"extractor": "sequence accessions (own / cited)", "nb": "18",
     "path": "sequences_resistance/sequences_review.xlsx", "judge": "correct",
     "by": ["role_final"], "row": "paper x role"},
    {"extractor": "research gaps", "nb": "19",
     "path": "entities_pilot/gaps_quality_pilot/gaps_review.xlsx", "judge": "correct",
     "by": ["topic", "status"], "row": "gap"},
    {"extractor": "clinical cases", "nb": "20",
     "path": "entities_pilot/clinical_pilot/clinical_review.xlsx", "judge": "correct",
     "by": ["condition", "design"], "row": "case"},
    {"extractor": "full run: fresh random sample (all extractors)", "nb": "32",
     "path": "fulltext_full/fresh_check/fresh_check.xlsx", "judge": "ok",
     "by": ["sheet", "parser"], "row": "extracted row (or coordinate point)"},
    {"extractor": "patents (tick relevance)", "nb": "25",
     "path": "patents/patents_review.xlsx", "judge": "is_tick_patent",
     "by": ["relevance"], "row": "patent family", "against": "kept"},
]

_YES = {"yes", "y", "1", "true", "ok", "correct", "right", "oui", "x"}
_NO = {"no", "n", "0", "false", "wrong", "non", "incorrect"}
_UNSURE = {"unsure", "?", "partly", "partial", "maybe", "unclear", "not sure", "na", "n/a"}
_MISSED = re.compile(r"miss|not extracted|omitted|forgot|absent from|manqu|oubli", re.I)


def verdict(x):
    s = G.S(x).strip().lower().rstrip(".")
    if not s or s == "nan":
        return None
    if s in _YES:
        return 1
    if s in _NO:
        return 0
    if s in _UNSURE or s.startswith(("unsure", "partly", "partial")):
        return "unsure"
    if s.startswith(("yes", "oui")):
        return 1
    if s.startswith(("no ", "no,", "no-", "non ")):
        return 0
    return "unsure"


def _read(path: Path, spec: dict) -> pd.DataFrame:
    out = []
    xl = pd.ExcelFile(path)
    for sh in xl.sheet_names:
        if sh.lower().startswith("instruction"):
            continue
        d = pd.read_excel(xl, sheet_name=sh, dtype=str).fillna("")
        if spec["judge"] not in d:
            continue
        d["sheet"] = sh
        out.append(d)
    if not out:
        return pd.DataFrame()
    d = pd.concat(out, ignore_index=True)
    d["v"] = d[spec["judge"]].map(verdict)
    if spec.get("against"):                       # patents: the label says what it IS; right = label agrees with kept
        kept = d[spec["against"]].astype(str).str.lower().isin(["true", "1", "yes"])
        is_t = d["v"]
        d["v"] = [x if x in (None, "unsure") else int(bool(x) == k) for x, k in zip(is_t, kept)]
        d["sheet"] = np.where(kept, "kept", "moved_apart")
    fixcol = "fix" if "fix" in d else ("note" if "note" in d else None)
    d["fix_text"] = d[fixcol] if fixcol else ""
    d["missed_noted"] = d.fix_text.astype(str).str.contains(_MISSED)
    d["extractor"], d["nb"], d["row_is"] = spec["extractor"], spec["nb"], spec["row"]
    d["stratum"] = d.apply(lambda r: " / ".join(G.S(r[c]) for c in spec["by"] if c in d and G.S(r[c])), axis=1) \
        if spec["by"] else ""
    if "sheet" in spec["by"] or spec.get("against"):
        d["stratum"] = d["sheet"] + np.where(d["stratum"].ne("") & d["stratum"].ne(d["sheet"]), " / " + d["stratum"], "")
    if "oa_id" not in d:
        d["oa_id"] = d.index.astype(str)
    return d


def load(pre, sheets=SHEETS, extra: list[dict] | None = None) -> pd.DataFrame:
    pre = Path(pre)
    rows = []
    for spec in list(sheets) + list(extra or []):
        p = pre / spec["path"]
        if p.exists():
            d = _read(p, spec)
            if len(d):
                rows.append(d)
    keep = ["extractor", "nb", "row_is", "sheet", "stratum", "oa_id", "v", "fix_text", "missed_noted"]
    return pd.concat([d[keep] for d in rows], ignore_index=True) if rows else pd.DataFrame(columns=keep)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def cluster_boot(d: pd.DataFrame, reps: int = 1000, seed: int = 1) -> tuple[float, float]:
    """95 % interval of precision resampling papers (all checked rows of a paper together)."""
    g = d.groupby("oa_id").v.agg(["sum", "size"])
    if len(g) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    s, n = g["sum"].to_numpy(float), g["size"].to_numpy(float)
    idx = rng.integers(0, len(g), size=(reps, len(g)))
    est = s[idx].sum(1) / n[idx].sum(1)
    return (float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975)))


def score(df: pd.DataFrame, by=("extractor",), reps: int = 1000) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        chk = g[g.v.notna()]
        bi = chk[chk.v.isin([0, 1])].assign(v=lambda x: x.v.astype(int))
        k, n = int(bi.v.sum()), len(bi)
        lo, hi = wilson(k, n)
        blo, bhi = cluster_boot(bi, reps) if n else (float("nan"), float("nan"))
        out.append({**dict(zip(by, key)), "nb": g.nb.iloc[0], "rows": len(g), "checked": len(chk), "yes": k, "no": n - k,
                    "unsure": int((chk.v == "unsure").sum()), "papers": bi.oa_id.nunique(),
                    "precision": round(k / n, 3) if n else float("nan"),
                    "wilson_low": round(lo, 3), "wilson_high": round(hi, 3),
                    "paper_boot_low": round(blo, 3), "paper_boot_high": round(bhi, 3),
                    "missed_noted": int(g.missed_noted.sum()), "too_few": n < MIN_N})
    return pd.DataFrame(out)


def progress(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["nb", "extractor"])
    t = pd.DataFrame({"rows": g.size(), "filled": g.v.apply(lambda s: s.notna().sum())})
    t["left"] = t.rows - t.filled
    t["done"] = (t.filled / t.rows).round(2)
    return t.reset_index().sort_values("nb")


def errors(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.v.eq(0) | df.missed_noted][["nb", "extractor", "stratum", "oa_id", "fix_text"]].sort_values(["nb", "stratum"])


def methods_text(table: pd.DataFrame) -> str:
    lines = []
    for r in table.itertuples(index=False):
        if not r.checked:
            continue
        ci = (f"{r.paper_boot_low:.0%}-{r.paper_boot_high:.0%}" if not math.isnan(r.paper_boot_low)
              else f"{r.wilson_low:.0%}-{r.wilson_high:.0%}")
        lines.append(f"{r.extractor} (notebook {r.nb}): {r.yes + r.no} items checked by hand in {r.papers} papers; "
                     f"precision {r.precision:.0%} (95% CI {ci})" + (f"; {r.unsure} unsure" if r.unsure else "")
                     + ("; too few checked for a firm figure" if r.too_few else "") + ".")
    return "\n".join(lines)
