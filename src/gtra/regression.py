"""
Regression set for the full-text prompts: ~30 short synthetic snippets (tests/regression/cases.json), each modelled
on a case found in the audits of notebooks 11 and 12, with the answer a correct extraction must give. Every new
entities or facts prompt must pass them before a pilot run: this would have caught the v5 regression (species
identified by sequence identity dropped) for the price of a few calls.

    load_cases(kind)                    'entities' or 'facts'
    records(cases)                      the records message_ft / message_facts send (oa_id carries a text hash)
    score_entities(cases, answers)      one row per check: passed or not, what was returned
    score_facts(cases, answers)
    run(kind, cache_dir=None, ...)      calls the LLM (cached), scores, prints the pass rate
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from . import screen_llm as G

CASES = Path(__file__).resolve().parents[2] / "tests" / "regression" / "cases.json"


def load_cases(kind: str | None = None, path: Path | str = CASES) -> list[dict]:
    cs = json.loads(Path(path).read_text(encoding="utf-8"))["cases"]
    return [c for c in cs if kind is None or c["kind"] == kind]


def _oa_id(c: dict) -> str:
    body = json.dumps(c["record"], sort_keys=True) if "record" in c else c["title"] + c["abstract"] + c["text"]
    h = hashlib.sha1(body.encode()).hexdigest()[:8]
    return f"REG-{c['id']}-{h}"                    # a changed snippet gets a new cache key


def records(cases: list[dict]) -> pd.DataFrame:
    """One record per case; a case with a "record" (funder passes) gives its fields as they are."""
    return pd.DataFrame([{"oa_id": _oa_id(c), "case": c["id"], **c["record"]} if "record" in c else
                         {"oa_id": _oa_id(c), "case": c["id"], "oa_title": c["title"], "abstract": c["abstract"],
                          "kw_author": "", "full_text": c["text"]} for c in cases])


def _n(x) -> str:
    import unicodedata
    x = unicodedata.normalize("NFKD", G.S(x)).encode("ascii", "ignore").decode().lower()
    x = re.sub(r"\b(s\.?\s?l\.?|sensu lato|sp|spp|strain \w+|genotype|novel|like endosymbionts?)\b", " ", x)
    return re.sub(r"[^a-z0-9]+", " ", x).strip()


def same(expected: str, got: str) -> bool:
    """Name match: equal after normalising, or genus initial + same epithet ('R. raoultii' = 'Rickettsia raoultii'),
    or for a one-word expected name (a genus, 'CCHFV'), that word in the returned name."""
    e, g = _n(expected), _n(got)
    if not e or not g:
        return False
    if e == g:
        return True
    ew, gw = e.split(), g.split()
    if len(ew) == 1:
        return ew[0] in gw
    if len(gw) >= 2 and ew[-1] == gw[-1] and ew[0][0] == gw[0][0] and (len(ew[0]) == 1 or len(gw[0]) == 1 or ew[0] == gw[0]):
        return True
    return False


ALIASES = {"cchfv": ["crimean congo hemorrhagic fever virus", "crimean congo haemorrhagic fever virus",
                     "crimean congo hemorrhagic fever orthonairovirus"]}


def _match(expected: str, items: list[str]) -> list[str]:
    names = [expected] + ALIASES.get(_n(expected), [])
    for k, v in ALIASES.items():
        if _n(expected) in v:
            names.append(k)
    return [i for i in items if any(same(n, i) for n in names)]


def _items(o: dict, field: str) -> list[str]:
    o = o or {}
    det = (o.get("detail") or {}).get(field)
    out = [G.S(x) for x in o.get(field) or [] if not isinstance(x, dict)]
    if field == "tick_mentions":
        out += [G.S(x) for x in o.get("tick_taxa") or []]
    for d in det if isinstance(det, list) else []:
        if isinstance(d, dict):
            out += [G.S(d.get("as_written")), G.S(d.get("en"))]
    return [x for x in dict.fromkeys(out) if x]


def score_entities(cases: list[dict], answers: dict) -> pd.DataFrame:
    """answers: {oa_id: validated object} (validate_ft already applied: only the included roles are in the fields)."""
    rows = []
    for c in cases:
        o = answers.get(_oa_id(c))
        for ch in c["checks"]:
            got = _items(o, ch["field"]) if o else []
            for name in ch.get("include", []):
                m = _match(name, got)
                rows.append({"case": c["id"], "why": c["why"], "check": f"{ch['field']} includes {name}",
                             "passed": bool(o) and bool(m), "got": "; ".join(got) if o else "(no answer)"})
            for name in ch.get("exclude", []):
                m = _match(name, got)
                rows.append({"case": c["id"], "why": c["why"], "check": f"{ch['field']} excludes {name}",
                             "passed": bool(o) and not m, "got": "; ".join(m) if o else "(no answer)"})
    return pd.DataFrame(rows, columns=["case", "why", "check", "passed", "got"])


def _fits(rec: dict, cond: dict) -> bool:
    for k, v in cond.items():
        if k.endswith("≈"):                         # number within 0.01 (coordinates)
            x = rec.get(k[:-1])
            if x is None or abs(float(x) - float(v)) > 0.01:
                return False
            continue
        if k.endswith("~"):
            if _n(v) not in _n(rec.get(k[:-1])):
                return False
        elif isinstance(v, list):
            if rec.get(k) not in v:
                return False
        elif rec.get(k) != v:
            return False
    return True


def _get(o: dict, path: str):
    x = o
    for p in path.rstrip("~").split("."):
        x = (x or {}).get(p) if isinstance(x, dict) else None
    return x


def score_facts(cases: list[dict], answers: dict) -> pd.DataFrame:
    rows = []
    for c in cases:
        o = answers.get(_oa_id(c))
        for ch in c["checks"]:
            if "path" in ch:
                v = _get(o, ch["path"]) if o else None
                if "nonempty" in ch:
                    ok, label = bool(v) == ch["nonempty"], f"{ch['path']} non-empty"
                elif ch["path"].endswith("~"):
                    ok, label = _n(ch["equals"]) in _n(v), f"{ch['path'][:-1]} contains {ch['equals']}"
                else:
                    ok, label = v == ch["equals"], f"{ch['path']} = {ch['equals']}"
                got = json.dumps(v, ensure_ascii=False)
            else:
                recs = (o or {}).get(ch["in"]) or []
                cond = ch.get("has") or ch.get("none")
                hit = [r for r in recs if _fits(r, cond)]
                ok = bool(hit) if "has" in ch else not hit
                label = f"{ch['in']} {'has' if 'has' in ch else 'has no'} {cond}"
                keys = [k.rstrip("~≈") for k in cond]
                got = " | ".join(json.dumps({k: r.get(k) for k in keys}, ensure_ascii=False) for r in (hit or recs)[:6])
            rows.append({"case": c["id"], "why": c["why"], "check": label, "passed": bool(o) and ok,
                         "got": got if o else "(no answer)"})
    return pd.DataFrame(rows, columns=["case", "why", "check", "passed", "got"])


def run(kind: str, cache_dir=None, provider: str = "gpt_6_luna", version: str | None = None,
        local_cache: str = "/content/gtra_regression_cache.jsonl", call: bool = True) -> pd.DataFrame:
    """Runs the regression cases through the current prompt of notebook 11 (kind='entities') or 12 ('facts').
    Answers are cached under '<version>-regression'. call=False only reads the cache."""
    from . import llm_label as LL
    if kind == "entities":
        from . import fulltext_extract as M
        prompt, msg, val, ver, score = M.FT_PROMPT, M.message_ft, M.validate_ft, version or M.FT_VERSION, score_entities
    elif kind == "facts":
        from . import fulltext_facts as M
        prompt, msg, val, ver, score = M.FACTS_PROMPT, M.message_facts, M.validate_facts, version or M.FACTS_VERSION, score_facts
    elif kind == "claims":
        from . import fulltext_claims as M
        prompt, msg, val, ver, score = M.CLAIMS_PROMPT, M.message_claims, M.validate_claims, version or M.CLAIMS_VERSION, score_facts
    elif kind == "clinical":
        from . import fulltext_clinical as M
        prompt, msg, val, ver, score = M.CLIN_PROMPT, M.message_clinical, M.validate_clinical, version or M.CLIN_VERSION, score_facts
    elif kind == "gaps":
        from . import fulltext_gaps as M
        prompt, msg, val, ver, score = M.GAPS_PROMPT, M.message_gaps, M.validate_gaps, version or M.GAPS_VERSION, score_facts
    elif kind in ("funder_type", "funder_pick", "funding_sentences"):
        from . import funding_llm as M
        prompt, msg, val, ver = {"funder_type": (M.TYPE_PROMPT, M.message_type, M.validate_type, M.TYPE_VERSION),
                                 "funder_pick": (M.PICK_PROMPT, M.message_pick, M.validate_pick, M.PICK_VERSION),
                                 "funding_sentences": (M.SENT_PROMPT, M.message_sent, M.validate_sent, M.SENT_VERSION)}[kind]
        ver, score = version or ver, score_facts
    else:
        from . import fulltext_occurrence as M
        prompt, msg, val, ver, score = M.OCC_PROMPT, M.message_occ, M.validate_occ, version or M.OCC_VERSION, score_facts
    cases = load_cases(kind)
    recs = records(cases)
    key = ver + "-regression"
    if call:
        LL.extract(recs, prompt, msg, val, key, cache_dir=cache_dir, providers=(provider,), batch=1, local_cache=local_cache)
    ans = LL.cached_answers(recs, key, cache_dir, provider=provider, local_cache=local_cache)[provider]
    ans = {r.oa_id: ans.get(G.short_id(r.oa_id)) or ans.get(r.oa_id) for r in recs.itertuples()}
    if kind in ("facts", "occurrence", "claims", "gaps", "clinical", "funder_type", "funder_pick", "funding_sentences"):          # cached answers get today's validator rules (no cost)
        ans = {k: val(v) for k, v in ans.items() if v}
    if kind == "entities":                       # same clean-up and second look as notebook 11 cell 7 (no cost)
        ans = {k: M.clean(v) for k, v in ans.items() if v}
        ans = M.reapply_roles({k: v for k, v in ans.items() if v},
                              dict(zip(recs.oa_id, recs.oa_title + "\n" + recs.abstract + "\n" + recs.full_text)))
    out = score(cases, {k: v for k, v in ans.items() if v})
    print(f"{kind} regression ({ver}): {out.passed.sum()}/{len(out)} checks passed, "
          f"{out.groupby('case').passed.all().sum()}/{len(cases)} cases fully passed")
    return out
