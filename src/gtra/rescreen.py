"""
Second pass for records the first screen left "uncertain" (gtra-screen-v1-pass2).

Why they were uncertain: in the 2026-11-26 run all 968 are records where gpt-6-luna said
"uncertain" (521 uncertain for both models). Most have a short title and no abstract.
In the validation sample, 16 of the 39 uncertain records were tick research
("Ticks and Lyme disease", "Should we be afraid of ticks") and 23 were not.

What pass 2 changes
  1. more text: abstracts from Crossref and Semantic Scholar by DOI, when OpenAlex and
     PubMed had none (fetch_extra_abstracts; cached to a parquet)
  2. more context in the message: journal, OpenAlex type, language, MeSH, topic
  3. a prompt that must commit to a class when the title is enough; "uncertain" only
     when no field names ticks, a tick taxon, a tick-borne pathogen/disease or an acaricide
  Same classes, same two models, same tie-break, separate cache version: pass 1 answers
  are untouched.

Gate: run on the uncertain records of the validation sample first, score against the
final human labels (score_pass2), then run the rest.
"""
from __future__ import annotations

import re
import sys
import time

import numpy as np
import pandas as pd

from . import screen_llm as G

PASS2_VERSION = "gtra-screen-v1-pass2"

PASS2_FIELDS = [("JOURNAL", "oa_journal"), ("OPENALEX TYPE", "oa_type"), ("LANGUAGE", "oa_language"),
                ("MESH", "oa_mesh"), ("TOPIC", "oa_topic")]

PASS2_RULES = """

=== SECOND PASS: THESE RECORDS WERE LEFT "UNCERTAIN" BEFORE ===
Most have a short title and little or no abstract. You MUST commit to the most likely class
when the title, abstract, keywords, MeSH, topic or journal give any signal. Translate
non-English titles first. Use these defaults when details are missing:
- The title names ticks or a tick genus/species as the subject, with no other detail -> tick_organism.
- The title says ticks ON hosts (cattle, dogs, people, wildlife), infestation, burden -> host_infestation.
- The title names a pathogen together with ticks (in, from, carried by ticks) -> pathogen_in_tick.
- The title names acaricides, repellents, tick control or resistance -> tick_control.
- Saliva, salivary, gland, gene, protein, cell line of a tick -> tick_derived.
- Knowledge, attitudes or practices about ticks or tick protection -> tick_organism.
- The title names ONLY a tick-borne disease or pathogen, with nothing about ticks -> disease_only.
- Mites, other meanings of "tick", or a topic unrelated to ticks -> not_tick.
- A journal about ticks or acarology (e.g. "Ticks and Tick-borne Diseases",
  "Experimental and Applied Acarology") is a signal toward a tick class, not proof.
Use "uncertain" ONLY when no field names ticks, a tick taxon, a tick-borne pathogen or
disease, or an acaricide. When you commit on thin evidence, set confidence to "low".
For "evidence", copy a verbatim span from the TITLE when there is no abstract."""

PASS2_PROMPT = G.SYSTEM_PROMPT + PASS2_RULES


def select_uncertain(codes: pd.DataFrame) -> pd.DataFrame:
    """Consensus 'uncertain' + failed calls from pass 1."""
    return codes[(codes["gtra_class"] == "uncertain") | (codes["gtra_status"] == "failed")
                 | codes["gtra_class"].isna()].copy()


# --------------------------------------------------------------------------- more text
_TAG = re.compile(r"<[^>]+>")


def _clean_abs(t: str) -> str:
    t = _TAG.sub(" ", G.S(t))
    t = re.sub(r"^\s*(abstract|résumé|resumen|resumo)\s*[:.]?\s*", "", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip()


def fetch_extra_abstracts(dois, email: str = "cognosxx@gmail.com", s2_key: str | None = None,
                          pause: float = 0.12) -> pd.DataFrame:
    """Crossref first, then Semantic Scholar (abstract, else TLDR). One row per DOI found."""
    import requests
    sess = requests.Session()
    sess.headers["User-Agent"] = f"GTRA/1.0 (mailto:{email})"
    out = []
    dois = [d for d in dict.fromkeys(G.S(x).lower().replace("https://doi.org/", "").strip() for x in dois)
            if d.startswith("10.")]
    for k, d in enumerate(dois):
        txt, src = "", ""
        try:
            r = sess.get(f"https://api.crossref.org/works/{d}", timeout=30)
            if r.ok:
                txt = _clean_abs(r.json().get("message", {}).get("abstract", ""))
                src = "crossref" if len(txt) >= 50 else ""
        except Exception:
            pass
        time.sleep(pause)
        if len(txt) < 50:
            try:
                h = {"x-api-key": s2_key} if s2_key else {}
                r = sess.get(f"https://api.semanticscholar.org/graph/v1/paper/DOI:{d}",
                             params={"fields": "abstract,tldr"}, headers=h, timeout=30)
                if r.status_code == 429:
                    time.sleep(3)
                elif r.ok:
                    j = r.json()
                    txt = _clean_abs(j.get("abstract") or "")
                    src = "semanticscholar" if len(txt) >= 50 else ""
                    if not src and (j.get("tldr") or {}).get("text"):
                        txt, src = "TLDR: " + j["tldr"]["text"], "semanticscholar_tldr"
            except Exception:
                pass
            time.sleep(1.05 if not s2_key else pause)
        if src:
            out.append({"doi": d, "abstract": txt, "abstract_from": src})
        if k % 100 == 0:
            print(f"[abstracts] {k + 1:,}/{len(dois):,} DOIs -> {len(out):,} found", file=sys.stderr)
    return pd.DataFrame(out, columns=["doi", "abstract", "abstract_from"])


def attach_extra_abstracts(df: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """Fill coding_abstract where it is empty, keep the source."""
    out = df.copy()
    if extra is None or extra.empty:
        return out
    key = out["oa_doi"].fillna("").str.lower().str.replace("https://doi.org/", "", regex=False).str.strip()
    ab = key.map(dict(zip(extra["doi"], extra["abstract"])))
    fr = key.map(dict(zip(extra["doi"], extra["abstract_from"])))
    use = out["coding_abstract"].fillna("").str.len().lt(50) & ab.notna()
    out.loc[use, "coding_abstract"] = ab[use]
    out.loc[use, "coding_abstract_from"] = fr[use]
    out["screen_input"] = np.where(out["coding_abstract"].fillna("").str.len() > 0,
                                   "title_abstract", "title_only")
    print(f"extra abstracts attached: {int(use.sum()):,}")
    return out


# --------------------------------------------------------------------------- run
def run_pass2(df: pd.DataFrame, cache: dict | None = None) -> pd.DataFrame:
    """df: prepared records (G.prepare) with the extra columns of PASS2_FIELDS when available."""
    with G.prompt_override(PASS2_PROMPT, PASS2_VERSION, PASS2_FIELDS):
        res = G.screen(df, cache=cache)
    res["gtra_pass"] = 2
    return res


def merge_decisions(codes: pd.DataFrame, new: pd.DataFrame, source: str) -> pd.DataFrame:
    """Replace decisions for the records in `new`; keep the replaced ones as *_prev.
    `gtra_decision_from` says which run decided each record (v1, v1abs, pass2...)."""
    out = codes.reset_index(drop=True).copy()
    if "gtra_decision_from" not in out.columns:
        out["gtra_decision_from"] = "v1"
    gcols = [c for c in new.columns if c.startswith("gtra_") and c not in ("gtra_pass", "gtra_decision_from")]
    mcols = [c for c in new.columns if c.endswith(("_class", "_review", "_conf")) and not c.startswith("gtra_")]
    idx = out["oa_id"].isin(new["oa_id"])
    for c in ["gtra_class", "gtra_layer", "gtra_include", "gtra_status", "gtra_decision_from"]:
        if c in out.columns:
            out.loc[idx, c + "_prev"] = out.loc[idx, c].astype(object)
    ni = new.drop_duplicates("oa_id").set_index("oa_id")
    for c in gcols + mcols:
        if c not in out.columns:
            out[c] = np.nan
        out[c] = out[c].astype(object)
        out.loc[idx, c] = out.loc[idx, "oa_id"].map(ni[c]).values
    out.loc[idx, "gtra_decision_from"] = source

    # same policy as pass 1 (decided 2026-11-28): include/exclude splits keep luna's tie-break;
    # a person only for "uncertain", failed calls, or a split where a model had low confidence
    def human(r):
        return (r.get("gtra_status") == "failed" or r.get("gtra_class") in (None, "uncertain")
                or (not r.get("gtra_agree_include", True) and bool(r.get("gtra_low_conf"))))
    if "gtra_needs_human" not in out.columns:
        out["gtra_needs_human"] = False
    out.loc[idx, "gtra_needs_human"] = out.loc[idx].apply(human, axis=1)
    n = int(idx.sum())
    print(f"{source}: {n:,} decisions replaced; still for a person: {int(out.loc[idx, 'gtra_needs_human'].sum()):,}")
    if "gtra_layer_prev" in out.columns:
        print(pd.crosstab(out.loc[idx, "gtra_layer_prev"].fillna("?"), out.loc[idx, "gtra_layer"].fillna("?"),
                          rownames=["before"], colnames=["after"]).to_string())
    return out


def merge_pass2(codes: pd.DataFrame, p2: pd.DataFrame) -> pd.DataFrame:
    """Final decision per record: pass 2 where it ran, else the earlier decision."""
    out = merge_decisions(codes, p2, "pass2")
    out["gtra_pass"] = np.where(out["gtra_decision_from"].eq("pass2"), 2, 1)
    out.loc[out["gtra_pass"].eq(1) & out["gtra_decision_from"].eq("v1"), "gtra_needs_human"] = False
    return out


def score_pass2(p2: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Score pass 2 against the final human labels (validation sample, uncertain records)."""
    m = labels[["oa_id", "final_class"]].merge(p2, on="oa_id", how="inner")
    if m.empty:
        print("no overlap with the labels")
        return m
    hi = m["final_class"].isin(G.TICK_CLASSES)
    mi = m["gtra_class"].isin(G.TICK_CLASSES)
    still = m["gtra_class"].eq("uncertain")
    tab = pd.DataFrame([{
        "n": len(m),
        "include_correct": int((hi == mi).sum()),
        "tick_papers": int(hi.sum()),
        "tick_papers_kept": int((hi & mi).sum()),
        "non_tick_wrongly_kept": int((~hi & mi).sum()),
        "still_uncertain": int(still.sum()),
        "class_correct": int((m["final_class"] == m["gtra_class"]).sum()),
    }])
    print(tab.to_string(index=False))
    bad = m[hi != mi]
    if len(bad):
        cols = [c for c in ["oa_id", "final_class", "gtra_class", "gpt_6_luna_class", "deepseek_class",
                            "gtra_evidence"] if c in bad.columns]
        print("\ninclude/exclude errors left:\n" + bad[cols].to_string(index=False))
    return tab
