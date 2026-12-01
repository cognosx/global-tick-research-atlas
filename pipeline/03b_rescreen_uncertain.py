# Auto-generated mirror of notebooks/01_corpus/03b_rescreen_uncertain.ipynb

# <a href="https://colab.research.google.com/github/cognosx/global-tick-research-atlas/blob/main/notebooks/01_corpus/03b_rescreen_uncertain.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

# # 03b · Re-screen the "uncertain" records (pass 2, `gtra-screen-v1-pass2`)
# 
# 968 records were left "uncertain" by pass 1, all because gpt-6-luna said so; DeepSeek gave a class for 447 of them. Most have a short title and no abstract.
# 
# **Pass 2 changes:** more text (Crossref and Semantic Scholar abstracts by DOI), more context in the message (journal, type, language, MeSH, topic), and a prompt that must choose a class when the title is enough. Same classes, models and tie-break. Answers are cached under their own version, so pass 1 stays untouched.
# 
# **Run after 02c and 03c** (it then uses the enriched abstracts and the decisions after 03c). **Order:** gate on the 39 uncertain records of your validation sample → full run → merge → updated metrics → short list for you.

# 1 · Setup
from google.colab import drive, userdata
drive.mount('/content/drive')
pass  # shell: pip -q install openai pandas pyarrow openpyxl xlsxwriter requests
import os, sys, glob, json, importlib
if not os.path.exists('/content/gtra'):
    pass  # shell: git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    pass  # shell: git -C /content/gtra pull -q
sys.path.insert(0, '/content/gtra/src')
from gtra.secrets import load_keys
KEYS = load_keys()      # accepts your secret names (e.g. NCBI_KEY, OPENALEX_KEY)
import numpy as np, pandas as pd
from pathlib import Path
import gtra.screen_llm as G, gtra.rescreen as R, gtra.validation as V, gtra.record_kind as RK
for mod in (G, R, V, RK): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.max_colwidth', 100)

# 2 · Configuration (same as notebook 03)
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"   # <-- yours
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
SCREEN = PRE / "screening"
P2     = SCREEN / "pass2"; P2.mkdir(parents=True, exist_ok=True)
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
G.PROVIDERS["deepseek"]["model"]   = "deepseek-v4-flash"
G.PRIMARY, G.TIEBREAK = ["gpt_6_luna", "deepseek"], "gpt_6_luna"
G.DRIVE_CACHE = str(SCREEN / "gtra_screen_cache.jsonl"); G.LOCAL_CACHE = "/content/gtra_screen_cache.jsonl"
G.BACKUP_SECONDS = 30
G.check_providers()

# 3 · The records to re-screen, with every field pass 2 uses
# start from the decisions after 03c (records re-screened with their new abstract) when available
if (SCREEN / "codes_v1abs.parquet").exists():
    codes = pd.read_parquet(SCREEN / "codes_v1abs.parquet"); print("decisions: after 03c (v1abs)")
else:
    parts = sorted(glob.glob(str(SCREEN / "full" / "*" / "parts" / "part_*.parquet")))
    codes = pd.concat([pd.read_parquet(p) for p in parts]).drop_duplicates("oa_id", keep="last"); print("decisions: pass 1")
todo_ids = set(R.select_uncertain(codes)["oa_id"])
cols = ["oa_id", "oa_title", "oa_abstract", "oa_doi", "oa_pmid", "oa_journal", "oa_type", "oa_language",
        "oa_mesh", "oa_topic", "oa_keywords", "oa_year"]
w = pd.read_parquet(PRE / "dedupe/works_canonical.parquet", columns=cols)
w["oa_id"] = w["oa_id"].map(G.short_id)
w = w[w["oa_id"].isin(todo_ids)]
# best abstracts: 02c enrichment when available, else the PubMed fill of notebook 03
ab_path = PRE / "abstracts" / "abstracts_enriched.parquet"
if ab_path.exists():
    ab = pd.read_parquet(ab_path); ab = ab[ab["has_abstract"]]; extra_abs = dict(zip(ab["oa_id"], ab["abstract"]))
else:
    pm_path = SCREEN / "pubmed_abstracts.parquet"
    pm = pd.read_parquet(pm_path) if pm_path.exists() else pd.DataFrame(columns=["oa_id", "abstract"])
    extra_abs = dict(zip(pm["oa_id"], pm["abstract"]))
df = G.prepare(w, abstract_extra=extra_abs)
print(f"{len(df):,} records | " + df["screen_input"].value_counts().to_dict().__repr__())

# 4 · More text: Crossref, then Semantic Scholar, for records still without an abstract (cached)
ex_path = P2 / "extra_abstracts.parquet"
if ex_path.exists():
    extra = pd.read_parquet(ex_path)
else:
    need = df[df["screen_input"] == "title_only"]["oa_doi"].dropna()
    print(f"{len(need):,} title-only records with a DOI")
    extra = R.fetch_extra_abstracts(need, s2_key=os.environ.get("S2_API_KEY"))
    extra.to_parquet(ex_path, index=False)
df = R.attach_extra_abstracts(df, extra)
print(df["screen_input"].value_counts().to_string())

# ## 5 · Gate: the uncertain records of your validation sample
# They have final human labels (after adjudication). Go on to the full run only if pass 2 keeps nearly all of the tick papers and wrongly keeps few others. With n = 39 this is a sanity check, not a precise estimate.

labels = pd.read_parquet("/content/gtra/data/validation/gtra_v1_validation_labels.parquet")
gate = df[df["oa_id"].isin(set(labels["oa_id"]))]
print(len(gate), "validation records in the re-screen set")
p2_gate = R.run_pass2(gate)
gate_tab = R.score_pass2(p2_gate, labels)

# 6 · Full run (resumable, cached; re-run this cell after a disconnect)
cache = G.restore_cache()
try:
    p2 = R.run_pass2(df, cache=cache)
finally:
    G.backup_cache(); G.cache_status(len(df), version=R.PASS2_VERSION)
p2.to_parquet(P2 / "pass2_decisions.parquet", index=False)
pd.crosstab(p2["gtra_class"], p2["gtra_status"], margins=True)

# 7 · Merge: pass 2 replaces earlier decisions for these records; then ONE final table with
#     every later decision (03c v1abs + 03b pass2) -> works_screened_final.parquet (used by 04, 05, 06)
merged = R.merge_pass2(codes, p2)
merged.to_parquet(SCREEN / "codes_pass1_pass2.parquet", index=False)

scr = pd.read_parquet(SCREEN / "works_screened.parquet")          # notebook 03 output (pass 1)
final = R.apply_final(scr, merged)
final.to_parquet(SCREEN / R.FINAL_NAME, index=False)
print(pd.crosstab(final["gtra_decision_from"], final["gtra_layer"], margins=True).to_string())
bad = R.check_final(final, SCREEN)                                 # must say OK

q = df.merge(merged[merged["gtra_needs_human"]][["oa_id", "gpt_6_luna_class", "deepseek_class", "gtra_class", "gtra_evidence"]], on="oa_id")
q = q[["oa_id", "oa_year", "oa_journal", "oa_title", "coding_abstract", "gpt_6_luna_class", "deepseek_class", "gtra_class", "gtra_evidence"]]
q["coding_abstract"] = q["coding_abstract"].fillna("").str.slice(0, 1500)
q.assign(your_class="", memo="")

# 7b · Apply YOUR decisions (pass2/pass2_for_human.xlsx, column your_class) to the final table.
#      Re-run this cell whenever you edit the sheet. Run cell 7 first in a new session.
final = pd.read_parquet(SCREEN / R.FINAL_NAME)
final = R.apply_human(final, P2 / R.HUMAN_FILE)
final.to_parquet(SCREEN / R.FINAL_NAME, index=False)
print(final["gtra_layer"].value_counts().to_string())
bad = R.check_final(final, SCREEN)                                 # must say OK

# 7c · Blind spot-check of the pass-2 decisions nobody looked at (60 records, model class hidden).
#      Fill your_class in pass2_spotcheck.xlsx, then run 7d.
SPOT = P2 / "pass2_spotcheck.xlsx"
if not SPOT.exists():
    s = R.draw_pass2_check(final, n=60).merge(df[["oa_id", "coding_abstract"]], on="oa_id", how="left")
    with pd.ExcelWriter(SPOT) as xw:
        s.assign(your_class="", memo="")[["oa_id", "oa_year", "oa_title", "coding_abstract", "your_class", "memo"]].to_excel(xw, sheet_name="coding", index=False)
        s[["oa_id", "gtra_class", "gtra_layer"]].to_excel(xw, sheet_name="key_do_not_open", index=False)
print(SPOT)

# 7d · Score the spot-check (after coding)
from gtra.screen_llm import TICK_CLASSES
c = pd.read_excel(SPOT, sheet_name="coding").merge(pd.read_excel(SPOT, sheet_name="key_do_not_open"), on="oa_id")
c = c[c["your_class"].notna()]
c["you_in"], c["model_in"] = c["your_class"].isin(TICK_CLASSES), c["gtra_class"].isin(TICK_CLASSES)
print(f"{len(c)} coded | include/exclude agreement {(c['you_in'] == c['model_in']).mean():.2f} | "
      f"precision of pass-2 includes {c.loc[c['model_in'], 'you_in'].mean():.2f} | "
      f"pass-2 excludes that you include {c.loc[~c['model_in'], 'you_in'].mean():.2f}")
pd.crosstab(c["gtra_class"], c["your_class"])

# 8 · Validation metrics for the whole pipeline (pass 1 + pass 2), weighted to the corpus
# note: the 39 gate records are part of this sample, so this is not a fully independent test
m = V.load_validation(SCREEN / "gtra_validation_coding.xlsx", merged)
m = V.apply_adjudication(m, SCREEN / "gtra_validation_adjudication.xlsx")
rep = V.report(m, B=1000)
print(rep["weighted_strict"].to_string(index=False))
pd.concat([v.assign(table=k) for k, v in rep.items() if k != "unweighted"]).to_csv(P2 / "validation_metrics_pass1_pass2.csv", index=False)
