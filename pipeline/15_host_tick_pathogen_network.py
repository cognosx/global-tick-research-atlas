# %% [markdown]
# # 15 · Host – tick – pathogen network with evidence
# 
# **Why.** One Health and veterinary agencies need to know which hosts carry which ticks, which pathogens those ticks
# and hosts carry, and where nobody has looked. This notebook turns the full-text facts (prevalence, infestation) and
# the occurrence records of notebook 13 into links, each with its numbers and its paper:
# 
# | link | example | numbers |
# |---|---|---|
# | tick → host | *H. marginatum* adults on cattle | hosts examined / infested, ticks collected |
# | pathogen → tick | CCHFV in *H. marginatum* | tested / positive |
# | pathogen → tick → host | CCHFV in ticks taken from cattle | tested / positive; basis: stated, from the text, or same paper |
# | pathogen → host | *A. phagocytophilum* in roe deer blood | tested / positive |
# 
# **Gaps** it shows: hosts often found with ticks but rarely or never screened for pathogens; tick species often
# collected but never tested; pathogen × tick pairs tested in several papers and never found.
# 
# **Input:** the tables written by notebook 13 (`fulltext_full/`): it works on whatever has been processed (the 200
# pilot papers now, all papers after the full run). Field results only (experimental, clinical and compiled numbers
# are left out). **Output** (`fulltext_full/network/`): links (public without quotes, private with), link summary,
# gap tables, node and edge lists for Gephi / Cytoscape.
# 
# **Facts v5** adds the host the tested ticks came from (`source`). Answers of facts v4 get it from the text when they
# say so ("ticks from livestock"), otherwise from the same paper when it took that tick from one host group only
# (`basis` = same_paper, a weaker link, kept separate).

# %%
# 1 · Setup
from google.colab import drive, userdata
drive.mount('/content/drive')
!pip -q install openai pandas pyarrow openpyxl xlsxwriter requests rapidfuzz pycountry country_converter
import os, sys, json, importlib
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra fetch -q && git -C /content/gtra reset -q --hard origin/main   # read-only copy: always = GitHub
sys.path.insert(0, '/content/gtra/src')
import numpy as np, pandas as pd
from pathlib import Path
import gtra.screen_llm as G, gtra.llm_label as LL, gtra.taxa_lexicon as TX
import gtra.fulltext_extract as F, gtra.fulltext_facts as X, gtra.fulltext_occurrence as O, gtra.network as N
for mod in (G, LL, TX, F, X, O, N): importlib.reload(mod)
pd.set_option('display.max_columns', None); pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 70)

# %%
# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
FT     = PRE / "fulltext_full"                          # outputs of notebook 13
LLM_CACHE = PRE / "entities_pilot" / "llm_cache"
OUT    = FT / "network";  OUT.mkdir(parents=True, exist_ok=True)
ADD_LOCAL = PRE / "lexicon" / "curated_additions_local_v8.csv"

# %%
# 3 · Inputs: facts tables and occurrence records of notebook 13, entity answers for full names, the name resolver
T = {k: pd.read_parquet(FT / f"facts_{k}_private.parquet") for k in ("prevalence", "infestation", "sampling")}
T["prevalence"] = X.add_source(T["prevalence"], T["sampling"])   # host-only papers: a "vegetation" default is cleared
OCC = pd.read_parquet(FT / "occurrences_checked_private.parquet")
OCC = OCC[~OCC.get("review_paper", pd.Series(False, index=OCC.index))]
papers = sorted(set(T["prevalence"].oa_id) | set(T["infestation"].oa_id) | set(OCC.oa_id))
ENT = LL.cached_answers(pd.DataFrame({"oa_id": papers}), F.FT_VERSION, LLM_CACHE)["gpt_6_luna"]
KNOWN = {w: [N.pathogen_name(k[0].upper() + k[1:]) for k in list(F._items(F.clean(o), "tick_mentions"))
             + list(F._items(F.clean(o), "pathogens")) if k] for w, o in ENT.items()}
lex = TX.load_or_build(PRE / "lexicon" / "taxa_lexicon.parquet", "/content/ncbi_taxdump")
resolver = TX.Resolver(lex, additions=[ADD_LOCAL] if ADD_LOCAL.exists() else None)
p = T["prevalence"]
print(f"papers: {len(papers):,} | prevalence records {len(p):,} (field {p.setting.eq('field').sum():,}) | "
      f"infestation {len(T['infestation']):,} | occurrences {len(OCC):,}")
print("source of tested ticks:", p[p.sample_type.eq("tick")].get("source_basis", pd.Series(dtype=str)).replace("", "not stated").value_counts().to_dict())

# %%
# 4 · Links (one row per record) and link summary
E = N.edges(T, OCC, resolver=resolver, known=KNOWN)
E = N.evidence_levels(E)          # levels 0-3 here (and 5 for experiments); notebook 13 adds 4-5 from the full texts
E.to_parquet(OUT / "network_links_private.parquet", index=False)
N.public(E).to_csv(OUT / "network_links_public.csv", index=False)
S = N.summary(E)
S.to_csv(OUT / "network_summary.csv", index=False)
print("links by kind:", E.kind.value_counts().to_dict())
print("evidence level of pathogen-in-tick records:", E[E.kind.isin(["pathogen_tick", "pathogen_tick_experiment"])].evidence_label.value_counts().to_dict())
print("pathogen -> tick -> host, basis:", E[E.kind.eq("pathogen_tick_host")].basis.value_counts().to_dict())
q = T["prevalence"]; q = q[q.setting.eq("field") & q.sample_type.eq("tick")]
print(f"field tick records: {len(q):,} | questing (no host): {int(q.source.eq('vegetation').sum()):,} | "
      f"host stated: {int(q.source.ne('vegetation').mul(q.source.ne('')).sum()):,} | not stated: {int(q.source.eq('').sum()):,}")
print("host groups:", E.host_group.value_counts().to_dict())
for k in ("tick_host", "pathogen_tick", "pathogen_tick_host", "pathogen_host"):
    print(f"\n{k}: most documented links")
    display(S[S.kind.eq(k)].head(10)[["pathogen", "tick", "host_group", "papers", "records", "n_positive", "n_tested",
                                      "prevalence_pct", "n_infested", "n_examined", "countries", "hosts"]])

# %%
# 5 · Gaps: hosts found with ticks but rarely / never screened; ticks collected but never tested; always-negative pairs
HG = N.host_gaps(E); HG.to_csv(OUT / "gaps_hosts.csv", index=False)
TG = N.tick_gaps(E, OCC); TG.to_csv(OUT / "gaps_ticks.csv", index=False)
NP = N.negative_pairs(E); NP.to_csv(OUT / "gaps_always_negative.csv", index=False)
print("Hosts: papers finding ticks on them vs papers screening them (their samples, or ticks taken from them)")
display(HG)
print("Tick species collected but never tested for pathogens (most collected first)")
display(TG[TG.status.eq("never tested")].head(20))
print("Pathogen x tick pairs tested in >= 2 papers and never found")
display(NP.head(20))

# %%
# 6 · One pathogen at a time (One Health view): which ticks and hosts, how often positive, where
PATHOGEN = "Crimean-Congo hemorrhagic fever virus"      # <-- change: e.g. "Borrelia burgdorferi s.l.", "Anaplasma phagocytophilum"
v = S[S.pathogen.str.lower().str.contains(PATHOGEN.lower()[:20], regex=False)]
if v.empty:
    print(f"no field records for {PATHOGEN} yet; most frequent pathogens:", S[S.pathogen.ne("")].groupby("pathogen").papers.sum().nlargest(10).to_dict())
else:
    display(v[["kind", "pathogen", "tick", "host_group", "papers", "n_positive", "n_tested", "prevalence_pct", "countries", "basis"]])

# %%
# 7 · Node and edge lists for Gephi / Cytoscape (weight = papers)
NODES, EDGES = N.nodes(E), N.graph_edges(S)
NODES.to_csv(OUT / "network_nodes.csv", index=False); EDGES.to_csv(OUT / "network_edges.csv", index=False)
print(f"nodes {len(NODES):,} ({NODES.type.value_counts().to_dict()}) | edges {len(EDGES):,} -> {OUT}")
