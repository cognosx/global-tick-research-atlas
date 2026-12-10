# Auto-generated mirror of notebooks/01_corpus/06_entities_pilot.ipynb

# <a href="https://colab.research.google.com/github/cognosx/global-tick-research-atlas/blob/main/notebooks/01_corpus/06_entities_pilot.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

# # 06 · Entity extraction pilot (`gtra-entities-pilot-v11`) — run AFTER the v1.0 freeze
#
# Goal: decide which layer to trust for each facet before running the whole corpus, and produce the
# `gtra_entities` JSON column (+ flat columns) for the main dataset.
#
# **Inputs per record:** title, abstract and author keywords (PubMed / Europe PMC). Not used: MeSH (added by indexers,
# often from the full text, e.g. "Dogs" when the abstract never says so) and OpenAlex keywords/topics (machine-made).
#
# **Layers:** `dict` (word lists) · `pubtator` (PubTator3) · `lexicon` (NCBI names + curated list on title+abstract)
# · `keywords` (same resolver on author keywords) · `llm` (gpt-6-luna, prompt v11, names as written + English).
#
# | Facet | What |
# |---|---|
# | tick_taxa · tick_level · likely_vector | named ticks (as written → resolved), finest level stated, a flagged guess only when no tick is named |
# | tick_stage · tick_material | eggs/larvae/nymphs/adults/engorged females; whole tick, eggs, saliva/salivary glands, midgut, hemolymph, ovary, cement, proteins (Bm86…), genes/genome/transcriptome, microbiome, cell lines, extracts/toxins |
# | pathogens · other_organisms · other_kinds | microorganisms; mites, fleas, lice, flies, mosquitoes, bugs, biocontrol fungi/nematodes, plant sources, other plants, vertebrates that are not hosts (e.g. predators) |
# | hosts · diseases · study_countries · study_period · habitat | host groups; diseases (as written + English); where; when samples were collected; settings |
# | control_tools · control_outcome · molecular_targets · lab_techniques · methods · one_health | acaricide classes; efficacy/resistance/repellency/vaccine protection; 16S, COI, gltA…; PCR, qPCR, NGS…; study methods; human/animal/environment |
# | study_regions · geographic_scope | supra-national regions as written + English + type (continent, UN sub-region, biogeographic, named area, global), also when no country is named; scope local / national / multi-country / regional / global. Countries are also mapped to UN sub-regions and continents automatically. |
# | driver_categories · drivers | factors linked to spread, abundance, activity, resistance, outbreaks, virulence: temperature, humidity/rain, climate change, season, altitude, land use, vegetation, hosts/wildlife, livestock management, movement/trade/travel, migratory birds, behaviour, socio-economic, acaricide practices, resistance mutations, genetics… with outcome, direction and evidence type (measured, experiment, model, discussed) |
#
# **Coding:** one row per record × facet (≈ 5,700 rows). Fix the gold cell, or put an `x` in "checked" when it is
# already right. Code in parts: scoring uses checked rows only. Suggested order: tick facets on all records,
# the other facets on records 1–100.
#
# **Privacy:** abstracts and verbatim evidence stay on Drive. `public_json()` drops every verbatim span.
#
# **v8 (2026-12-02):** drivers also from lab experiments and distribution models ("climatic conditions" kept); regions are places only ("worldwide" → scope global); microbes always in pathogens, parasitic worms in other organisms; vertebrate and plant kinds; a common tick name ("winter tick") is a name, not a guess. Your earlier name decisions are now in the repo list; new ones go to `curated_additions_local_v8.csv`.
#
# **v9 (2026-12-02):** the prompt's final list of keys had lost `drivers` since v5 (when molecules were added), so the model mostly skipped drivers. Fixed and guarded by a test.
#
# **v10 (2026-12-02):** study design (`study_design` = main, `study_designs` = all), per the data dictionary draft v0.1; factor links typed driver / intervention / mechanism.
#
# **v11 (2026-12-02):** study design judged from the title when there is no abstract; `unclear` only when the title gives no hint; `other` = editorial/opinion/proceedings; new design `social_science`.

# 1 · Setup
from google.colab import drive, userdata
drive.mount('/content/drive')
!pip -q install openai pandas pyarrow openpyxl xlsxwriter requests rapidfuzz pycountry country_converter
import os, sys, glob, json, importlib
if not os.path.exists('/content/gtra'):
    !git clone -q https://github.com/cognosx/global-tick-research-atlas /content/gtra
else:
    !git -C /content/gtra pull -q
sys.path.insert(0, '/content/gtra/src')
from gtra.secrets import load_keys
KEYS = load_keys()      # accepts your secret names (e.g. NCBI_KEY, OPENALEX_KEY)
import numpy as np, pandas as pd
from pathlib import Path
import gtra.entities as E, gtra.taxa_lexicon as TX, gtra.lookups as L, gtra.doc_types as T, gtra.abstract_enrich as A, gtra.llm_label as LL
import gtra.screen_llm as G, gtra.rescreen as R, gtra.validation as V, gtra.record_kind as RK, gtra.grobid as GB
import gtra.dataset as D
for mod in (G, L, E, TX, T, A, LL, R, V, RK, GB, D): importlib.reload(mod)   # new code after every pull
pd.set_option('display.max_columns', None); pd.set_option('display.max_colwidth', 100)

# 2 · Configuration
ROOT   = "/content/drive/Othercomputers/My laptop/D:/COGNOS X bon/TICKS/ticks_research"   # <-- yours
RUN    = "openalex_2026-11-26"
PRE    = Path(f"{ROOT}/preprocessing_data/{RUN}")
RAW    = Path(f"{ROOT}/data_raw/{RUN}/A_ticks/raw")
CANON  = PRE / "dedupe/works_canonical.parquet"
OUT_A  = PRE / "abstracts"
OUT_E  = PRE / "entities_pilot";  OUT_E.mkdir(parents=True, exist_ok=True)
SCREEN = PRE / "screening"
L.LOOKUP_DIR = PRE / "lookups"          # shared cache of every external call (02b + 02c)
G.PROVIDERS["gpt_6_luna"]["model"] = "gpt-6-luna"
G.PROVIDERS["deepseek"]["model"]   = "deepseek-v4-flash"
G.PRIMARY, G.TIEBREAK = ["gpt_6_luna", "deepseek"], "gpt_6_luna"

# 3 · The frozen v1.0 corpus: FINAL decisions (03c + 03b + your decisions) + enriched abstracts
scr = pd.read_parquet(SCREEN / R.FINAL_NAME)
assert R.check_final(scr, SCREEN).empty, "final table is not up to date: run 03b cells 7 and 7b"
scr["oa_id"] = scr["oa_id"].map(G.short_id)
w = pd.read_parquet(CANON, columns=["oa_id", "oa_title", "oa_abstract", "oa_pmid", "oa_doi", "oa_language", "oa_year"])
w["oa_id"] = w["oa_id"].map(G.short_id)
ab = pd.read_parquet(OUT_A / "abstracts_enriched.parquet", columns=["oa_id", "abstract"])
d = scr[["oa_id", "gtra_class", "gtra_include", "count_as_study"]].merge(w, on="oa_id", how="left").merge(ab, on="oa_id", how="left")
d["abstract"] = d["abstract"].fillna(d["oa_abstract"]).fillna("")
d = d[d["gtra_include"].fillna(False).astype(bool)]
print(f"{len(d):,} included records | studies {d['count_as_study'].sum():,} | with abstract {(d['abstract'].str.len() >= 100).mean():.1%}")

# 4 · Draw the 300-record pilot (fixed seed, saved; delete the file to redraw)
p = OUT_E / "pilot_sample.parquet"
sample = pd.read_parquet(p) if p.exists() else E.draw_pilot(d, n=300)
sample.to_parquet(p, index=False)
gone = ~sample["oa_id"].isin(d.loc[d["count_as_study"].fillna(False).astype(bool), "oa_id"])
if gone.any():                                   # decisions changed after the draw (03c / pass 2 / your decisions)
    print(f"{gone.sum()} pilot records are no longer included studies -> left out:", sample.loc[gone, "oa_id"].tolist())
    sample = sample[~gone].copy()
sample = sample.drop(columns=["oa_doi"], errors="ignore").merge(d[["oa_id", "oa_doi"]], on="oa_id", how="left")
print(sample["_stratum"].value_counts().to_string())

# 5 · PubTator3 annotations for records with a PMID (cached in lookups/)
pm = sample["oa_pmid"].map(L.norm_pmid)
pt = E.pubtator(pm[pm != ""])
sample["pmid"] = pm
sample = sample.drop(columns=["pt_annotations"], errors="ignore").merge(pt, on="pmid", how="left")
print(f"PubTator3: {sample['pt_annotations'].notna().sum()} / {(pm != '').sum()} PMIDs annotated")

# 5c · Author keywords: PubMed for records with a PMID, Europe PMC for the others (cached in lookups/).
#      MeSH is fetched and kept in the sample for reference but NOT used (E.USE_MESH = False).
pmt = L.pubmed_terms(sample.loc[sample["pmid"] != "", "pmid"], api_key=KEYS.get("NCBI_API_KEY"))
nodoi = sample.loc[(sample["pmid"] == "") & sample["oa_doi"].fillna("").ne(""), "oa_doi"].map(L.norm_doi)
ept = L.europepmc_terms(nodoi).reindex(columns=["doi", "ep_keywords", "ep_mesh"])
pmt = pmt.reindex(columns=["pmid", "pm_mesh", "pm_keywords", "pm_chemicals"])
sample = sample.drop(columns=["pm_mesh", "pm_keywords", "pm_chemicals", "ep_keywords", "ep_mesh", "kw_author", "kw_mesh"], errors="ignore")
sample = sample.merge(pmt, on="pmid", how="left").assign(_doi=sample["oa_doi"].map(L.norm_doi))
sample = sample.merge(ept.rename(columns={"doi": "_doi"}), on="_doi", how="left").drop(columns="_doi")
sample["kw_author"] = sample["pm_keywords"].fillna("").where(sample["pm_keywords"].fillna("") != "", sample["ep_keywords"].fillna(""))
sample["kw_mesh"] = sample["pm_mesh"].fillna("").where(sample["pm_mesh"].fillna("") != "", sample["ep_mesh"].fillna(""))
print(f"author keywords: {(sample['kw_author'] != '').sum()} of {len(sample)} records (MeSH not used: {E.USE_MESH is False})")

# 5b · Taxon lexicon from NCBI Taxonomy (built once, ~1 min; saved on Drive) + resolver
LEX = PRE / "lexicon" / "taxa_lexicon.parquet"
lex = TX.load_or_build(LEX, "/content/ncbi_taxdump")
resolver = TX.Resolver(lex, additions=[PRE / "lexicon" / "curated_additions_local_v8.csv"])
print(f"{len(lex):,} names | by facet:", lex["facet"].value_counts().to_dict())
for t in ["Boophilus microplus on cattle", "Deer ticks and hard ticks", "Hy. dromedarii on camels", "carrapato-do-boi"]:
    print(" ", t, "->", [(m["name"] or "?", m["level"], m["method"]) for m in resolver.resolve(t, "", 2010, ["USA"]) if m["facet"] == "tick_taxa"])

# 6 · LLM structured extraction, prompt v11: title + abstract + author keywords; as written + English;
#     drivers; regions + geographic scope; several study periods
llm = LL.extract(sample, E.ENTITY_PROMPT_V11, E.llm_message_v3, E.llm_validate_v11, E.ENTITY_VERSION_V11,
                 cache_dir=OUT_E / "llm_cache", providers=("gpt_6_luna",), batch=3)
print({k: len(v) for k, v in llm.items()})
json.dump(llm, open(OUT_E / "llm_extractions_v11.json", "w"), ensure_ascii=False)


# 7 · Build the layers table and the coding sheet (to code: entities_pilot_sheet_v11.xlsx)
layers, detail = E.run_layers(sample, llm["gpt_6_luna"], resolver)
layers.to_parquet(OUT_E / "pilot_layers_v11.parquet", index=False)
sheet = OUT_E / "entities_pilot_sheet_v11.xlsx"
if not sheet.exists():                       # never overwrite your coding
    E.write_pilot_sheet(sample, layers, sheet, detail)
print(sheet)
layers.assign(n=layers["items"].map(len)).pivot_table(index="facet", columns="layer", values="n", aggfunc="mean").round(2)

# 7b · Relations and likely vectors proposed by the LLM, for reading (not scored as facts)
rel = pd.DataFrame([dict(oa_id=k, **r) for k, o in llm["gpt_6_luna"].items() for r in o.get("relations", [])])
txt = (sample.set_index("oa_id")["oa_title"].fillna("") + " " + sample.set_index("oa_id")["abstract"].fillna("")).str.lower()
rel["evidence_verbatim"] = [str(e).lower()[:60] in txt.get(k, "") for k, e in zip(rel["oa_id"], rel["evidence"])]
rel.to_csv(OUT_E / "pilot_relations_v11.csv", index=False)
print(f"{len(rel)} relations | evidence found word for word: {rel['evidence_verbatim'].mean():.0%}")
lv = pd.DataFrame([dict(oa_id=k, likely_vector=v.get("name"), reason=v.get("reason"))
                   for k, o in llm["gpt_6_luna"].items() for v in o.get("detail", {}).get("likely_vector", [])])
print(f"{lv['oa_id'].nunique() if len(lv) else 0} records with a guessed vector")
lv.head(20)

# 7c · The gtra_entities JSON + flat columns for these records (private = with evidence; public = without)
rows, priv = [], OUT_E / "pilot_entities_v11_private.jsonl"
with open(priv, "w") as fh:
    for r in sample.itertuples():
        lo = llm["gpt_6_luna"].get(G.short_id(r.oa_id), {})
        cc = lo.get("study_countries") or []
        yr = int(r.oa_year) if pd.notna(r.oa_year) else None
        ms = resolver.resolve(r.oa_title, r.abstract, yr, cc)
        kt = E._kw_text(r)
        km = resolver.resolve(kt, "", yr, cc) if kt else []
        dd = E.dict_extract(r.oa_title, r.abstract); dd.update(E.dict_extract_v3(r.oa_title, r.abstract, dd))
        j = E.record_json(r, lo, ms, km, dd, TX.LEXICON_VERSION, resolver, cc, extractor=E.ENTITY_VERSION_V11)
        fh.write(json.dumps({"oa_id": r.oa_id, **j}, ensure_ascii=False) + "\n")
        rows.append({"oa_id": r.oa_id, **E.flat_columns(j), "gtra_entities": json.dumps(E.public_json(j), ensure_ascii=False)})
pub = pd.DataFrame(rows)
pub.to_parquet(OUT_E / "pilot_entities_v11_public.parquet", index=False)
print(priv, "|", len(pub), "records")
pub.drop(columns="gtra_entities").head(10)

# 8 · Score (after coding): only rows you checked (x), changed or commented
res = E.score_pilot(OUT_E / "entities_pilot_sheet_v11.xlsx", layers)
res.to_csv(OUT_E / "pilot_scores_v11.csv", index=False)
res

# 9 · Names no layer could place -> automatic cleaning -> NCBI online (cached) -> a short review list
#     Cleaning is automatic: capitals (Tbev -> TBEV), invisible characters, "Rh. Microplus", glued words,
#     the LLM's English form ("Taubenzecken" -> pigeon ticks), stage and group words, curated additions.
#     NCBI: a unique exact match in the right group (bacteria/viruses/... -> pathogens) is accepted automatically.
#     Known organisms WITHOUT a kind (Nematoda, Platyhelminthes...) also go to the LLM, which judges the kind from
#     the record title (worms of a bird -> helminth; soil fauna -> free_living_worm); stored once in your list.
#     Host breeds / local names without a group get their group (+ species when clear) the same way.
ADD_LOCAL = PRE / "lexicon" / "curated_additions_local_v8.csv"          # your decisions, on Drive
resolver = TX.Resolver(lex, additions=[ADD_LOCAL])                 # repo list + your local list
src = layers
sheet = OUT_E / "entities_pilot_sheet_v11.xlsx"
if sheet.exists():                                                  # also your gold column, once coded
    g = pd.read_excel(sheet, sheet_name="coding").fillna("")
    g = g[g["facet"].isin(["tick_taxa", "pathogens", "other_organisms"])]
    src = pd.concat([layers, pd.DataFrame({"record_no": g["record_no"], "oa_id": g["oa_id"], "facet": g["facet"],
                     "layer": "gold", "items": g.iloc[:, 6].map(lambda s: [x.strip() for x in str(s).split(";") if x.strip()])})])
unres = E.unresolved_names(src, resolver)
# host names kept from the LLM without a group ("Nelore", "Gyr", "Collies"): the LLM gives the group and,
# when clear, the species (Nelore -> Bos indicus, cattle); saved once in your list by 9b
priv = OUT_E / "pilot_entities_v11_private.jsonl"
if priv.exists():
    hu, hl = E.hosts_without_group([json.loads(l) for l in open(priv)], sample)
    unres, src = pd.concat([unres, hu], ignore_index=True), pd.concat([src, hl], ignore_index=True)
ncbi = L.ncbi_names(unres["cleaned"], api_key=KEYS.get("NCBI_API_KEY"))
gbif = L.gbif_names(unres["cleaned"])                 # 2nd authority (GBIF Backbone, free) for names NCBI lacks
queue = E.curation_queue(unres, ncbi, gbif)
# LLM step: for names NCBI could not settle, gpt-6-luna proposes kind (organism / protein / group word...), a corrected
# full name (typos, abbreviations, names cut short, using the record's title) and tick-borne status.
# A correction is accepted only if the lexicon or NCBI confirms it; proteins/group words are proposed as "ignore".
ctx = E.name_contexts(unres, src, sample)
todo = ctx.merge(queue[queue["decision"] == ""][["facet", "found_as"]], on=["facet", "found_as"])
if len(todo):
    llmn = LL.extract(todo, E.NAMES_PROMPT, E.names_message, E.names_validate, E.NAMES_VERSION,
                      cache_dir=OUT_E / "llm_cache", providers=("gpt_6_luna",), batch=10)["gpt_6_luna"]
    queue = E.add_llm_suggestions(queue, ctx, llmn, resolver, lambda ns: L.ncbi_names(ns, api_key=KEYS.get("NCBI_API_KEY")),
                                    gbif_fn=L.gbif_names)
QUEUE = OUT_E / "names_to_review.xlsx"
queue = E.save_review_queue(queue, QUEUE)   # ok = y validates the proposal (NCBI / GBIF / LLM)
print(f"{len(unres)} names unresolved | {int((queue['auto_accept'] & queue['source'].eq('ncbi_online')).sum())} accepted by NCBI, {int((queue['auto_accept'] & queue['source'].eq('gbif')).sum())} by GBIF automatically | "
      f"{int((queue['decision'] == '').sum())} for you in {QUEUE.name}")
print("decision: accept (suggestion) | edit (fill edit_name / edit_facet / edit_level) | ignore (not a taxon) | empty = later")
print(queue["verified_by"].replace("", "-").value_counts().to_string() if "verified_by" in queue else "")
queue[queue["decision"] == ""].reindex(columns=["facet", "found_as", "need", "suggested_name", "llm_kind", "llm_name",
                                                "llm_tick_borne", "llm_reason"])   # empty when nothing is left

# 9b · After reviewing names_to_review.xlsx: save the decisions; they resolve automatically in every later run
#      (and in the full-corpus run). Send me curated_additions_local_v8.csv to add them to the shared repo list.
queue = pd.read_excel(QUEUE).fillna("")
E.apply_curation(queue, ADD_LOCAL)
resolver = TX.Resolver(lex, additions=[ADD_LOCAL])

# **Decision rule (from the design):** a facet goes to the full corpus with the cheapest layer whose
# precision ≥ 0.90 and recall ≥ 0.80; otherwise the LLM layer, or dictionary + LLM union. Write the decision in `docs/decisions.md`.

# ## 10 · Dataset layers (pilot)
#
# Builds the release layers from the v11 JSON, as in the data dictionary: `papers` (wide, flags), the long tables (`paper_organisms`, `paper_places`, `paper_periods`, `paper_drivers`, `paper_control`, `paper_relations`) and the reference tables (`ref_taxa` with NCBI lineage, `ref_vocabulary`, `ref_countries` with World Bank income group, `ref_curated_names`). Written to `entities_pilot/dataset_pilot_v11/public` and `/private`.

# 10 · Dataset layers from the pilot (data dictionary draft v0.1): nine-block records + layer A (papers, wide),
#      layer B (long tables, one combined paper_organisms), layer C (reference tables). Public = no verbatim text.
import gtra.dataset as D; importlib.reload(D)            # always the code just pulled
recs = [json.loads(l) for l in open(OUT_E / "pilot_entities_v11_private.jsonl")]
v3 = [D.to_v3(j) for j in recs]
(PRE / "reference").mkdir(parents=True, exist_ok=True)
income = D.wb_income_groups(PRE / "reference" / "wb_income_groups.csv")
B = D.build_long(v3, public=True)
C = D.build_reference(B, dump_dir="/content/ncbi_taxdump", income=income, additions=[ADD_LOCAL])
A = D.build_papers(v3, biblio=sample, ref_taxa=C["ref_taxa"], income=income)
REL = OUT_E / "dataset_pilot_v11"
D.write_release(REL / "public", A, B, C, v3, public=True, tag="pilot_v11")
D.write_release(REL / "private", A, D.build_long(v3, public=False), C, v3, public=False, tag="pilot_v11")
print(f"papers {A.shape} | " + " | ".join(f"{k} {len(v):,}" for k, v in B.items()))
print("reference:", {k: len(v) for k, v in C.items()}, "| income groups:", len(income))
print("\nstudy designs:", A["study_design"].value_counts().to_dict())
print("flags (papers):", A.select_dtypes(bool).sum().sort_values(ascending=False).head(15).to_dict())
A.head(5)

