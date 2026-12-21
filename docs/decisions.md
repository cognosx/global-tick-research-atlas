# Decision log

Every threshold and scope choice, with date and reason. Newest first.

| Date | Decision | Reason |
| --- | --- | --- |
| 2026-11-25 | **Scope: tick-focused research only.** Include studies that used ticks, tick parts or tick-derived material, pathogens detected in ticks, ticks on hosts, control or repellents tested on ticks, and distribution/climate models built from tick records (all 10 edge cases confirmed in the "GTRA inclusion criteria" Sheet). Reviews included with a flag. Disease-only studies excluded but kept as a flagged layer. | A clear construct (research on the vector), matching `tick_screen_prompt_v3`; the disease-only layer lets us show how much tick-borne disease research never touches a tick. |
| 2026-11-25 | Harvest: title + abstract + keywords search, Block A in full; pathogen/disease Block B used only as a 500-record recall probe. | Full-text search added 74% noise; Block B mostly brings out-of-scope disease-only papers. |
| 2026-11-25 | Work on the broad corpus (all tick research). Climate becomes a flag (`theme_climate`), not a separate corpus. | Broader questions, one master dataset, no duplicate pipelines. |
| 2026-11-25 | Freeze v1.0 at 31 Dec 2025; treat 2026 as partial. | Avoid an artificial dip in trends. |
| 2026-11-25 | Blind validation: n ≈ 600, two reviewers, Cohen's kappa, 95% CIs. | Earlier metrics came from reviewing LLM disagreements only, which may inflate them. |
| 2026-11-25 | Re-cluster BERTopic topic 0 (~24,300 papers). | One catch-all topic hides structure. |
| 2026-08 | Drop 8 noise topics ("tick box", "tick size", clock tick, quantum, archaeology, circadian, OCR noise, robots/games). | Non-tick meanings of "tick". |
| 2026-06 | Dedup ladder: OpenAlex ID → DOI → title+author+year → fuzzy title ≥ 90 (year ± 2). | Different OpenAlex IDs never merge; same ID always merges. |

## 2026-11-25 · Deduplication v4
- Full outputs are parquet only; Excel only for a sampled QC workbook (old xlsx export of 334k rows was the bottleneck).
- Preprint and published versions are linked (`version_group`), not merged. Counting analyses use `is_primary_version`.
- Correction, erratum and retraction notices are never merged on title.
- Every merge is logged in `merge_edges.parquet` with stage and score.
- Fuzzy merges blocked for series/numbered titles and swapped tick species; preprint-server and repository DOIs do not block merges.

## 2026-11-25 · Screening design (gtra-screen-v1)
- Engine reused from the GenAI facet-1 pipeline (κ 0.92 on 300 records): gpt-6-luna + deepseek-v4-flash, luna breaks ties, no adjudicator.
- The model names the object of study (9 classes, from the old tick_classify taxonomy); inclusion and layer (core / review / disease_only / excluded / uncertain) are derived in code.
- Rule flags (where the tick word sits, finance / plant / checkbox / mites / tic / archaeology noise) never exclude; they stratify the pilot and the audit.
- Only primary versions are screened; preprint partners inherit the decision.
- Gate before the full run: pilot of 300 hand-coded records, consensus sensitivity ≥ 0.95, class κ ≥ 0.80.
- Open decision for the pilot: acaricide residue / toxicity studies with ticks as the declared target are coded tick_control (tick_examined = false).

## 2026-11-27 · Record kinds and recall audit
- Full screening ran on 76,339 records (gtra-screen-v1) without the pilot gate; pilot and validation sheets are still uncoded, so all counts are provisional.
- `record_kind` flags non-studies: ~1,200 Zenodo taxonomic treatments (mostly 2025, one record per taxon name), figures/supplements, notices, other repository items. Counts use `count_as_study`; 2025 included drops from 3,096 to 1,936.
- Recall audit: 11,197 old-gold IDs are absent from the new harvest. Notebook 04 asks OpenAlex why (not_found / year_out / type_out / query_match_now / fulltext_only), screens them with the same prompt, and reports harvest recall for tick-focused papers.

## 2026-11-28 · Validation result (gtra-screen-v1)
- 598 blind, stratified records coded by coder 1; the 44 include/exclude disagreements adjudicated by coder 1 with both models' answers visible (to be confirmed by a blind second reviewer).
- Weighted to the corpus, adjudicated reference, "uncertain" counted as exclude: sensitivity 0.977 [0.961–0.989], specificity 0.993, precision 0.991. After human review of "uncertain": sensitivity 0.989. Class accuracy 0.815.
- Gate passed; prompt v1 stands. "Uncertain" records (968) go to human review; include/exclude splits keep luna's tie-break.
- Scope clarification from adjudication: knowledge/attitude/practice surveys about ticks and tick protection are tick research (include); mite-only studies and pathogen reviews without ticks are not.
- Labels: data/validation/gtra_v1_validation_labels.parquet (no abstracts).

## 2026-11-28 · Pass 2 for "uncertain" records (gtra-screen-v1-pass2)
- 968 records were "uncertain" after pass 1 (all from gpt-6-luna; 521 uncertain for both models).
- Pass 2: extra abstracts from Crossref / Semantic Scholar by DOI; journal, type, language, MeSH and topic in the message; prompt = v1 + rules that require a class when the title is enough. Same models and tie-break; cached under its own version.
- Gate: the 39 uncertain records of the validation sample, scored against the adjudicated labels, before the full run. A person sees only records still uncertain, failed, or split with low confidence.

## 2026-11-28 · Document types (02b) and abstract enrichment (02c)
- Two-level document types (gtra-doctype-v1): research / evidence_synthesis / scholarly_communication / non_scholarly_record, 29 level-2 types. Rules first (PubMed publication types > title patterns > Semantic Scholar > Crossref/OpenAlex/source type/pages > default), each record keeps rule, signals and strength. LLM (luna + DeepSeek, luna tie-break) only for conflicting signals, reviews without a subtype, weak title-only decisions and short items still without an abstract after 02c. Weak title words (commentary, guideline, protocol, review, dataset) only count when they label the paper (start of title or after ':' '-' '.').
- Abstract enrichment order: free+fast (OpenAlex, PubMed, NCBI DOI->PMID, Europe PMC, Semantic Scholar batch, Crossref, DataCite, OpenAIRE) -> keyed (Lens, CORE, OpenAlex GROBID capped by credits) -> slow title searches (Europe PMC, S2 match, Crossref, CORE, CiNii experimental). CORE runs only with a key (hours without). Acceptance: >= 100 chars, not placeholder; ID match needs title similarity >= 70; title search needs >= 92 and year +/- 1. Abstracts stay on Drive.
- Every record that gains an abstract is re-screened with the v1 prompt under version gtra-screen-v1-abs (03c); 03b then runs on what is still uncertain.
- Run order: 02 dedup -> 02b part A -> 02c -> 02b part B (+ validation sheet) -> 03 (done) -> 03c -> 03b -> 05.

## 2026-11-29 · v1.1 entity layer: pilot first
- Facets: tick_taxa, pathogens, hosts (12 groups), diseases, study_countries (where the work was done), control_tools (14 classes), methods (controlled list), plus tick–pathogen–host–country relations with verbatim evidence.
- Three layers compared on 300 included studies (stratified by class × abstract present): dictionary/regex, PubTator3, LLM (`gpt-6-luna`, `gtra-entities-pilot-v1`).
- Rule: per facet, use the cheapest layer with precision ≥ 0.90 and recall ≥ 0.80; otherwise LLM or dictionary + LLM union. Runs only after v1.0 is frozen. Notebook 06.

## 2026-11-30 · One final decisions table
- Pass 1 had been frozen before the PubMed fill, so 10,542 records were screened on the title only; 03c re-screened them with their abstract (+618 included).
- Bug fixed: 03b wrote pass-2 decisions onto the pass-1 table, dropping the 03c decisions. Now 03b cell 7 writes `works_screened_final.parquet` with every later decision (`gtra_decision_from` = v1 / v1abs / pass2 / inherited_*), and `R.check_final()` proves a table is up to date. Notebooks 04, 05 and 06 read the final table.
- Validation records coded on the title only that now have an abstract are re-checked from the abstract (05, `validation_recheck_with_abstract.xlsx`) before final metrics.

## 2026-11-30 · Human decisions on the hard pass-2 records
- Re-check of validation records coded on the title only (84): 12 include/exclude labels changed after reading the abstract. Final weighted metrics: sensitivity 0.989, specificity 0.991, precision 0.988 (15 errors in 598). The re-check was not blind (model label visible); the blind second reviewer is the control.
- The 75 records still split after pass 2 were coded by hand: 37 include/exclude decisions changed, almost all model includes that are not tick research (newsletters, children's books, agrochemical synthesis for mites). `apply_human()` writes them into the final table (`gtra_decision_from = human`).
- Because pass 2 over-included on hard records, a blind 60-record spot-check of the other pass-2 decisions (03b cell 7c/7d) is required before v1.0.

## 2026-11-30 · Entity pilot: normalization v2 before coding
- First run (29 Nov, on the pass-1 table): most layer disagreement was naming, not extraction — subgenus/life stage in brackets, trinomials, "s.l.", bare genus next to its species, PubTator abbreviations ("R. microplus") left unexpanded, and pathogens abbreviated with a tick-genus initial filed as ticks.
- v2: binomial names, Boophilus → Rhipicephalus, abbreviations expanded per record, bare genus dropped when a species is listed, LLM disease names mapped to the dictionary, entomopathogenic fungi moved to control_tools/biocontrol, dictionary countries skip breeds ("Jersey cows"), "New Jersey/Mexico" and product names, "humans" only from study words. PubTator–LLM agreement on tick names: Jaccard 0.48 → 0.89. LLM answers reused (no new calls).
- Pilot records no longer included after the final decisions are dropped; coding sheet is `entities_pilot_sheet_v2.xlsx`.

## 2026-11-30 · Taxon mentions: as written → resolved, with level and method
- New `taxa_lexicon.py`: NCBI Taxonomy names (scientific, synonyms, common names, acronyms) for ticks (Ixodida), tick-borne pathogen groups and vertebrate hosts (host groups from lineage), ~106k names, built in Colab from the taxdump; plus a curated list of group words and common names in several languages, ambiguous common names resolved only with the study country (else left ambiguous with candidates), and date/place rules (R. sanguineus → s.l. unless sensu stricto; A. cajennense before 2015 → complex; R. microplus in Australia → R. australis; Borrelia burgdorferi → Borreliella, s.l. when stated).
- Each mention keeps: as written, resolved name + taxid, level (species / complex / genus / family / unspecified), method, candidates. New facets: `tick_level` (finest level stated) and `likely_vector` (LLM guess only when no tick is named; stored apart, never counted as a named tick).
- Prompt v2 (`gtra-entities-pilot-v2`) asks for names as written and their level; our resolver, not the LLM, names the taxon. On the pilot, lexicon vs LLM agreement on tick names is 0.94 (normalized).
- Bug fixed: notebook 06 cell 3 still read the pass-1 table; it now reads the final table and stops if it is not up to date.
- Review fixes (same day): no single-word host genera ("Arizona", "Virginia" snakes; "Scopus" bird; "SUS"); "humans" → humans group; Dutch "teken", Japanese ダニ and Korean 진드기 dropped as tick words (they also mean sign / mites); Ornithodoros kept as written when NCBI files the species under Alectorobius; an ambiguous common name whose candidates share one genus resolves to that genus ("deer tick" in Europe → Ixodes); tick_level gold starts from the finest level found; lexicon file is versioned (`LEXICON_VERSION`) and rebuilt when rules change.

## 2026-12-01 · Entity pilot v3 (gtra-entities-pilot-v3) and the gtra_entities JSON column
- Inputs: title + abstract + author keywords (PubMed, else Europe PMC) + MeSH (PubMed indexers). OpenAlex keywords/topics are not used (machine-made from the same text). New cached lookups `pubmed_terms`, `europepmc_terms`. On the pilot: 73/299 records with author keywords, 114 with MeSH; MeSH genus terms already covered by a species in the text are folded into that species.
- New facets: tick_stage, tick_material (whole tick, eggs, saliva/salivary glands, midgut, hemolymph, ovary, cement, proteins/peptides with names such as Bm86, genes/genome/transcriptome, microbiome, cell lines, extracts/toxins), other_organisms + other_kinds (mites, fleas, lice, mosquitoes, sand flies, midges, black flies, tsetse, keds, other flies, true bugs, spiders, scorpions, biocontrol fungi/nematodes, plant sources), study_period (sampling years), habitat, control_outcome, molecular_targets, lab_techniques, one_health. "Mites" can no longer enter tick names.
- Lexicon 2026-12-01 adds ~62k NCBI names for other arthropods and biocontrol organisms (single-word genera and common names excluded except biocontrol genera; "Acari" not mapped to mites); display names cleaned ("[Borrelia] lusitaniae" → Borrelia lusitaniae; "spotted fever group" → Rickettsia (spotted fever group)).
- Every free-text item keeps the original and an English form (`as_written`, `en`); names that fail in the original are resolved through the English form.
- Main dataset: one JSON column `gtra_entities` (schema gtra-entities-1: names as written + resolved, taxid, level, method, sources text/keywords/llm, candidates, notes) + flat `ent_*` columns. `public_json()` removes every verbatim span (evidence, relation evidence, outcome values, period text) for Zenodo; the private JSONL stays on Drive.
- Coding sheet v3 has a "checked (x)" column; scoring uses only rows checked, changed or commented, so coding can be done in parts.

## 2026-12-01 · Pilot v3 run reviewed
- 299/299 extracted (lexicon 2026-12-01, prompt v3). Inputs: 132 records with author keywords or MeSH; 71 with neither abstract nor keywords (title only).
- Agreement with the LLM (Jaccard): tick names lexicon 0.93, dict 0.86, PubTator 0.85; pathogens lexicon 0.89; other organisms 0.92; countries dict 0.80, keywords 0.83; control tools 0.93; molecular targets 0.89. Word lists over-fire on tick_stage (0.21) and tick_material (0.31): background words ("adults", "proteins", "genes").
- LLM likely_vector: 18 records, all with a stated reason; JSON now also stores the guessed genus. Not in the flat columns.
- Post-processing fixes (no new LLM calls): misspelt/glued/bracketed tick names resolved (Heamaphysalis, Amlyomma, I. rixinus, Hya. (Hya.) dromedarii, R. (B.) microplus, Boophilusdecoloratus, ORNITHODOROS-DENMARKI); acronyms kept (TBEV, SFTSV); pathogen group words dropped (viruses, bacteria, spirochetes); markers normalized (citrate synthase → gltA, rompA → ompA); "not_stated" dropped when a stage is given. Not-in-lexicon names fell from ~45 to ~25, mostly non-tick-borne bacteria found in tick microbiomes (Bacillus, Staphylococcus…) and "-like" organisms, kept as written.

## 2026-12-01 · Prompt v4: no MeSH; drivers / factors
- MeSH is no longer an input (USE_MESH = False): indexers add terms from the full text (e.g. "Dogs" for W2148981634, whose title, abstract and keywords never mention dogs). Inputs are title + abstract + author keywords only. MeSH is still fetched and kept for reference.
- New facet `drivers`: one object per factor → outcome link, with factor as written + English, category (23: temperature, humidity/precipitation, climate change, season, altitude/latitude, land use, vegetation, fragmentation, urbanization, host density/wildlife, livestock management, movement/trade/travel, migratory birds, human behaviour/occupation, socio-economic, acaricide practices, resistance mutations, tick genetics, pathogen strain, host immunity/breed, co-infection/microbiome, control programmes, other), outcome (12: abundance, activity, distribution/spread, survival, host infestation, pathogen prevalence, transmission/vector competence, virulence/severity, disease incidence/outbreaks, acaricide resistance, control success/failure, other), direction (increase / decrease / no effect / mixed / not stated) and evidence type (measured association / experiment / model projection / discussed hypothesis). Word-list layer for categories only. Flat columns `ent_driver_categories`, `ent_drivers`.
- Host fixes: tick common names ("brown dog tick", "cattle tick") no longer count as hosts in the word list; "human/animal pathogens", "human health" no longer count as human hosts in the resolver.

## 2026-12-01 · Pilot v4 reviewed; driver categories completed (v5)
- v4 run: 299/299, no MeSH. Drivers: 207 links in 94 records (1 from a title-only record); 206/207 factor wordings found in the text; evidence types: measured 115, discussed 64, experiment 16, model 12; directions: increase 90, not stated 75, decrease 22, mixed 10, no effect 10.
- 60/207 were "other": host age/sex/condition, host breed, tick stage/size, previous tick density, soils, natural enemies, RNAi/protein experiments, biodiversity — plus vague factors. Added categories (soil_geology, biodiversity, natural_enemies, host_species_community, host_traits_age_sex_condition, tick_traits_life_stage, tick_population_density, molecular_mechanism; climate_change_general → climate_general; surveillance_control_programs → control_interventions_programs). `normalize_drivers()` re-files "other" by keywords and drops vague factors ("ecological factors", "each population", "the survey sites"): 207 → 194 links, "other" 60 → 4. Applied to the cached v4 answers (no re-run); prompt v5 carries the new list and the "specific factors only" rule for the full corpus.

## 2026-12-01 · Unresolved names: automatic cleaning + NCBI online + curated additions
- Many "names the lexicon cannot resolve" were our own artifacts: acronyms lower-cased (Tbev, Cchfv), capitalised epithets (Rh. Microplus), invisible characters, glued words (Ixodesticks), the LLM's English form not used (Taubenzecken -> pigeon ticks), stage/group words (Larvae, Human pathogens). Fixed in `clean_llm_name`, `norm_item`, and by resolving (as written, English) pairs.
- `data/lexicon/curated_additions.csv` (repo) + `curated_additions_local.csv` (Drive): term -> name/facet/level, or facet "ignore" for non-taxa (e.g. IRS3, a tick protein). The Resolver loads both, so every decision applies to all later runs.
- Notebook 06 cell 9 builds `names_to_review.xlsx`: unresolved names after cleaning, looked up in NCBI Taxonomy online (cached `ncbi_names`); a unique exact match whose NCBI division fits the facet is accepted automatically (homonyms such as Bacillus bacteria vs stick insects are resolved by division). Cell 9b saves your decisions. On the user's list of 45: 23 resolved automatically, 8 accepted from NCBI, 14 left to review.
- CJK tick words matched without word boundaries; Czech/Ukrainian tick words added. Japanese ダニ alone is left for review (also means mites).

## 2026-12-01 · LLM help for unresolved names; pathogen groups
- After automatic cleaning and NCBI, gpt-6-luna (`gtra-names-v1`) classifies each remaining name with one record title as context: kind (tick / microbe / other organism / host / protein_or_gene / group word / stage / place), corrected full name (typos, abbreviations, names cut short), level and tick-borne status. A correction is applied only when the lexicon or NCBI confirms it; proteins, group words, stages and places are proposed as "ignore". On the user's 21 unresolved names (simulated LLM answers): 4 left to review (Qinghai Lake viruses 1–3, KURV).
- Pathogens now carry a `group`: tick_borne | tick_symbiont | tick_associated_virus | other_microbe | unknown (curated kind wins; then symbiont patterns, tick-borne genera and viruses, the LLM's tick-borne answer, else other_microbe). New flat column `ent_pathogens_tick_borne`, so microbiome bacteria (Staphylococcus, Bacillus…) and non-tick parasites (Plasmodium, Leishmania) no longer mix with tick-borne pathogens.

## 2026-12-02 · Pilot review: other layers vs LLM; regions; v6
- Items found by word lists / resolver / PubTator / keywords but NOT by the LLM were read in context (random samples of 9–14 per facet, 13 facets, ~170 items). Right: tick names 2/14, pathogens 2/8 (+6 only a naming difference), hosts 0/13, countries 1/14, diseases ~1/14, habitat 2/14, tick stage 4/12, tick material 1/14, control outcome 2/14, lab techniques ~5/14, study period 5/9 (separate periods the LLM merged), driver categories ~3/14, control tools 2/5. Overall ~15–20%: mostly background mentions ("vector of Borrelia and TBEV"), comparison countries ("clustered with strains from Uganda, Sudan"), host age words ("adult animals"), pathogen genes counted as tick material, and parsing errors.
- Decision: with an LLM answer, categorical facets come from the LLM only (word lists only for records without an LLM answer; molecular markers still united). Names: the LLM decides what is studied; resolver/keyword names not reported by the LLM stay in the JSON with role "mentioned" and are excluded from the flat columns.
- Fixed: word-list epithets ("Hyalomma belongs", "Amblyomma parasitizes", "-infected"), "ranch" inside "branches", "hair-dwelling", "Rocky Mountain spotted fever" as mountain habitat, driver word-list categories renamed to v5; Borrelia vs Borreliella (display Borrelia, NCBI taxid kept; "Borrelia X" resolves when NCBI only has Borreliella X); wild boar / feral pigs / javali / javaporco -> wild_mammals, domestic pigs -> pigs (curated additions).
- Regions: 51/299 pilot records name a region; 21 of them had no country, and the LLM put regions in study_places unstandardized. Prompt v6 adds `study_regions` (as written + English + type: continent / UN sub-region / biogeographic / economic-political / named area / global, given even when no country is named) and `geographic_scope` (local / national / multi-country / regional / global / not applicable). Countries are mapped to UN sub-regions and continents (country_converter). Study periods become a list (separate surveys kept apart). Flat columns: ent_regions, ent_un_subregions, ent_continents, ent_scope; JSON schema gtra-entities-2.

## 2026-12-02 · Organism kinds extended; group names kept; user name decisions
- User decisions added to `data/lexicon/curated_additions.csv`: KURV = Kuriyama virus (tick-associated virus); Coltivirus = Colorado tick fever virus (tick-borne); "H N influenza virus" = H1N1 influenza virus (subscripts lost; other microbe); Aphids (other insect), Collembolans (Collembola, other arthropod), Earthworms / Worms (worm) kept as groups.
- Rule: group names of organisms are information, never ignored. The names LLM step (gtra-names-v2) also returns an estimated `organism_kind` and an English form; a group of organisms becomes an edit with that kind.
- New kinds: bee_wasp_ant (Hymenoptera), other_insect (Hemiptera, Coleoptera, Lepidoptera…), other_arthropod (incl. Collembola), worm (Annelida), helminth (Nematoda, Platyhelminthes; nearest-anchor rule keeps entomopathogenic nematodes as biocontrol). Lexicon 2026-12-02b adds these NCBI groups (~250k names). Group words in English, French, German, Portuguese, Spanish and Czech (with and without diacritics: vosy, sršně, včely, komáři, ovádi, mouchy, blechy, roztoči, klíšťata). Extraction prompt bumped to gtra-entities-pilot-v7 (kind list); files named _v7.

## 2026-12-02 · Nothing dropped: "move" instead of "ignore"; free-living vs parasitic worms
- Non-organisms found among organism names are moved, not dropped: proteins/genes/antigens -> `molecules` (new list in the JSON and the prompt: named molecules of any organism, with the organism when stated, e.g. Bm86 / R. microplus, OspA / B. burgdorferi); life stages -> tick stages; places -> study places. Curated facet values: molecule, stage, place (IRS3 now = molecule). "ignore" is left only for empty group words ("human pathogens"); the pathogens themselves are extracted separately. New flat column `ent_molecules`.
- Worms: free_living_worm (Annelida; Nematoda and Platyhelminthes by default, e.g. C. elegans, planarians) vs helminth (parasitic clades: Spirurina incl. filariae and ascarids, Trichinellida, Neodermata = flukes/tapeworms, Strongyloididae, Strongyloidea, Trichostrongylidae, Ancylostomatidae, Mermithida, Trichuridae); entomopathogenic Steinernema/Heterorhabditis stay biocontrol. Lexicon 2026-12-02c.
- Ticks kept strictly separate (2026-12-02): an LLM name in any organism list that the lexicon knows as another kind (e.g. a mite in the tick list) is moved to the right list (note "moved"); a tick name kept as written must have a tick genus or a short genus form to enter `ent_tick_taxa` (`confirmed_tick`). Check on the v4 pilot answers: 0 non-ticks among 407 tick names; nothing to move.

## 2026-12-02 · Pilot v7 review → v8

- **Drivers:** "climatic conditions/factors" was wrongly treated as vague and dropped; 23 records with clear driver
  words (climate, temperature, humidity, acaricide resistance) had none. v8 prompt includes lab experiments and
  distribution models; "climatic" kept as climate_general.
- **Regions:** "worldwide" / "different parts of the world" set scope = global (not a region); events
  ("sub-Saharan drought") are not regions.
- **Kinds:** new kinds `vertebrate` (non-host vertebrates, e.g. predators) and `plant` (non-acaricidal plants).
  Microbes are never "other organisms" (→ pathogens, with a pathogen group); parasitic worms are never pathogens
  (→ other organisms, helminth). LLM kind kept when the lexicon has none; group names ("Worms") kept with a name.
- **Old "ignore" decisions** for group words and proteins (before the "nothing dropped" rule) are dropped when the
  curated lists are read; an ignore never wins over a real entry for the same term.
- **Names:** other-organism genera (Varroa, Pheidole…) kept in the lexicon; free text still ignores bare genera but
  a name given as an organism (resolve_name) matches them; NCBI-confirmed names take their kind from the NCBI lineage.
- **User's 52 name decisions** reviewed and moved into the repo curated list (vertebrates, ants, microbes fixed;
  the 6 open names decided). New local decisions go to `curated_additions_local_v8.csv`.
- **likely_vector** dropped when a tick is named (e.g. "winter tick" resolves to D. albipictus).
- JSON `extractor` label now the real prompt version (v7 files said v4).

## 2026-12-02 · Pilot v8 review → v9

- **Root cause of missing drivers:** since molecules were added to the base prompt (v7), the v4 `.replace()` that put
  `drivers` into the final "keys" line no longer matched, so v5–v8 never asked for the drivers key in the output list;
  the model filled it only for 43–46 records (v4: many more, e.g. climate and temperature papers). Fixed (v9) and a
  test now checks the keys line lists every field the validators read.
- Curated lists: a reviewed row (repo) wins over an automatic local row for the same term, and one organism list per
  term (Bobcats/Coyotes stay hosts). A name known under any organism list counts as resolved (no re-queue).
- Microbiome phyla (Proteobacteria, Firmicutes, Actinobacteriota, Bacteroidota) = other_microbe, current NCBI names.
- Tick typos from the v8 review (Rhiphaephalus…, R. e. evertsi, A. varum) and R. sanguineus tropical/temperate
  lineages (→ R. sanguineus s.l.) added to the repo list.

## 2026-12-02 · Organism kinds decided by the LLM, stored once

- A name the lexicon knows as an organism but without a kind (Nematoda, Platyhelminthes, any new one) goes to the names
  step (`need = kind`). The LLM judges the kind from the record's title (worms of a bird -> helminth; soil fauna ->
  free_living_worm); the decision is written to the local curated list and reused in every later run.
- Names prompt v3 (`gtra-names-v3`): kind is judged in the record's context.

## 2026-12-02 · Pilot v9 review

- Drivers restored: 140 records with drivers (v8: 43), 315 factor links (v8: 116); only 4 records with driver words
  and no drivers, all defensible.
- Group-level organisms (Nematoda, Platyhelminthes) now reach the names step so the LLM sets their kind; ignore
  decisions are reported by resolve_name so ignored names are not asked again; only the exact old notes
  "LLM: group_word" / "LLM: protein_or_gene" count as the old policy.
- Lower-case genus names from the LLM ("borrelia") are capitalised before resolving.
- (v9 re-run) Names you set to "ignore" are skipped in the JSON and layers too ("three genera" no longer kept as a
  tick). Nairo-like / nairoviruses without a known tick-borne genus = tick_associated_virus (not other_microbe).

## 2026-12-02 · Driver links typed (user decision)

- Every factor link carries `link_type`: `intervention` (control products/programmes and their efficacy,
  category control_interventions_programs), `mechanism` (gene knockdown, proteins, immune molecules,
  category molecular_mechanism) or `driver` (all ecological/epidemiological factors). Nothing dropped: all stay in
  the JSON. Flat `ent_drivers` / `ent_driver_categories` and the coding sheet's driver rows keep `driver` only; new
  flat columns `ent_intervention_links` and `ent_mechanism_links`. Post-processing only (no new LLM run).
- Pilot v9: 261 driver links in 107 records, 29 intervention links (24 records), 25 mechanism links (17 records).

## 2026-12-02 · Data dictionary draft v0.1 agreed points; prompt v10

- Dataset organised in nine blocks (record, organisms, where, when, study, control, drivers, one_health, relations),
  three layers (wide papers table with flags; long tables incl. ONE combined `paper_organisms`; reference tables).
- `study_design` (main) + `study_designs` (all): field_survey, clinical, lab_experiment, control_trial,
  molecular_genomic, taxonomy_morphology, modelling_mapping, questionnaire_kap, review_synthesis, method_development,
  other. `clinical_case` and `clinical_epidemiological` merged as `clinical` (user, 2026-12-02).
- World Bank income group added to `ref_countries` (+ `geo_income_groups` in layer A); `ctrl_value` (numeric control
  results) kept in `paper_control` (user, 2026-12-02).
- Prompt v10 = v9 + study design (also in the keys line; test checks it).

## 2026-12-02 · Prompt v11: study design from titles (user decision)

- v10 put 22/299 papers in `other`, 15 of them title-only. v11: judge the design from the title when it is clear;
  `unclear` only when the title gives no hint; `other` = editorial, opinion, news, proceedings; new design
  `social_science` (qualitative, policy, anthropology, history, economics).

## 2026-12-02 · Dataset builders (src/gtra/dataset.py)

- `to_v3`: gtra-entities-2 record -> nine-block record (schema gtra-entities-3), one organism shape for ticks,
  pathogens, hosts and other organisms (`type`, `name`, `taxid`, `level`, `group`, `role`, `confirmed`…).
  Guessed vectors are organisms with role `guessed`.
- Relations resolved against the same record's organisms; tick group words -> "Ixodida (unspecified)"; host words
  -> "<group> (group)"; countries -> ISO3; `rel_resolved` marks the rest (pilot v11: 91 % resolved).
- Layer A `papers` (86 columns: lists, flags, counts), layer B six long tables, layer C `ref_taxa` (NCBI lineage
  from the taxdump), `ref_vocabulary`, `ref_countries` (+ World Bank income group from the WB API, cached),
  `ref_curated_names`. Public files carry no verbatim text; control values kept as `ctrl_value_pct` (numbers).
- Pathogen type (bacteria/virus/protozoa/fungus) from the NCBI lineage when available, else name rules.

## 2026-12-02 · Host species kept (bug fix)

- Host taxa were built from the text only (`taxa("hosts", [])`), so every host was role "mentioned" and the papers
  table had no host species (0/299). Now the LLM's `hosts_written` feed the host taxa: 196 studied host entries,
  host species/genus in 114 papers (groups in 165). Group words ("rodents", "febrile patients") add their group;
  breeds ("Holstein cows") keep their name with the species group and level "breed". No new LLM run needed.
- Host breeds / local names with no group ("Nelore", "Gyr", "Collies") go to the names step (`need = host_group`):
  the LLM gives the host group and, when clear, the species (Nelore -> Bos indicus, cattle; Collies -> Canis lupus
  familiaris, dogs); the species is accepted only if the lexicon confirms it; stored once in the local curated list.
  Names prompt v4 (`gtra-names-v4`).

## 2026-12-02 · Notebook 07: full-corpus extraction

- 07_entities_full.ipynb runs prompt v11 on all included papers (≈ 33,259) in chunks of 1,500, resumable, sharing
  the pilot's LLM cache (the 299 pilot answers are reused). Cell 6a estimates tokens, time and cost before any call;
  `RUN_LLM = False` by default.
- Names step from the record JSON (`E.names_from_records`): unknown names, kindless organisms, hosts without a group.
- Layers written to entities_full/release_v11/public and /private; cell 10 prints coverage checks to compare with
  the pilot. `rec_class` and `rec_count_as_study` added to the papers table.

## 2026-12-03 · Full run v11 review

- Full run complete: 33,259 / 33,259 papers answered (≈ 8 h 13 min, 0 failures). Names step: 6,211 names
  (5,549 unknown names, 662 hosts without group); 914 accepted from NCBI, ~4,400 decided by the LLM with lexicon/NCBI
  confirmation; 923 left undecided.
- The layers were built from records written BEFORE the name decisions (records 04:45 UTC, 8b 05:24, layers 06:06):
  cell 9 now refuses to run when the decisions are newer than the records.
- Tick family words the LLM called group words ("ARGASIDEA", "ixodideans", "Hematophagous ixodidae", "иксодовых клещей")
  are now resolved to Ixodidae / Argasidae (curated patterns), never ignored. A tick named with its stage ("lone star
  nymphs") keeps the tick (edit), it is not moved to stages. A reviewed repo decision wins over any other decision
  for the same term.
- Pathogen group words kept by the names step ("RNA virus", "related spirochetes", ~765) stay in paper_organisms
  (level unspecified) but no longer count in `path_names` / `path_n`; new flag `path_any` (any pathogen/microbe).
- Notebook 07 runs top to bottom ("Run all"): 7 records (first pass) -> 8 names step -> 8b apply decisions ->
  8c records rebuilt with the decisions (`E.write_records`) -> 9 layers -> 10 checks. Cell 8 keeps the decisions
  typed earlier in names_to_review_full.xlsx (never erased by a rerun). `RUN_LLM = False` keeps Run all free.

## 2026-12-03 · Full run, second pass (Run all) — short curated terms

- Second full pass applied ~5,600 automatic name decisions: unconfirmed names 12,102 -> 3,285; organisms table
  146,893 -> 168,653 rows. But distinct confirmed tick taxa fell 985 -> 665 and some species lost papers
  (H. marginatum -121, H. anatolicum -111, R. turanicus -78, I. hexagonus -60): the names step had stored one paper's
  abbreviations as global terms — "H." / "H. spp." as ignore (blocked every "H. marginatum"), "R." / "I" as ticks,
  "Man" / "Doe" as hosts, "CNS", "NOD", "HIV" as pathogens — and they matched in every abstract.
- Fix: curated terms of one token ≤ 4 characters, and pathogen/host group words (level unspecified), are used only for
  a name given alone (an LLM name, `resolve_name`), never in free text; 1-letter terms are dropped; short ignores
  ("Rh.", "LST") are dropped. Pilot check after the fix: tick species 66.9 %, pathogen 33.4 %, host species 40.1 %
  (same as before the full run).

## 2026-12-04 · Full run, third pass — species recovered; generic host words

- After the short-terms fix: H. marginatum 686 -> 838 papers, H. anatolicum 687 -> 820, R. turanicus 429 -> 512,
  I. hexagonus 157 -> 218 (all above run 1); pathogen mentions 20,042 -> 5,634; tick species named 70.6 %.
  Distinct confirmed tick taxa 673 (run 1: 985 included 312 misspellings kept as written, now resolved).
- Generic host words resolved by the names step from ONE paper's title were global terms ("Animal" -> dogs,
  "Livestock" -> cattle, "Offspring", "Pastoralists"): 2,729 + 2,360 false host mentions. `GENERIC_HOST_RX`: such
  words are never stored as names (dropped from the curated lists when read), never queued, and in a record they only
  add their group when the word names one. Host breeds/local names without a species are used for LLM names only.

## 2026-12-04 · What is behind each host group (user question)

- Every host group of a paper is explained in the public data:
  - `paper_organisms` gets `org_basis` (scientific_name, common_name, breed_or_local_name, group_word, llm_name) and
    `org_label_en` (the English name used in the paper, ≤ 5 words, e.g. "Nelore cattle", "patients");
  - a group with no named species gets its own row (`org_level = group`, basis group_word), so no group is unexplained;
  - the papers table gets `host_detail`: "cattle: Bos indicus (Nelore cattle) | humans: group word only".
- Post-processing only: rerun cell 9 of notebook 07.

## 2026-12-04 · Notebook 07 cell 9 fetches the latest code itself
Rerunning cell 9 alone reused the old code in Colab (cell 1 does the `git pull`), so the host-group columns did not appear (papers stayed 90 columns, paper_organisms 148,997 rows). Cell 9 now pulls, reloads the modules and stops with a clear message if the code is still old.

## 2026-12-04 · Host labels and bare adjectives
- `org_label_en`: a trailing "(Latin name)" is removed ("moose (Alces alces)" -> "moose"); a label naming another class of animal is dropped (e.g. "indigenous cattle" on a bird), with a short list of false friends kept (guinea pig, prairie dog, flying fox...).
- Guessed vector ticks get `org_basis = llm_guess` (they were blank: 2,151 rows).
- "Indigenous" (and other bare adjectives: native, local, crossbred, feral...) can no longer become a global host name. One paper on indigenous layer chickens had taught "Indigenous" -> Gallus gallus, which then put chickens in ~35 cattle/goat/horse papers.

## 2026-12-04 · Full-text toolkit (`src/fulltext`) and notebooks 08-10
A new, project-agnostic package replaces harvesters v2-v5 (which mixed downloading and parsing, ran one paper at a
time, and wrote three separate folders). Notebooks: `05_fulltext/08_fulltext_harvest`, `09_fulltext_coverage`,
`10_fulltext_sections`.
- One store per project (`ticks_research/fulltext_store`): raw files once, `manifest.parquet`, cached lookups,
  attempt logs, an inbox for files fetched by hand.
- The three old folders (`RESEARCH/TICKS/ticks/fulltext`, `fulltext2`, `fulltext3`) are imported first: each file is
  re-sniffed (old runs saved HTML as .bin), re-validated and matched to the current works by OpenAlex id, else
  DOI / PMID / PMCID. Old section JSON is kept only for works whose raw file was lost.
- Speed: batched lookups (OpenAlex 50/call, Europe PMC 50 DOIs/query, Semantic Scholar 500/call), PMC full text 100
  articles per request, 16 works in parallel with per-website limits, blocking websites skipped after 25 refusals.
- Coverage: ranked candidates (JATS > published PDF > accepted > preprint > landing page), 12 publisher URL
  rewrites, PDF discovery in landing pages, three modes (fast / balanced / max).
- Quality: every file validated (PDF text layer, JATS body, HTML full text vs abstract page / paywall / bot check)
  and identity-checked against the title; language-aware, so a paper in Spanish with an English title in OpenAlex
  is kept as "uncertain", not rejected (found on the live test).
- NCBI's ID converter refuses scripted clients from some machines (403 seen here); Europe PMC batch search gives
  the same PMCIDs plus open PDF links, so it is the main route and the converter only a bonus.
- Parsing: one canonical section vocabulary (front / body / back, 6 languages) for all projects; JATS > GROBID TEI
  > PyMuPDF layout parser > HTML > old JSON; subsections inherit their parent's label.
- Live test (40 random included papers, balanced then max): 19 full texts (7 JATS, 11 PDF, 1 HTML), all identity
  checks passed; failures were closed-access papers, bot checks and login walls.

## 2026-12-04 · Full text: first run checked; PMCID lookups widened; publisher XML; one-time legacy import
- First real run: old folders imported for 11,150 works (fulltext 9.4k files, fulltext2 1.4k, fulltext3 0.4k:
  fulltext3 is almost a copy of fulltext, duplicates skipped). XML: 6,211 from old folders + 458 new from PMC;
  PMC returned "no body" for 973 (publisher allows reading on PMC but not XML download). The session stopped after
  1 h 50 of harvesting with 9,380 works pending (Colab disconnect, not the time budget).
- PMCIDs cannot be computed from other ids: NCBI assigns them. They can only be looked up. Sources now: OpenAlex,
  Europe PMC batch (DOI / PMID), NCBI elink pubmed -> pmc (new `pmclink`, 50 PMIDs per call; ~1.7% more of the
  PMIDs still without one, i.e. ~190 works), Europe PMC title search for works with no DOI and no PMID (new `title`,
  max mode only; 0 of 8 found in a test: these are mostly local journals outside PubMed).
- Publisher JATS: PLOS (all journals through the plosone path) and Pensoft (ZooKeys etc.) in the JATS lane.
  Small gain (6 PLOS + 9 Pensoft works lacked XML) because these journals already deposit in PMC.
- Notebook 08 cell 4 runs the legacy import once and writes `legacy_import_done.json`; an import done before the
  marker existed is detected from the manifest. FORCE_LEGACY = True to run it again.

## 2026-12-04 · Full text: OpenAlex PMCIDs fixed, quieter logs, store check after disconnects
- Bug: OpenAlex writes PMCIDs as https://www.ncbi.nlm.nih.gov/pmc/articles/7900554 (no "PMC"); norm_pmcid rejected
  that form, so every OpenAlex PMCID was lost (the run still had 7,571 from Europe PMC). Fixed; OpenAlex answers
  cached with the old rule are asked again once (cache schema 2). Works that gain a PMCID get the PMC XML upgrade.
- MuPDF colour-profile errors and trafilatura "discarding data: None" warnings silenced (harmless).
- Store.verify() (notebook 08 cell 3): manifest paths whose file is missing on Drive go back to 'pending'.
- Legacy import of the first run checked on Drive: XML files are copies (same size) in files/jats/<xx>/; old folders
  untouched. 28,251 legacy files were duplicates ("already_have"), 1,840 rejected by the checks (abstract pages 1,050,
  paywall pages 365, wrong paper 176, one-page stubs 169, bot pages 52, XML without body 23, unknown 7).

## 2026-12-04 · Full text: preprint servers
- New lookup `preprints` (balanced and max modes): for works still without full text, Europe PMC's "Preprint in" links
  (loaded from Crossref; already inside the batched epmc answers) are resolved 50 per query to the preprint's DOI,
  server and PDF links; in max mode also a preprint title search (near-exact title, year within 2).
- Direct routes per server, for a work that is itself a preprint or for its linked preprint: bioRxiv / medRxiv (JATS
  API, new 10.64898 prefix included), Europe PMC preprint full text (JATS, no bot wall), Research Square, SSRN,
  Preprints.org, Authorea, OSF family (OSF Preprints, AfricArXiv, PsyArXiv, SocArXiv...), EcoEvoRxiv, SciELO
  Preprints, Zenodo (API, PDF files only), arXiv, PeerJ Preprints, ARPHA Preprints, ScienceOpen, F1000 family,
  ChemRxiv, TechRxiv, JMIR Preprints. Text from a preprint is marked version = preprint / submittedVersion.
- Tested here: Research Square, EcoEvoRxiv, SciELO Preprints, Zenodo and Europe PMC preprint XML download; SSRN,
  Preprints.org, Authorea, PeerJ and bioRxiv's own XML files answer 403 / bot check from this machine (kept: Colab
  may pass; refusing hosts are skipped after 25 refusals). Expected gain is modest: 1 of 400 random works without full
  text had a linked preprint; Europe PMC holds the text of 22 tick preprints.

## 2026-12-04 · Full text: doi.org followed before download, refusals counted per site, coverage run reviewed
- First complete run (notebook 09): full text for 13,693 / 33,259 works (41.2%): JATS 6,669, PDF 6,336, HTML 688;
  identity confirmed 13,156, uncertain 144, not checkable 393 (scanned PDFs etc.). Missing: no OA copy 12,340,
  abstract-only pages 2,740, refused 2,302. Coverage by publisher: BMC 100%, PLOS 99%, Frontiers 100%, MDPI 94%,
  Elsevier 21%, Wiley 23%, Taylor & Francis 15%, Entomological Soc. America 6%.
- doi.org links took 7,152 attempts at a median of 15 s for a 5% success rate, and a blocking publisher behind
  doi.org was never skipped. Now: the redirect is read first (Location header only, 8 requests/s allowed), a blocked
  publisher is skipped before any download, and refusals are counted per registrable site (all wiley.com journal
  subdomains together). Benchmark (300 works): 129 full texts (128 before), harvest 2.2 min (2.6 before).
- 1,174 works counted as "papers" are Plazi taxonomic treatments on Zenodo (single species accounts, mostly cut from
  one checklist); their "full text" is a short treatment.html. Raised with the user as a corpus question.
- bs4 XMLParsedAsHTMLWarning and trafilatura ERROR lines silenced.

## 2026-12-04 · Full text: official server-specific routes (PMC cloud, bioRxiv/medRxiv TDM archive, arXiv export)
- PubMed Central: PMC Article Datasets on AWS (`s3://pmc-oa-opendata`, public, no account; XML + PDF + text of
  open-access articles and author manuscripts, one folder per PMCID.version) is the official bulk route since the
  FTP service was retired (Aug 2026). Used after efetch / Europe PMC; gives the PDF when the XML has no body
  (tested: PMC2640882, XML without body, PDF accepted). Present for ~1 in 15 of the 973 "no body" records.
- bioRxiv / medRxiv: www.biorxiv.org / www.medrxiv.org (where the API's JATS links point) answer a bot wall to
  scripts. The official text-mining route is the monthly `.meca` archive (`s3://biorxiv-src-monthly`,
  `s3://medrxiv-src-monthly`, requester pays, AWS keys needed, no redistribution). New module `rxiv_meca`: month
  from the API's version date, month indexed once by reading only each zip's directory and XML header (ranged
  reads, cached in <store>/meca_index), then only the paper's XML and PDF are read. Optional: used when the Colab
  secrets AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY exist (RXIV_ARCHIVE = "auto"). Untested against the live
  bucket from here (no AWS account); the ranged zip reader is unit-tested. In the corpus: 93 bioRxiv/medRxiv works,
  41 still without full text.
- arXiv: PDFs from export.arxiv.org (the host arXiv asks automated clients to use), 1 request / 3 s.

## 2026-12-04 · Notebook 10: GROBID start fixed, own server first, PyMuPDF splits redone with GROBID
- The local GROBID build failed in 10 s: Colab ships Java 11, the starter only installed Java when none existed,
  and GROBID 0.8 needs Java 17+. Now a JDK >= 17 is found or OpenJDK 17 installed, and gradle runs with that
  JAVA_HOME; a failed build is reported at once with gradle's "What went wrong" lines.
- USE_GROBID = "auto": the GROBID_URL secret first (Hugging Face Space woken, HF_TOKEN sent for private Spaces),
  then a local server. split.run(redo_parsers=("pymupdf",)) re-splits PDFs that an earlier run split without GROBID.

## 2026-12-04 · Notebook 10: GROBID build fixed for real (latest release on Java 21), parsers combined, RU/ZH headings
- Cause of the failure: notebook 02c's starter built the latest GROBID release; the new starter pinned 0.8.2, whose
  Gradle 7.2 cannot run on Colab's Java 21 ("Unsupported class file major version 65"). Now: latest release (0.9.1,
  Gradle 9, runs on Java 21); 0.8.x gets Java 17. Source by wget, else Python download, else shallow git clone.
- Maven Central throttles shared IPs (429 seen here while gradle fetched libraries): the build is retried up to 4
  times; downloaded libraries stay cached, so each retry needs fewer requests. Verified here: GROBID 0.9.1 built and
  answered on Java 21.
- 10 stored PDFs through GROBID: GROBID reads references (9-78 per paper vs 0-3) and tables far better, but often
  splits sections worse than the layout parser (Portuguese PDFs: no headings found). The document now takes its
  sections from the best-scoring split and references, tables, funders and keywords from whichever parser found
  most (column `borrowed`).
- Russian and Chinese section headings added to the taxonomy (CyberLeninka alone gives 424 works).

## 2026-12-04 · Notebook 10: part files merge again (one type per column)
- First GROBID run: 6,333 PDFs split in 50 min (GROBID 0.9.1 built in 4.3 min). The final merge failed
  (ArrowTypeError on has_introduction): a part holding a 'none' row had its flags stored as text, the others as
  booleans. Parts and merged tables now go through one tidy step (flags nullable boolean, counts numeric, rest text),
  also when reading old parts, so rerunning cell 4 merges what is already split without parsing again.

## 2026-12-04 · Notebook 10: GROBID never answered in the Colab runs - failures now visible, server checked
- Merge fixed: documents / sections / references / objects / text_blocks written (00:12 UTC).
- But in both GROBID runs (22:08 and 23:28 UTC) GROBID answered no request: sampled parts show only the PyMuPDF parser
  tried, 0.5 s per PDF (GROBID needs 1-3 s). The server was ready at cell 3, then stopped; grobid_pdf() returned None
  and the split silently used PyMuPDF. 4 parallel requests work on GROBID 0.9.1 (tested here: 12/12).
- Now: every GROBID failure is kept in parsers_tried ("grobid_failed" + reason), 503 (busy) is retried, the progress
  line counts GROBID successes and failures per batch, the server is checked before each batch (restarted once,
  its log tail printed, else the run stops), and PDFs that never got a GROBID answer are redone on the next run.
- Sample of the final tables: GROBID-run PDFs q >= 0.6 for 61% (median 0.80), introduction 65%, methods 60%,
  results 59%, discussion 58%; references median 2 (PyMuPDF only), tables 0.

## 2026-12-04 · Notebook 10: real cause of the GROBID failures - lost executable bit
- With failures now visible, Colab showed "GROBID ok 0, failed 500 (http_500 500)": the server was alive but every
  PDF got HTTP 500. Cause: start_local() unpacked the GROBID zip with Python's zipfile (added as a fallback today),
  which drops executable bits; GROBID then cannot run its PDF reader grobid-home/pdfalto/lin-64/pdfalto. Notebook 02c
  used the `unzip` command and the local test a git clone, both of which keep them. Reproduced here: without +x ->
  HTTP 500; after chmod +x -> 200, no restart needed.
- Fix: `unzip` first (zipfile only as a last resort), and gradlew + pdfalto binaries made executable on every start,
  also for an already-running server. A batch where every GROBID request fails now stops the run after that batch.

## 2026-12-05 · Notebook 10 complete with GROBID
- GROBID answered 6,330 of 6,333 PDFs (1 timeout, 2 HTTP 500) in 208 min (~2 s / PDF with 4 parallel requests).
- Tables: documents 14,183 | sections 193,202 | references 464,732 | objects (tables, figures) 81,738.
  Chosen parser: JATS 6,613, GROBID 4,142, PyMuPDF 2,191 (GROBID tried, layout split scored better; references and
  tables borrowed from GROBID), HTML 697, old section JSON 466, none 74.
- Text blocks for extraction: methods 9,982 works, results 9,889, back matter 7,400, abstract 14,109.
- Cell 7 rewritten without groupby.apply (pandas deprecation warnings).

## 2026-12-05 · Full-text extraction pilot (notebook 11)
- Question: what do Methods / Results / back matter add to the abstract-based entity extraction, field by field, and is
  what they add correct? Decides whether (and for which fields) a full run over ~10,000 full texts is worth paying.
- Design: 200 papers with a Methods block from a well-split full text (score >= 0.6), stratified by source
  (JATS 40%, GROBID 25%, PyMuPDF 20%, HTML 15%), sample fixed in pilot_sample.parquet. Same prompt v11 + a note on the
  extra sections ("only what THIS study did or found"), same validator, version gtra-entities-ft-pilot-v1, one paper
  per call; record = title, abstract (3,500), methods (9,000), results (7,000), back matter (1,500 characters).
  The abstract answers in the v11 cache are the comparison (no new cost).
- Outputs: comparison.parquet (paper x field: gained / lost items), summary by field and by source, and
  fulltext_pilot_review.xlsx (gained / lost items for 40 papers, `correct` column for the user).

## 2026-12-05 · Full-text pilot reads the whole article (pilot v2)
At the user's request the pilot sends the whole article with no limits: every section in reading order, every table
(as text) and every figure caption, with no character truncation anywhere (title, abstract, keywords, body). The
validator keeps every item for this run (`E.uncapped()`, per thread); the abstract run keeps its caps (30 items per
list, 20 relations, 10 periods), so its cached answers are unchanged. Only the bibliography is left out by default
(`INCLUDE_REFERENCES = False`), because it lists other studies, which the prompt tells the model to ignore. The
prompt note now says to read everything and to list every item. FT_VERSION -> gtra-entities-ft-pilot-v2.

## 2026-12-05 · Full-text pilot v3: title, abstract, keywords, full Methods + Results only
User decision: for entities, the model reads only the title, abstract, keywords and the Methods and Results parts,
each in full (no truncation, no item caps). Sections sent: canonical methods, results, results_discussion and
case_report (the case presentation), in reading order. Introduction, Discussion, conclusion, back matter and
references are not sent; tables and figure captions only if INCLUDE_TABLES = True (default False).
FT_VERSION -> gtra-entities-ft-pilot-v3.

## 2026-12-05 · Full-text pilot: code check and fixes (still v3)
Checked against the user's spec (title, abstract, keywords, full Methods + Results, nothing cut). Fixed:
1. Keywords were never sent (the sample had no kw_author). Now: author keywords from notebook 07
   (entities_full/keywords.parquet), else the article's own keywords from the parsed documents.
2. Papers without an abstract now get the article's own abstract (documents.abstract).
3. compare() read tick_mentions at the top level, where the v11 object has none (it is in detail): the tick
   species comparison would have been empty. _items now falls back to detail.
4. Removed the fallback to text_blocks (capped at 20,000 characters in notebook 10); only full sections are sent.
All in F.prepare(); tested, plus a dry run of cells 4-10 on synthetic files.

## 2026-12-05 · Full-text pilot: compare names on their accepted name
The first pilot run (200 papers) showed many "lost" tick species and pathogens that were only different wording
(abstract "Borrelia", full text "Borrelia burgdorferi s.s."; "I. ricinus" vs "Ixodes ricinus"). compare() now takes
the notebook 07 resolver (NCBI lexicon + the user's name decisions): tick, pathogen and other-organism names are
matched on their accepted name. New columns: refined (abstract genus named as a species in the full text; not
counted as lost), refines (gained items that only make an abstract item more precise), generalised (abstract
species given only as its genus in the full text; still counted as lost). A place moved between study_places and
study_regions is not lost or gained. Summary also shown for primary studies only (count_as_study), because reviews
list what the reviewed studies found. Review sheet: study column, note column, keeps the answers already typed.
No LLM cost: cells 7-10 rerun on the saved answers.

## 2026-12-05 · Full-text pilot v4 (after evaluating v3 on 200 papers)
v3 findings: big, plausible gains for places, sampling period, lab techniques, gene targets, hosts, countries;
real losses small once names are matched. Problem: Methods/Results organisms that are only lab tools were listed
as pathogens (E. coli in 13 papers as cloning host, Pichia, M13 phage, Candida / Micrococcus test strains,
specificity panels, phylogeny reference strains, 14 "uncultured bacterium n" labels, a tick species as pathogen).
v4: FT_NOTE rules against lab-tool / control / panel / reference organisms and clone-OTU labels, 'other' only if
nothing fits; validate_ft drops clone/OTU labels and 'other > other'. Comparison: tick and pathogen group words
("ticks", Ixodida, "virus") replaced by named taxa count as refined; places matched when one name contains the
other ("Hokkaido Japan" ~ "Hokkaido") or the place is a study country. Reviews flagged by study design
(review_synthesis), since count_as_study marks every sampled paper as a study. Cell 7b compares v3 and v4.

## 2026-12-05 · Facts from full text (notebook 12, pilot)
User request: beyond entities, extract what studies measured. Two layers (src/gtra/fulltext_facts.py):
A · rule-based, free, every paper in the store (Methods + Results + tables; data statement from its own section):
accession numbers (this study's deposits vs cited, ranges counted), coordinates (DMS / decimal with hemisphere /
signed after "GPS"/"coordinates"), altitude, primer sequences, software (+ version), kits and vendors, statistical
methods, data-availability repositories. Sentence splitting protects abbreviations ("accession no.", "R. africae").
B · LLM (FACTS_PROMPT, gtra-facts-ft-pilot-v1) on the 200-paper sample of notebook 11, with tables included
(prevalence is often only in tables; the entity run keeps Methods + Results only): sampling (methods, n sites /
ticks / hosts / people, duration, identification), prevalence records (n tested / positive, individuals or pools,
test; negatives kept), lab_work (country of each lab step) -> lab_vs_field (research dependency), strains,
control results (bioassays, mutations, vaccines, interventions), citizen science, collections. Numbers must be in
the text; checks: positives <= tested, reported % vs computed. Review sheet (30 papers) keeps typed answers.
Derived fields only are meant for release; texts stay private.

## 2026-12-05 · Evaluation of notebooks 11 (v4) and 12 (v1); facts prompt v2
Notebook 11 v4: lab-tool organisms 38 -> 5 items, papers with E. coli 8 -> 2; real losses small (ticks 4%,
pathogens 11% of papers); large gains in places, period, techniques, gene targets, countries. Accepted as the
full-text entity prompt, pending the user's check of the 462-item review sheet.
Notebook 12 v1 findings and changes:
- accession ranges written twice were counted twice (~25,000 of 153,649 in 270 papers) -> deduplicated.
- "lab work abroad" was mostly commercial sequencing (Macrogen, Eurofins, Solgent...) and once a software company
  -> provider type (rules on the institution name first, model value otherwise); research_abroad (research
  institution / public agency) vs outsourced_abroad (commercial service); software is not a lab step.
- prevalence: denominators taken from another test ("11/67 Borrelia-positive" with n_tested 255), lab infection
  experiments (75 records of one experimental paper), a review's compiled numbers, tick infestation of hosts and
  generic names ("TBPs") were mixed in -> prompt v2 (gtra-facts-ft-pilot-v2): setting (field / experimental /
  clinical / compilation), n_tested rule + of_positive, infestation as its own table, provider in lab_work;
  post() flags generic pathogens and fraction/denominator mismatches and moves infestation out of v1 answers.
- reviews (study design review_synthesis) left out of the notebook 12 summaries.

## 2026-12-05 · Facts v2 evaluated (200 papers)
Prevalence: setting separates field 1,112 / experimental 172 / compilation 134 / clinical 8 records; generic names 0.
Usable field records (n tested + n positive): 926 from 77 papers, 925 with country, 181 negative results.
of_positive (share among positives) used 46 times, as intended. The "denominator differs" check misfired on
thousands separators ("1/1,362") and on of_positive -> fixed (1 flag left). Infestation: 184 records / 71 papers,
109 with both numbers. Lab: research abroad 11 papers, commercial service abroad only 8. Control: metric labels
unreliable ("% of farms" as resistance_ratio), many per-concentration rows -> lowest priority.
Rule scan after range dedupe: 60,222 deposited accessions (was 81,700).

## 2026-12-05 · Detailed audit against the papers' text (200-paper sample)
Method: Methods + Results text of the sample (pilot_sample.parquet; tables not included there), two table-heavy
papers checked against their PMC full text (tables included), rule extractors rerun and every hit read in context.
LLM prevalence: 304/319 records with text evidence have both numbers in the text (the 15 others: numbers in words
or "all pools"); table records: PMC3535486 Table 3 19/19 rows exact (one egg row labelled larva; two "1/1"
single-specimen records; a Discussion-only result missed by design), PMC11414485 Table 1 65/65 exact.
Notebook 11 gained items written in the text: period 99%, pathogens 96%, gene targets 90%, places 88%, other
organisms 87%, ticks 76% (misses mostly higher taxa added: Ixodida/Ixodidae), diseases 76% (inferred names).
Rule extractors: deposited-accession labels precise; fixed recall/counting (own-sequence wording without
"deposited", short ranges "PQ720759–71", overlapping ranges, ';' splitting). Coordinates precise; recall 23 -> 34
papers (longitude first, odd prime marks, O/Oeste/Sul/South/West). Altitude 12 -> 18 (keyword before number).
Kits keep "and". Stats: GAM/MIR case-sensitive, Poisson–Boltzmann, correlation and Bayesian narrowed
(phylogenetics separate). Data statements: "made available by the authors", MendeleyData, unnamed repositories.
Free clean-up F.clean(): no institutions as places, tick species moved out of pathogens. New grounding cells:
notebook 11 cell 7c, notebook 12 cell 7 (numbers written in Methods + Results + tables).

## 2026-12-05 · Re-evaluation after reruns (notebooks 11 + 12)
Notebook 12: unchanged LLM answers; rule scan of 13,096 papers with fixed rules (1,987 papers with own deposits,
71,038 accessions; 1,468 with coordinates; 717 altitude); prevalence grounding 922/926 field records (99.6%).
Note: prevalence_pct is sometimes a share among positives (e.g. 9/261 reported as 19.1%): use
prevalence_calc_pct (n_positive / n_tested) for analysis; prevalence_pct is kept as written.
Notebook 11 (clean-up now before the comparison): places grounding 89.5%, pathogens 94%, period 99%.
Changes: "Ixodida"-type group words no longer count as gained tick items; place grounding accepts a place
whose every word is in the text ("Santa Maria, Rio Grande do Sul"). Module-only change: notebooks unchanged.

## 2026-12-05 · Deep audit: outputs vs the papers' text (coverage and truth), 200-paper sample
Reference built from the text itself (abstract + Methods + Results): tick and pathogen binomials (abbreviations
resolved only when one genus has that initial), positivity statements, stated tick totals; every miss read in
context. Results:
- Tick species: raw recall 81%, but all ~55 candidate misses read were correct exclusions (reference sequences,
  BLAST hits, cited studies, comparison species, rejected synonyms, a reference list leaking into Results).
  Effective recall of the study's own species ~100% in this sample.
- Pathogens: raw recall 61%; misses read were positive controls, specificity panels, background lists, cited
  studies, the paper's own misspellings extracted under the right name. No real miss found in the cases read.
- Prevalence coverage: 32/38 papers with positivity statements have records; the 6 others are infestation papers
  (captured in the infestation table), one review, two lab experiments. Numbers grounded 99.6% (earlier check).
- Sampling numbers: weakest. Ticks collected vs tested mixed ("1,054 removed ... 167 chosen" -> 167), sub-counts
  summed by the model (435 = 153+89+100+93), totals per year / in tables missed (8/49).
- Strains 77% literally in Methods/Results (rest in tables); lab institutions 93%; control agents 96%.
- identification_key often a citation number ("[33]").
- Text: PDF word breaks ("vari egatum"); reference list inside Results in 2/200 (PyMuPDF, Russian papers).
Changes: facts v3 (n_ticks_collected vs n_ticks_tested, counts_as_written, never sum, key names not citation
numbers); entities v5 (diseases only as written, no order/family names for "ticks"). Notebooks 11/12: version
setting in cell 2 (reuse the last pilot answers for free, or run the new prompt).

## 2026-12-05 · Second deep audit: false positives, coverage of all fields, internal consistency
Same answers (entities v4, facts v2), new angles. False positives (extracted, but not this study's own): tick
species ~6/494 (~1%: background range, a cited study, a newly described species named in passing); pathogens
~1-2% (background sentences, microbes injected into larvae for immune challenge). Most "suspects" were own
results phrased with "identical to", "previously", kit targets, negatives. Coverage, reading every miss:
countries in sampling sentences ~complete (misses = vendor addresses, "Jersey" cattle, US state Georgia, Inner
Mongolia, GenBank origins); sampling years high (misses = citation years, colony history); gene targets 97%;
lab techniques 79% by keyword (rest category overlap RNA-seq/WGS/metagenomics vs NGS); hosts 76% in sampling
sentences (one real miss: captured rodents, Thailand). Consistency: 14 exact duplicate prevalence records;
overlapping breakdowns (sex and stage) sum to twice the total; 48/368 prevalence pathogens absent from the
entity answer (mostly endosymbionts; one real entity miss); fleas/lice typed as tick.
Changes (not yet run, no cost until run): facts v3 adds split_by, other_arthropod, "report each record once";
post() drops exact duplicates; X.cross_check() (+ notebook 12 cell 7) lists prevalence pathogens missing from
entities for a union; entities v5 adds rules for background sentences and immune-challenge microbes.

## 2026-12-05 · Facts v3 evaluated (200 papers, run 20:15 with the first v3 wording); facts v4
Sampling: fixed. "1,054 removed ... 167 chosen" -> collected 1054, tested 167; ">6,000 ... 1,040 selected" ->
tested 1040, ">6,000" kept as written; n_ticks_collected written in the text 66/67; counts_as_written in 171
papers holds per-year / per-group counts (369 bird-feeding, 621 questing adults, 22,739 from E. myurus);
identification_key now names keys (Walker 2003, Apanaskevich & Horak) instead of "[33]". Earlier suspected sums
(435, 3,658, 35,438) are written in the papers: not errors.
Prevalence: field records 1,108 -> 1,021; numbers in text unchanged (99.5% with tables); 4 papers without field
records now, all v2 false positives (isolates without denominators, strain shares, microbiome read shares);
Crowder eggs row no longer "larva", no invented 1/1. Regression: less subgroup detail in some papers (New Jersey
6 vs 17 records per pathogen; Czech genospecies by stage). Facts v4 (not run) = v3 + split_by, "one record per
row or cell AND the total", other_arthropod, each record once. Entities v5 was not run (notebook 12 used v4).

## 2026-12-06 · Third audit: entities v5 and facts v4 (200 papers)
Entities v5: lab-tool items 38 (v3) -> 4, E. coli 1 paper; all extracted tick names 99.3% and pathogens 99.2%
written in the text; gained-item grounding ticks 93% (v4: 80%), diseases 83% (76%). Regression: species that the
study identified in its own samples by sequencing were dropped as "closest matches" (about 30 items, e.g.
R. africae, R. asembonensis, R. raoultii, R. helvetica, B. afzelii). Entities v6 (not run) adds an explicit rule
that sequencing identifications are findings. Tick items dropped in v5 were mostly generic labels (good).
Facts v4: field prevalence records 1,021 (v3) -> 1,533, subgroup detail back (Czech Borrelia 9 -> 24), split_by
filled (place 443, life stage 282, host 210 ...), numbers written in the text 99.7% (tables included).
Denominators: some species typed within a group used the group's positives as n_tested (B. afzelii 43/76, 76 =
Borrelia s.l. positives of 370). post() now repairs this (n_tested from the group, old value -> of_positive,
flag denominator_repaired): 25 records in 2 papers. Union: 86 prevalence pathogens in 26 papers are missing from
entity v5 answers -> take the union in the final tables (cross_check).

## 2026-12-06 · Regression set and entities v7 (roles + quotes)
Why: each prompt version fixed one error and caused another (v4 kept lab tools; v5 dropped species identified by
sequencing). Two changes:
1. Regression set (tests/regression/cases.json, src/gtra/regression.py): 20 entity and 11 facts snippets, written
   for GTRA (no text copied from the papers), each modelled on an audit case with the answer a correct extraction
   must give. Notebook 11/12 cell 5b runs them (small cached calls); the pilot run cell refuses to start while a
   check fails unless RUN_DESPITE_FAILED_REGRESSION is set. Offline tests check the scorer.
2. Entities v7 ("label, don't exclude"): every organism named in Methods and Results comes back with a role
   (detected, tested_negative, studied, reference, lab_tool, background, unclear) and an exact quote of <= 25
   words. The code decides: INCLUDE_ROLES = detected, tested_negative, studied, unclear (unclear kept and flagged).
   The others are stored in detail.organism_roles, so a wrong exclusion is visible and reversible without a rerun.
   Cell 7d: roles per field, quote really in the text, name in its quote, most frequent left-out names, and
   organism_roles_review.xlsx (left-out and unclear items of 40 papers, column correct). Answers of v6 and earlier
   carry no roles and keep all items ('unlabelled'). Not run yet.

## 2026-12-06 · Entities v7 regression: 50/53 checks, 19/20 cases -> v8
Only E06 failed: the species of a specificity panel ("none was amplified") were kept as findings, most likely
labelled tested_negative. v8: the prompt says tested_negative is only for the study's own samples and panel
organisms are lab_tool; and the code relabels any detected / tested_negative / unclear item whose quote speaks of
specificity, cross-reactivity, exclusivity, non-target or a panel as lab_tool (kept in organism_roles).
v8 regression gave the same 50/53: the model still labelled the panel species tested_negative, and its quote
("Babesia canis, Babesia vogeli and Hepatozoon canis; none was amplified.") left out the word "Specificity".
F.reapply_roles(answers, texts) now looks at the whole sentence each quote comes from (no LLM): tested_negative or
unclear items in a sentence about specificity, cross-reactivity or a panel become lab_tool. Applied in notebook 11
cell 7 and in the regression scoring. On the cached v8 regression answers: all scorable checks pass (46/46; the 3
other cases passed in Colab). A real negative ("None of the 240 ticks was positive for CCHFV") is unchanged.

## 2026-12-06 · Fourth audit: entities v8 (200 papers) against the papers' text
Regression: entities 53/53 (v8 + sentence check), facts 21/22 (F11: a split by females/males labelled life_stage).
Roles: 3,567 organism items, 71% kept as findings; quotes in the text 94.6%. Left-out items read in context: lab
tools correct (cloning hosts, controls, helper phage, a Russian specificity panel), references correct (tree
members, sequence distances, cited results of other studies), background correct. Wrong: B. henselae (16/200
seropositive) labelled lab_tool; immune-challenge microbes and an E. coli vaccine vehicle labelled studied;
A. sculptum (source of a studied salivary protein) labelled background. Missed: B. bovis and B. bigemina named only
inside another item's quote. All suspected tick and pathogen misses of the automatic reference were present under
a longer name (s.l., "species group", "-like sequence").
Bug found (ours, since v4): clean() treated abbreviated genera A. / R. / D. / H. / I. / O. as tick genera and
moved 32 pathogen items in 15 papers (A. marginale, R. africae, R. raoultii, R. helvetica, A. phagocytophilum...,
also virus names starting with a tick genus) from pathogens to ticks (v5: 50 items). Part of the "v5 regression"
was this bug. Fixed; clean() also repairs cached answers (pathogen items 935 -> 964 with the other rules).
Other fixes: reapply_roles relabels classic lab organisms (E. coli, M. luteus, C. albicans, S. aureus, Pichia...)
labelled studied / unclear / tested_negative as lab_tool unless the title names them (5 items, all correct);
post() and validate_facts call a females/males split "sex"; cross_check compares names on epithets, ignores
"spp. / s.l. / antibodies", matches genera and virus acronyms (TBEV, CCHFV...): flags 45 -> 11; the LLM cache
reads only its own version from the shared local file (it copied every version's answers into each folder).
Diseases: 89% written exactly in the text; most others are Russian inflected forms; ~6/146 derived.

## 2026-12-06 · Notebook 13: full-text full run (entities v8, facts v4)
Go decision after the fourth audit. Same inputs as the pilots (entities: Methods + Results; facts: + tables), one
paper per call, cached under the pilot versions (the 200 pilot papers are reused). The run refuses to start while a
regression check fails. After the LLM: clean() + reapply_roles(); facts tables, checks, grounding; union of
pathogens (field prevalence records missing from the entity answer are added, generic words excluded, provenance in
union_added.csv and in organism_roles as "added from the facts answer"); names step and dataset builder of
notebook 07 (tag ft_v8). Public files carry no text from the papers: organism_roles_public has no quotes, facts
public tables keep only bare "Table n" references as evidence. The abstract dataset (07) is unchanged; cell 10
compares both on the same papers.

## 2026-12-06 · Occurrence records (notebook 14 pilot, prompt gtra-occurrence-ft-pilot-v1)
Why: species, places, dates and GPS points were extracted as separate lists; the most reused form of tick data is
the occurrence record (species x place x date x life stage x count) for distribution and climate models,
seasonality and GBIF. src/gtra/fulltext_occurrence.py: prompt (one record per table row / cell, explicit
absences, ticks collected by this study only; no coordinates from place names, no summed totals, dates only as
precise as written), validator (ranges, ISO dates, absences = count 0), checks against the text (species written,
count written, coordinates also found by the rule-based extractor, hemisphere vs country, year written and not after
publication; species missing from the entity answer), Darwin Core table (basisOfRecord MaterialCitation, eventDate
ISO 8601 with ranges, references = DOI; public without quotes), review sheet asking for precision and missing
records. Regression: 10 synthetic cases (O01-O10). Same 200 papers and inputs as notebook 12. Not run yet.

## 2026-12-06 · Occurrence pilot v1 (200 papers): audit and fixes
Regression 18/18. 1,737 records from 132 papers (9 reviews kept apart); 98.6% species and 99.1% counts written in
the text; years always written and never after publication. Row-by-row check against PMC tables: North Carolina
county tables (W4413117116) 82/82 records exact (counts, life stage, absences, period); Yucatan dogs (W4312582615):
one record lost by OUR de-duplication (two dogs with 9 ticks each) -> table() no longer de-duplicates. Both
hemisphere failures are errors in the papers (Dzidzantun given as "46°11W, 23°38'S"; Slovak sites as "17°07'W"):
to_dwc keeps such coordinates only as verbatimCoordinates with a georeferenceRemark. Non-ticks (fleas: Pulex,
Ctenocephalides, Chaetopsylla, Archaeopsylla) and unidentified names ("tick", "Unknown larvae") are set aside by
taxon_group() (abbreviations and misspellings of tick genera count as ticks). Recall: of 59 non-review papers
without records, field studies either give no species-level collection (W4413636645 lists "Ticks" per county only)
or use experimental populations. Rule-based coordinates: Unicode minus and prime marks normalised; "Latitude x°
North and Longitude y° East" and bare signed pairs with >= 4 decimals added (notebook 12 cell 3 benefits).
Rerun after fixes: 1,803 tick records (88 more: identical records no longer merged), coordinates also found by the
rules 82.9% (was 76.2%); notebook 12 rule scan: papers with GPS coordinates 1,468 -> 1,649. Darwin Core now has
scientificName: abbreviations expanded from the full genus written in the same paper, then from the entity answer,
then corpus-wide when the epithet belongs to one genus only; Boophilus as subgenus of Rhipicephalus; genus
misspellings fixed; still-ambiguous names left as written (218 written names -> 162 in the pilot). Wrong-hemisphere
coordinates keep the published values as verbatimCoordinates. One paper without answer (W2018256602): rerun cell 6.

## 2026-12-06 · Occurrences added to the full run (notebook 13)
After the occurrence pilot audit (notebook 14), the user decided to add occurrences now, before filling the review
sheet. Notebook 13: regression of all three prompts (cell 4b), estimate per prompt (cell 5), RUN_OCCURRENCES in
cell 6 (same inputs as facts: Methods + Results + tables), cell 9b: table, checks, names expanded and resolved to
NCBI tick taxa with the cell-8 resolver (taxonID "NCBI:txid..."; non-tick matches are not taken), Darwin Core public /
private (field studies only), list of names without an NCBI tick taxon (spelling to check).
Notebook 13 cell 9b (200 cached papers): "NCBI taxon 99.9%" was inflated: the resolver fell back to the genus for
species names it did not know, so 56 species-level records became a bare genus (Hy. dromeddari, Hy. trunctaum,
Rh. decolaratus, Argas persieus -> genus; 12 x H. m. marginatum -> Hyalomma; H. sulcata -> Hyalomma, wrong genus).
resolve(): a species name is never resolved to its genus; an ambiguous abbreviation is tried with every tick genus of
that initial and kept only if exactly one is a known species (H. sulcata -> Haemaphysalis sulcata); "Genus x.
epithet" is read as a subspecies; a misspelt epithet is matched to the closest species of the same genus in the corpus
(>= 0.85); otherwise the name stays as written with no taxonID and appears in the "not matched" list.
LLM help for occurrence names (user's request): names still without a taxon after the code rules (ambiguous
abbreviation, misspelling) go to a small prompt (gtra-occurrence-names-v1; name, title, country, the paper's full
tick names, text around the name; 10 names per call). A suggestion is kept only with high / medium confidence AND
when the resolver confirms it as a tick taxon at the level asked; name_method records ncbi / llm+ncbi / unmatched;
decisions in occurrence_names_llm_decisions.csv.
Rerun with LLM name help (200 cached papers): 9 names reached the LLM; 4 accepted after NCBI confirmation (Hyalomma
sulcata -> Haemaphysalis sulcata, bandictota -> bandicota, longinus -> longicornis, Hyalommasp. -> Hyalomma); NCBI
rejected its wrong guesses (H. otophila / H. numidiana -> Hyalomma). Records: ncbi 1,775, llm+ncbi 12, unmatched 17.
No species-level name collapses to a genus any more; misspellings resolved (dromeddari, trunctaum, decolaratus,
persieus, detritium). Undescribed taxa ("Rhipicephalus sp. near warburtoni", "near pravus", "cf.", "sp. nov.") now
get the genus taxon with Darwin Core identificationQualifier and taxonRank genus; "Boophilus" alone -> Rhipicephalus.
Names, last step (user's choice of all three options): (1) GBIF Backbone Taxonomy as second authority after NCBI
(GbifNames, cached; exact / close match >= 90, rank species / subspecies, order Ixodida; synonyms -> accepted;
taxonID "GBIF:<key>"); ambiguous abbreviations are tried per genus against both. (2) occurrence_names_to_review.xlsx:
every tick name still unmatched and every LLM suggestion accepted with medium confidence; decisions
use_suggested / use_corrected_name / genus_only / keep_as_written, kept between reruns. (3) Final rule: a name
still not matched to a recognised species is recorded at genus level with identificationRemarks "published as
'...', not matched to a recognised species" (e.g. "Argas argas"); name_method = genus_fallback. Undescribed taxa
("sp. near ...") keep their identificationQualifier instead.
Rerun with GBIF: ncbi 1,788, gbif 12, llm+ncbi 2, genus_fallback 1 (Argas argas), unmatched 1 (H. numidiana: not in
GBIF either -> review sheet). GBIF gives accepted names for synonyms: Haemaphysalis otophila -> H. parva; Hyalomma
sulcata -> Haemaphysalis sulcata. Non-tick taxa are no longer sent to the name authorities.
Names v2 (user's idea): for every name still without a taxon, candidates() lists the 6 closest valid tick species
(epithet similarity >= 0.6) from the NCBI lexicon and the GBIF Backbone (GbifNames.genus_species, cached per genus),
within the genus or every genus of that initial for an abbreviation. Prompt gtra-occurrence-names-v2: the LLM
chooses one candidate from the paper's context (region, hosts, the paper's other names) or gives a name it is sure
of; a choice outside the list is ignored; every accepted name must be confirmed by NCBI or GBIF. The review sheet
shows the candidates, so a manual decision can pick one.
Rerun of names v2: the LLM chose well (Haemaphysalis longinus -> H. longicornis, high, from candidates; rejected
"Argas marginatus" for Argas argas; chose Haemaphysalis numidiana with medium confidence), but (a) the candidate
lists held junk: NCBI's recorded misspellings (Harmophysalis longicornis, H. longicorns) and GBIF names from every
checklist (2,515 entries for Haemaphysalis incl. misapplied names and Coxiella endosymbionts); (b) H. numidiana is
accepted in the Catalogue of Life checklist but absent from the GBIF Backbone, so the match service rejected it.
Fix: NCBI candidates only scientific names and synonyms of the genus; GBIF lists only from the Backbone and the
Catalogue of Life, status accepted / synonym, order Ixodida; a chosen candidate NCBI and the match service lack is
accepted when one of these two lists carries it (GbifNames.listed). Medium-confidence choices stay on the review sheet.

## 2026-12-06 · Host - tick - pathogen network (notebook 15) and facts v5 ("source")
Idea 2 of the "what else to extract" list (user's choice). src/gtra/network.py turns the full-text facts and the
occurrence records into links, one row per record with its numbers, paper and table reference: tick_host
(infestation: examined / infested; occurrences: ticks collected), pathogen_tick (tested / positive), pathogen_tick_host
(pathogen in ticks taken from a host), pathogen_host (host or human samples). Field results only. Names: ticks via the
occurrence name rules (+ resolver), hosts to a Latin binomial when written and to host groups (GTRA groups + livestock,
small mammals, wild mammals, primates...), pathogens with acronyms expanded and Borreliella -> Borrelia; abbreviations
expanded with the paper's own full names (entity answers), then corpus-wide when unambiguous. Views: link summary
(papers, records, pooled positives / tested, countries), host gaps (found with ticks vs screened), tick gaps
(collected vs tested), always-negative pathogen x tick pairs, node / edge lists for Gephi.
Gap found on the pilot: prevalence records did not say which host the tested ticks came from (only in free text or
evidence, e.g. "ticks from livestock", "Table 1: dogs (38)"). Facts v5 adds "source" (host as written, "vegetation"
for questing ticks, "" not stated; one record per host when a table splits by host); regression case F12. For v4
answers, add_source() takes it from the tested organism text; otherwise the network uses the same paper when it took
that tick from one host group only (basis same_paper, kept apart as a weaker link). Pilot (v4, 200 papers): 962
tick-host, 1,160 pathogen-tick, 323 pathogen-tick-host (320 same_paper, 3 stated), 292 pathogen-host links; cats
found with ticks in 4 papers, never screened; Hyalomma truncatum and R. appendiculatus collected, never tested.

## 2026-12-06 · Facts v5 regression: of_positive repaired in the answers too
Facts v5 regression gave 24/25: in F03 the model kept the 67 Borrelia positives as the n_tested of *B. afzelii*.
The table-level repair (`_repair_denominators`) already fixed this in the pilot tables, but the regression scores the
answers. `validate_facts` now runs the same rule (`_fix_of_positive`): if n_tested equals of_positive, or equals the
positives of a broader record of the same genus and context, n_tested takes that record's n_tested (null if none)
and the positives go to of_positive. Changed rows are flagged `denominator_repaired`. No prompt change, no new cost:
cached answers are re-validated.

## 2026-12-06 · Network after facts v5: questing ticks are not a host; host names and groups
Audit of the facts v5 `source` field (200-paper pilot, 1,219 field tick records): host sources checked against the
papers were right in the sample read; "vegetation" was right in 23 of 26 papers. In 2 papers that collected ticks
from hosts only (birds in Estonia, livestock in Iran) the model put "vegetation" on the overall total. Fix:
`add_source(p, sampling)` clears a "vegetation" source when the paper's collection methods are known and include no
questing method (source_basis "vegetation_unconfirmed"); the same-paper rule can then apply.
Network: questing ticks ("vegetation") no longer make `pathogen_tick_host` or `tick_host` links (environment is not
a host; they stay in `pathogen_tick`). This removes ~550 rows that dominated the top pathogen-tick-host links.
Host names: the plural rule no longer cuts Latin or non-English names ("Bos" -> "Bo", "Ovis aries" -> "Ovis arie",
"cães" -> "cãe", "Homo sapiens" -> "Homo sapien"); "buffaloes" -> "buffalo". New host words (Portuguese, Spanish,
Russian; abbreviated binomials "C. elaphus", "T. merula"; bats, birds) and an "unspecified" group ("animal",
"naturally infested animal"). Abbreviated host binomials are expanded with the paper's own names, like ticks.

## 2026-12-06 · Novelty claims ("first report", new taxa, invasive) and the network inside notebook 13
New extraction (idea 3 of the list): `src/gtra/fulltext_claims.py`, prompt `gtra-claims-ft-pilot-v1`, pilot in
notebook 16, full run in notebook 13 (RUN_CLAIMS). Types: first_record, first_in_tick, new_host, new_taxon,
invasive, first_human_case, first_study, other_first; each with organism, second organism, place, ISO3, scope,
own (vs cited from an earlier study), hedged, section and evidence sentence.
Cost design: a rule-based finder keeps only candidate sentences (title, abstract, Introduction, Methods, Results,
Discussion, Conclusion; English, Spanish, Portuguese, French, Russian cues; noise such as "first author", "invasive
procedures", "introduced into a vector" removed); the LLM reads the sentences only, 5 papers per call; papers without
a candidate cost nothing. On the 200-paper pilot (Methods + Results only) 79 papers had candidates, about 28,000
characters in all. Papers without full text are covered by their title and abstract in the full run.
Checks: evidence in the text, organism in the evidence, citation marker on an "own" claim (own_suspect), and for own
first records the EARLIER papers of the corpus with the same organism in the same country: records (occurrences,
positive field prevalence) and, weaker, abstract-level mentions (release of notebook 07). Regression: 12 cases C01-C12.
Notebook 13 now also builds the host–tick–pathogen network (cell 9d, as notebook 15) after the occurrences.

## 2026-12-06 · Claims pilot audit (v1) -> v2
Pilot v1: regression 13/13; 117 of 200 papers had candidate sentences (84,000 characters, 0.04 M input tokens);
217 claims from 88 papers; evidence sentence in the text 100%; organism in the evidence 93%. Read all 217:
own vs cited is right in nearly all cases (cited firsts in Introduction / Discussion marked own = false); hedging
caught (13%); the types are sensible (molecular-biology firsts land in first_study / other_first, easy to filter).
Problems: (1) 9 claims name "it", "this tick", "the virus", "the disease"; (2) country-level earlier-paper check run
on claims about a county or province (false "earlier" hits, e.g. D. albipictus in Hunterdon County vs a Virginia
paper); (3) claims limited to a tick ("first R. africae in Uganda in Rh. appendiculatus") checked as if they were
the first R. africae in Uganda (OpenAlex confirms R. africae in Uganda in 2013: the earlier-paper check found it,
but the claim itself is narrower). Fixes: v2 prompt (names instead of pronouns; "with" and "qualifier" on first
records), flag organism_unresolved, earlier check only at country level and with the same tick when "with" is
given (column earlier_checked). Regression cases C13 (pronoun) and C14 (claim limited to a tick).

## 2026-12-06 · Claims v2 pilot: accepted for the full run
Regression 16/16 (14 cases). 205 claims from 82 papers; evidence in the text 100%; organism in the evidence 94.6%;
no pronoun or generic organism left (v1: 9); qualifiers filled ("questing", "established populations"); claims
limited to a tick carry it in "with". Earlier-paper check now on 15 country-level own first records. The citation
flag (own_suspect) rose to 14 because v2 quotes longer sentences ("previously described in X [29], but this is the
first ..."): a citation marker no longer flags a sentence that also says "this study / we report / this is the
first / herein".

## 2026-12-06 · Funding and "who did the science where" (notebook 17, no LLM)
Order agreed before the paid full run: rule-based items first (funding, parachute science), then facts v6 with a
reporting-quality checklist, a sentence prompt for gaps / co-infections, and a clinical prompt on case reports.
`src/gtra/funding.py`: funders per paper from OpenAlex (funders + awards of the harvest), the structured funding of
the full text (JATS funding-group, Crossref funder DOIs mapped to OpenAlex), and the funding / acknowledgement /
conflict sections (funders by name or acronym from the corpus's own funder list with OpenAlex alternate names;
names written in "funded by the X" resolved by the OpenAlex funder search only when the name agrees; grant numbers
after each funder; "no funding" statements). Ambiguous acronyms (MTA, DNA, PCR ...) are never used. Funder country
from OpenAlex /funders (cached in funding_equity/funders_meta.json).
`src/gtra/equity.py`: author countries (OpenAlex -> institution -> country named at the end of the raw affiliation),
study countries (full-text Methods via notebook 13, else the abstract layer of notebook 07), lab steps abroad
(facts lab_work), and rule flags in the full text (collection / export permits, Nagoya / benefit-sharing, MTA,
samples shipped or exported, local people thanked). Negated statements ("approval was not required", "exempt",
"Not applicable") do not count. Parachute = no local author among papers whose authors all have a known country;
per study country table for multi-country studies.
Pilot (200 papers, OpenAlex API): funders found for 62% of papers (OpenAlex 59%, the text adds 6 papers and grant
numbers); 15% of authors have no OpenAlex country, half of them recovered from the affiliation string; local author
87%, parachute 7%; lower-middle-income study countries: local author 70%, 71% of funded papers funded only from
abroad (small numbers).

## 2026-12-06 · Notebook 17 first run: audit and fixes
Run on 33,259 included papers: 182,273 authors (country: OpenAlex 80.2%, affiliation text 4.7%, none 15.1%);
study countries for 20,015 papers (abstract layer; full-text Methods only for the 189 pilot papers until the full
run); funders for 46.2% of papers (OpenAlex 44.4%; the full text adds 1,205 papers alone; 81% of funder rows with a
country); 388 full texts declare no funding.
Problems found: (1) funders that share a name or acronym across countries: "HEC" of Pakistani papers counted as
the Higher Education Commission of Mauritius (49 Pakistani papers "funded from Mauritius"), "MRC", "NRF"; the
mistake is in OpenAlex's own links and in our acronym matching. Fix: Dictionary keeps every candidate; a candidate
based outside the authors' countries is used only when the text gives its full official name and the name is not
shared; names left ambiguous go to an OpenAlex funder search that prefers the authors' countries; OpenAlex rows are
moved to the funder of the same name in an author country (`recheck_openalex`, column `reassigned`).
(2) funders written in Portuguese / French were cut at "à" / "dos" ("Fundação de Amparo"): more linking words.
(3) dependent territories (New Caledonia, Réunion, Puerto Rico ...) look like parachute studies because their
institutions are often coded as the sovereign state: flagged `territory`, left out of the country ranking.
(4) empty / "unknown" funder names left out of the top-funder and flow tables.
Second run: 202 OpenAlex rows moved; most were right (National Research Foundation -> of Korea, JSPS London ->
JSPS, NSTC Taiwan) but a few moves came from shared ACRONYMS only (USDA "ARS" -> Agence Régionale de Santé,
"MEC" Spain -> Brazil, "NMRC"). Moves now need a shared NAME (acronyms and country names left out: "National
Research Foundation of Korea" = "National Research Foundation"). The funder search now prefers the first agreeing
funder of the authors' country and, for generic names ("Ministry of Education", "NSF"), asks again with the
country name; a leading "the" is dropped.

## 2026-12-06 · LLM help for funding + the funder registry (notebook 17, cells 8b-8d)
`src/gtra/funding_llm.py`, three short-input prompts with 15 regression cases (FT01-08, FP01-04, FS01-03):
type (`gtra-funder-type-v1`: research_council, ministry_government, university_institute, foundation_charity,
industry, international_multilateral, military_defence, ngo_other; public / private; sector), pick among OpenAlex
candidates (`gtra-funder-pick-v1`: the choice must be a candidate; a candidate based outside the authors'
countries, when the written name gives no country, stays a suggestion), and funding sentences without an identified
funder (`gtra-funding-sentences-v1`: quoted evidence and grant numbers must be in the sentences; facilities thanked
are not funders). Rules on the OFFICIAL name settle clear types (University, Ministry, Ltd / GmbH, European
Commission, military); when the LLM disagrees the rule's type is kept and the funder is marked llm_vs_rule for
review (alternate names are not used by the rules: OpenAlex lists routes such as "NIHR (via University of Oxford)").
Registry `funder_registry.parquet/.xlsx`: one row per funder (OpenAlex id, or a key for names not in OpenAlex),
name, acronyms, alternate names, country, type, public / private, sector, type basis, Crossref id, ROR, homepage,
description, names as written in the papers, papers, grants, first / last year, sources; review_type /
review_country / review_name / review_note are kept from run to run and win over computed values.

## 2026-12-07 · Funding: why 6,000 names stayed unlinked, and the fix
Regression of the three funder prompts: 24/24 checks pass (types, HEC / NRF picks, Chilean programme unlinked,
US NSF named, FAPESP + CNPq without the facility, "no funding", Portuguese sentence).
Cell 8 left 10,864 funder rows (5,994 names) without an OpenAlex id, including CNPq, NSFC, ANR, JSPS. Three causes:
(1) every OpenAlex funder search in Colab failed (fast loop, no back-off) and the failures were cached as "no
candidates"; (2) the structured JATS names were never looked up; (3) a single dictionary candidate based outside
the authors' countries was refused even when no other funder shares its name (CNPq on a paper without Brazilian
authors). Fixes: fetch with pause and back-off on 429 / 5xx; failed calls are not cached (new cache key
__candidates_v2__); `link_names` for JATS and text names (whole name, part before ':', acronym in brackets; then the
search with the authors' countries; "unknown" names dropped); a single candidate is refused only when its words are
shared; the search accepts a unique exact name and compares names without country words ("National Research
Foundation of South Africa"). Offline on the saved rows, the dictionary alone links 3,463 of the 10,872 rows.

## 2026-12-07 · Funding: deep evaluation against the papers' own text, OpenAlex check, strict view

Evaluation on 76 papers with EuropePMC full text, sampled by group (OpenAlex only, text only, both, "no funding"
declared but OpenAlex funders, neither). Findings:
- Text misses funders mostly because the stored text lacks back matter (no funding / acknowledgement section for
  22% of JATS, 50% of GROBID, 70% of PyMuPDF, 90% of HTML papers in the pilot). When the back matter is there, the
  rules find the funders.
- OpenAlex adds the institutions of people thanked (facilities, samples, help), funders on papers that declare no
  funding (18 of 20 sampled), GenBank accessions read as grants (MH121148 -> NIMH), awards split or moved between
  funders, and placeholders. Only about half of OpenAlex funder rows are confirmed by a funding sentence.
Changes:
- `funding.sentences()` no longer cuts after "No.", initials, "et al."; numbered funding lists keep the cue of
  the line before.
- A name in a thanks sentence whose purpose is not money ("for technical assistance", "for samples") is not a
  funder (`_thanked_not_paid`), in the text rules and in the OpenAlex check.
- Dictionary keeps official names of 3+ words ("National Science Foundation") and CDC / WHO / FAO / OIE acronyms;
  short generic alternate names are dropped.
- Status `internal_only` renamed `no_external_but_support` ("no external funding" but own university, scholarship
  or APC named); "no specific external funding" is `declared_unfunded`.
- `check_openalex` adds `oa_check` to funding rows: text / confirmed / thanked_only / not_in_text / contradicted /
  no_text. Notebook 17 cell 8e writes `funding_per_paper_strict.parquet` (text + confirmed + no_text rows). Main
  figures should use the strict view; the full view is the sensitivity test.
- Type rules: ministry before university; programmes and public bodies named after universities ("University Grants
  Commission", "Research Funds for the Central Universities", "Initiative", "Program") and public or non-profit
  bodies with company-like names ("Nature Foundation SA", "Animal Health Commission") are left to the LLM.

## 2026-12-07 (b) · Funding re-evaluation after the full run

- Generic funder names inside longer names were matched: "Research and Development" (a US funder in OpenAlex) in
  "Japan Agency for Medical Research and Development" (81 papers), "Technology Development" (34), "Innovation Fund"
  (23), "The Research Council" (Oman) in "Research Council of Lithuania" (19). A dictionary name made only of common
  words now counts only when it stands alone (not after a capitalised word, not followed by "of <Name>" or a
  capitalised word).
- Rule vs LLM types (91 funders): the LLM was right in most ("Secretaría de Ciencia ..." research council, 145
  papers; "CDC Foundation" foundation; "Sarawak Forestry Corporation" public). The LLM's type is now kept when it is
  high / medium confidence, except for names the rule settles clearly ("University of", "Ministry of", "GmbH");
  a defence ministry goes to military_defence; "Agricultural Defense" is not military; "... Fund, Inc." is not industry.
- Notebook 17 cell 9 uses the strict view by default (USE_STRICT); its files carry the suffix "_strict".
- Checked: Saudi Arabia -> Pakistan flows (55 papers) are real: King Saud University supporting projects, mostly
  confirmed by the papers' text.

## 2026-12-07 (c) · International funders as a third group

Funders of type international_multilateral (EU programmes, Interreg, NextGenerationEU, CGIAR / ILRI, EFSA, ECDC,
WHO, World Bank) are neither domestic nor foreign. Notebook 17 cell 9 gives every paper a `funding_origin`:
domestic (a funder from a study country, whatever else), foreign_only, foreign_and_international,
international_only; written to `funding_origin_by_income{_strict}.csv`. International funders are also left out of
the country-to-country flows (a European Commission grant is not a Belgian flow).

## 2026-12-07 (d) · Sequences deposited and acaricide resistance map (notebook 18, no LLM)

`gtra/genbank.py`: INSDC nucleotide accessions (1+5, 2+6, 2+8, WGS) plus BioProject / BioSample / SRA ids, read from
every full-text section except funding / acknowledgements (grant numbers look like accessions), from tables and
figure captions; only next to a cue (GenBank, accession, deposited, sequence...); ranges expanded (max 2,000).
Own vs cited by sentence cues, table rows ("this study" vs a reference) and data availability sections; unclear ones
settled by the NCBI create date (> 3 years before the paper: cited; 2 before to 1 after: own_likely); an own record
created long before the paper is own_old. NCBI esummary (nuccore) + taxonomy lineages, cached; groups: tick,
bacteria, virus, protozoa, host, other. Per paper: own / cited counts, groups, GenBank countries vs study countries.
Check on 78 EuropePMC papers: 99.7 % of nucleotide accessions found in NCBI; 35 papers with accessions; most
"unclear" ones were settled by date.
`gtra/resistance.py`: acaricide classes (multilingual names), tick names to binomials, status from resistance
ratio (RR50 < 1.4 susceptible, 1.4-5 low, 5-25 moderate, > 25 high), efficacy < 95 % for synthetic acaricides
(reduced_efficacy), mutation named (resistance_allele); other metrics reported, not classified. Country from the
place (every country named; "Georgia, USA" is not Georgia), else the single study country. Map: country x tick x class.

## 2026-12-07 (e) · Sequences: evaluation of the first full run and fixes

First run: 14,064 full texts, 4,039 papers with accessions, 117,135 rows; 97.6 % of looked-up accessions in NCBI.
Checked against EuropePMC JATS of 31 papers (store = JATS text: same accessions found) and by pattern:
- Not nucleotide ids read as accessions: BioSample SAMN... (1,343 rows), UniProt P/O/Q + 5 digits, RefSeq printed
  without underscore (NC002971), BindingDB, GI numbers -> excluded or typed (refseq / refseq_protein, always cited).
- Cited read as own: "deposited by Barta et al.", "had previously been deposited", "% identity" sentences; BLAST /
  identity tables -> cited cues. Unclear table rows are own_likely only in the block of an explicit own accession
  (same prefix, +-200) or, without explicit own ones, when the GenBank country is a study country; a paper whose
  candidates come from > 2 GenBank countries is a reference compilation.
- Own read as re-used (own_old): an own record created > 3 years before the paper stays own when the paper has no
  newer own sequences (late publication), up to 8 years.
- Missed: tables listing accessions without "accession" in caption / header (now read when >= 3 accessions).
- GenBank places not in the country table (Kosovo, West Bank, Cape Verde, Reunion...) mapped.

## 2026-12-07 (f) · Facts v6 (reporting block + checklist) and research gaps (notebook 19 pilot)

Facts v6 (`gtra-facts-ft-pilot-v6`): a `reporting` block read from Methods and Results: location precision
(coordinates / locality / region / country only), date precision, sample-size rationale, assay controls (null
without lab tests), uncertainty around prevalence (null without rates), statistical tests, negative results,
limitations stated in the methods. `checklist()` joins it with rules and other notebooks into 12 items (location,
dates, sample size, rationale, identification method, identification key when morphological, controls,
uncertainty, statistics, sequences shared when sequenced, ethics statement when hosts / people were sampled,
specimens deposited), each True / False / not applicable; score = share of applicable items met.
Gaps (`gtra-gaps-ft-pilot-v1`, `gtra/fulltext_gaps.py`): Discussion, Conclusion, Limitations and Introduction are
NOT in the facts input, so gaps get their own sentence finder + prompt (like the claims): kind (gap /
recommendation / limitation), topic, audience, organism, place, country, and a summary in the LLM's own words
(<= 15 words) that is the only text released; a summary copying 8+ words of the paper is dropped from the public file.
Regression: F13-F14 (reporting), G01-G04 (gaps).

## 2026-12-07 (g) · Gaps pilot evaluated (v2 -> v3)

v2 on the 200-paper pilot: 164 papers with candidate sentences (720 sentences), 415 items from 148 papers; evidence
found in the text 100 %, summary copying 8+ words 2.4 %. Read 45 items: almost all correct and specific. Issues:
(1) introduction / abstract gaps are often the gap the paper itself fills ("little is known about X; here we") -
mixed with gaps still open -> new field `status` (open / addressed_here); (2) tick physiology / saliva / immunity
went to "other" -> topic tick_biology_molecular; (3) gap vs research recommendation overlap ("further studies are
needed" vs "should be investigated"): analyses can merge gap + recommendation with audience researchers as
"research needs"; (4) a country is named in only 51 % of items -> the paper's study countries (notebook 17) are
added as country_paper / country_any. Regression G05.

## 2026-12-07 (h) · Checklist evaluated on the pilot (facts v6, 200 papers)

First checklist: mean score 0.45. Two errors: (1) the ethics item was applicable to all 200 papers because empty
host / people counts (NaN) counted as "true"; (2) location, dates and specimens were scored for lab-colony,
review-like and molecular papers. Now: `field_study` (ticks, hosts or people sampled outside a lab), and location,
dates, specimens deposited and ethics apply only to field studies (158 of 200). Gaps v3 status works: 39 gaps
"addressed_here", almost all from the abstract / introduction.

## 2026-12-07 (i) · Co-infections (facts v7) and clinical case reports (notebook 20 pilot)

Facts v7 (`gtra-facts-ft-pilot-v7`): `coinfections` block - pathogens found together in the same tick, pool, host
or person (2+ names), organism, unit, n_coinfected, n_tested, place, country, evidence; impossible counts
(coinfected > tested) are dropped to null. Table facts_coinfections. Regression F15.
`gtra/fulltext_clinical.py` (`gtra-clinical-ft-pilot-v1`): selection by a case_report section or title / abstract
wording (case report, a case of, case series, an NN-year-old); input = case report + methods + results +
discussion, 14,000 characters. One record per patient (or group): patient species, n, age, sex, place, country of
infection, exposure, travel_from, tick bite, tick, days to onset, pathogen, co-pathogens, diagnosis, symptoms,
treatment, outcome, year, evidence; literature cases are not counted. Public file: age as a 10-year band, no
place, symptoms or quoted text. Regression CL01-CL03.

## 2026-12-07 (j) · Clinical pilot and co-infections evaluated

Clinical v1 (60 random case reports of 464 found, 3.3 % of full texts): 51 case records, 157 patients, from 45
papers; evidence in the text 100 %. Read every record against the text. Correct in most fields; issues: (1) many
human "cases" are a tick attached (scalp, eye), a bite reaction, tick paralysis or alpha-gal syndrome, not an
infection - pathogen empty, which made "pathogen named in the paper" look low (59 %) -> new field `condition`;
(2) a mite dermatitis (Psoroptes) was given as the pathogen -> mites / lice are ectoparasite_infestation, pathogen
""; (3) "70 calves with clinical signs" is a clinical survey, not 70 cases -> new field `design` (single_case /
case_series / clinical_survey); (4) 15 of 60 selected papers had no case: surveys whose title says "a case of"
or "a group of dogs", and non-tick case reports (papillomatosis, lungworm) - correct empty answers, small cost.
Co-infections (facts v7, 200 papers): 131 records from 24 papers, evidence in the text 96 %; counts right in the
records read. One denominator error type: "3 of 34" B. afzelii-positive ticks stored with n_tested = all ticks ->
`of_positive` taken from the evidence when it differs from n_tested. Zero-count records (combination tested, none
found) are kept as negative results.
Clinical v2 rerun: 60 records, 450 patients from 51 papers; conditions infection 35, tick attachment / bite 18,
ectoparasite 4, paralysis 2, alpha-gal 1; pathogen named in the paper for 100 % of infections. 365 of the 450
patients are from 9 clinical-survey records (e.g. 274 sick dogs in one prevalence study) -> left out of the case
summary by default. False cases: bovine warts and a seven-legged tick specimen given as "tick attachment", a cell
culture isolate as a clinical survey -> v3 prompt says what is not a case; regression CL06.
Clinical v3 rerun: 56 records, 456 patients, 48 papers; the three false cases are gone (warts, seven-legged tick,
lungworm). Two losses: (1) deaths inside group records disappeared (SFTS: 7 patients, 2 died, recorded as one group
with outcome unknown; theileriosis outbreak: 11 died) -> v4 `n_died` per record; (2) "travel_from" was ambiguous
(a Japanese researcher infected in Malaysia was once given JPN, once nothing) -> v4 `home_country` when it differs
from the country of infection = imported case. One new false case (a dipping trial on cows). Regression CL01 / CL02
now check home_country and n_died.

## 2026-12-07 (k) · Notebook 13 ready for the first 1,000 papers

Notebook 13 now runs six prompts: entities v8, facts v7 (with the reporting block and co-infections), occurrences,
claims, gaps v3 (candidate sentences of every included paper) and clinical v4 (case reports selected without
cost). `LIMIT = 1000` (cell 5) takes the same 1,000 full-text papers for every prompt: the 200 pilot papers first
(already answered), then a stable random order (md5 of the id, the same in every session). New cell 9e: gaps table,
reporting checklist, clinical cases, co-infections. Audit after this run, then LIMIT = None.

## 2026-12-07 (l) · Facts v8 (environment, risk factors) and marker genes (rules), before the 1,000-paper run

Facts v8 (`gtra-facts-ft-pilot-v8`): `environment` (habitats from a fixed list, land use, altitude, temperature,
humidity, season as written, climate_data_used) and `risk_factors` (outcome, population, factor, measure OR / RR /
PR / HR / IRR, value, CI, p-value, adjusted, significant; only when a measure or a p-value is reported; an interval
that does not hold the estimate is dropped). Marker genes by rules in scan_text / scan_store (16S, 12S, 18S, ITS,
COI, cytb, gltA, ompA/B, sca4, 17 kDa, groEL, msp, fla, osp, IGS, MLST, glpQ, kdr, Bm86, whole genome, metagenomics
...). Regression F16-F17. The 200 pilot papers must be asked again (v8) in notebook 12 before the run.

## 2026-12-07 (m) · Publication profile (notebook 21) and new rules (permits, data links, figures)

Where the lab work was done was already in facts (lab_work steps with a country, `lab_vs_field`: research step
abroad vs commercial service abroad); notebook 13 now writes lab_vs_field.parquet. No new prompt field needed.
Rules (scan_store, free, every full text): permits (field permit, export / import incl. Nagoya, CITES, MTA,
landowner consent; read in Methods + ethics / declarations / acknowledgements), data / code links (GitHub, Zenodo,
Dryad, Figshare, OSF, GBIF, VectorBase...), figure kinds from figure captions (map, phylogeny, distribution model,
tick photographs). `gtra/metadata_profile.py`: open-access route (diamond = gold in DOAJ without APC), APC list /
paid, journal kind from the title, regional journals, language, citations (count, FWCI, percentile), retractions,
citations inside the corpus by group (study income), tested-absent records (prevalence with 0 positive; occurrence
absences). Notebook 21 runs it all; not yet: policy citations (no open source), predatory-journal lists, received /
accepted dates (front matter is not in the store).

## 2026-12-07 (n) · First records vs citations of earlier corpus papers

`claims.citation_check`: for own country-level first records, the earlier corpus papers found by
earlier_in_corpus (records of this run: occurrences / positive field prevalence; mentions: abstract entities of
notebook 07) are matched with the claiming paper's reference list (OpenAlex oa_referenced_works). Status:
no_earlier, earlier_cited (the authors cite earlier evidence: often a narrower claim - first molecular, first in
a host or region; see the qualifier), earlier_not_cited (possibly overlooked prior work), only_mentions_not_cited,
refs_unknown (no reference list in OpenAlex). Not proof either way: the earlier paper may report another region
of the country, or the claim may cite a non-indexed source. Runs in notebooks 13 (cell 9c) and 16.

## 2026-12-07 (o) · Identification keys standardised and dated

`gtra/id_keys.py`: the identification_key of facts (as written) is split into references (first author + year;
"Walker et al." without a year -> the usual 2003 key), merged by first author and year, and named from a table of
~50 common keys and textbooks with the region each covers (Africa: Walker 2003, Hoogstraal 1956...; Europe:
Estrada-Peña 2004 / 2017, Hillyard 1996...; Americas: Keirans & Litwak 1989, Barros-Battesti 2006, Nava 2017...;
Asia: Yamaguti 1971, Teng & Jiang 1991...; Oceania: Roberts 1970, Barker & Walker 2014; genus revisions;
veterinary textbooks). Per paper: newest / oldest key year, age of the newest key at publication, whether a key
made for the study's own region (or a global revision) is used, textbook only, unnamed only. Notebook 21 cell 9
by study continent and decade. Pilot check: all 49 written keys parsed into the expected references.

## 2026-12-07 (p) · Who did what, and women first / last authors (notebook 22, private)

`gtra/authorship.py`: author_contrib sections parsed by rules into 15 CRediT-like roles per author (initials with
or without dots, "M. D. F." joined, full names, "all authors"; CRediT lists, name (roles [lead]) lists and plain
sentences). Checked on 6 EuropePMC statements of different styles: all authors matched in 5, roles as written
(after two fixes: "designed the experiments" is not lab work; "description" is not software). Per paper and role:
done by a local author (from a study country) or a foreign one; "local hands, foreign minds" = local authors only in
field / lab / resources roles while conception, analysis, writing, supervision or funding are all foreign.
Gender: the notebook-05 dual-LLM consensus cache (prob >= 0.9; key "name||ISO2"; name-only fallback when every
country agrees); first / last author gender and women's share of authors with known gender, by study income,
continent and decade, always with coverage. Private folder; only *_AGGREGATE.csv tables are meant for release.
The cache was built for the earlier corpus: authors not in it stay unknown (a fill-in run with notebook 05 is
possible later).

## 2026-12-07 (q) · Grant details and grant-to-paper timing (notebook 17 cell 8f)

`gtra/awards.py`: OpenAlex award records (title, funder, scheme, funding type, amount + currency, start / end
years, provenance, lead investigator and the country of their institution), cached. Awards come from the harvest
(works.awards) and from award numbers read in the papers' text when the funder is linked (lookup by funder id +
number, with and without spaces). Per paper x award: years from grant start to publication, years after the end,
timing (before_start - often a wrong link or a continuation grant; during; 0-2 years after; 3+ years after).
Per paper: number of awards, amounts summed per currency (not converted), earliest start. Lead-investigator names
stay private. Coverage depends on the funder (NIH exporter records are rich; Crossref grants are often bare).

## 2026-12-07 (r) · Research that reached policy (notebook 23)

`gtra/policy.py`. Overton is the reference source for policy citations (free for non-commercial academic research
on request; API key as the Colab secret OVERTON_API_KEY; documents citing each DOI, 1 call / s, cached). Until a key
exists, an OpenAlex proxy: reports / books / other documents published by WHO or PAHO, and reports / other
documents by staff of WHO, FAO, WOAH, ECDC, EFSA or CDC, that cite our papers (journal articles of WHO journals and
book chapters by CDC staff are excluded: not policy). OpenAlex holds few policy documents (about 1,300 WHO / PAHO
reports and books), so the proxy is a floor. Altmetric's policy counts are free only for university scientometric
researchers, so they are not used. Per paper: cited in policy, number of documents, organisations, first policy
year, lag; summaries by study income, continent, decade and subfield.

## 2026-12-07 (s) · Clinical trials (notebook 24)

`gtra/trials.py`: registry numbers in papers (NCT, ISRCTN, EudraCT / EU CT, PACTR, ChiCTR, CTRI, IRCT, ACTRN, DRKS,
UMIN, jRCT, KCT, TCTR, NTR, SLCTR, ReBEC, RPCEC) from abstracts and full texts; ClinicalTrials.gov API v2 (free) for
26 tick-borne conditions and tick bites: status, type, phase, start / completion, sponsor class, site countries
(ISO3) and their income groups, enrolment, interventions, results posted, reference PMIDs. Links: the paper writes
the NCT number, or the trial record lists the paper's PMID (result / background). Q fever and tularemia kept apart
(mostly not tick-borne). Live test 2026-12-07: 244 trials (Lyme 130, TBE 57, Q fever 11, tick bite 9, CCHF 8,
babesiosis 7, alpha-gal 6...); results posted 13 %; sites mostly USA and Europe. WHO ICTRP has no open API.

## 2026-12-07 (t) · Patents (notebook 25)

`gtra/patents.py`: works with Lens.org (secret `LENS_TOKEN`), Google Patents on BigQuery (secret `GCP_PROJECT`), or
both. Search on title + abstract (claims optional for Lens) with tick genera, tick-borne, acaricide, Lyme / Borrelia,
Babesia, Theileria, Anaplasma, Ehrlichia, CCHF, SFTS... Each hit gets a relevance label: core, pathogen,
ticks_context (the word tick near flea / parasite / animal / repellent) are kept; acaricide_only (mostly crop mites)
and none are moved apart. Lens and Google records are merged by a shared publication key (US pre-grant numbers
normalised) and grouped into families by union of both family ids. Per family: earliest priority year, first
applicant and its type (university / public research / company / individual), applicant country and income group,
offices filed in (any LMIC office), granted, topics (CPC + words: vaccine, diagnostic, ectoparasiticide,
repellent, biocontrol, device, therapeutic, molecular). Links to the corpus from DOIs / PMIDs in the cited non-patent
literature. The BigQuery query is dry-run first and refuses above `MAX_GB` (free tier 1 TB / month). Not run
here (no token / project in the sandbox); tested with simulated records.

## 2026-12-08 (u) · Extractor validation (notebook 26)

`gtra/extraction_validation.py` (the screening keeps its own `validation.py`, notebook 05): reads every check sheet
(notebooks 11, 12, 14, 16, 17, 18, 19, 20, 25; column `correct`, patents `is_tick_patent` compared with `kept`),
maps answers to yes / no / unsure (French too), and gives per extractor and stratum: rows checked, precision with a
Wilson and a paper-level bootstrap 95 % interval (rows of one paper are not independent; the bootstrap is the one to
report), papers, missed items noted in `fix`, and "too few" below 50 rows. Also accuracy by study income group and
continent (the tools must work as well on LMIC papers before any equity claim), the error list (private, Drive
only), progress per sheet, and one methods sentence per extractor. Precision only: recall needs papers read in full.

## 2026-12-08 (v) · Full-text representativeness (notebook 27) and repo cleanup

`gtra/coverage_weights.py` + notebook 27: coverage of parsed full texts on the final corpus (not the v11 list of
notebook 09) by decade, OA route, language, journal kind, regional journal, study income group, continent and
subfield (share, ratio, chi-square, Cramer's V); post-stratification weights (default study income x decade x OA
route; cells with < 20 full texts merged by dropping the last variable; trimmed at the 99th percentile; rescaled to
the corpus size), balance before / after (standardised differences), Kish effective sample size, and weighted vs
unweighted full-text results. Rule: report full-text results with and without weights; the weighted one is the
corpus estimate; weights do not fix differences inside cells.

Cleanup: the 14 notebooks of the first build moved (not deleted) to `notebooks/legacy_v1_build/`; new
`docs/PIPELINE.md` (notebooks 01–27: what, cost, output, state, run order); `REPRODUCIBILITY.md`, `README.md` and
`notebooks/README.md` now say they describe the first build and point to it.

## 2026-12-08 (w) · Review of notebooks 17, 26, 27 outputs: fixes

- Income groups: the World Bank API list has no Taiwan and no French overseas departments; `INCOME_EXTRA` adds TWN
  and GUF / REU / GLP / MTQ / MYT as high income (World Bank classification file; France). Most of the 115 papers
  with a blank income group in notebook 17 were Taiwanese studies.
- `to_iso3`: retired ISO3 codes (CSK, YUG, SCG, ANT, ZAR, TMP, ROM) mapped to current ones.
- Notebook 17: share of papers with any funding sign by income group printed before the funding-origin table (its
  denominator); grant amounts labelled as whole-award totals; PI-country shares flagged as describing funders that
  publish PI countries.
- Notebook 27: `POPULATION = "open_access"` option (closed papers: 40 % of the corpus, 3 % with full text, weights ~34,
  effective sample size 2,873 of 14,064 with "all"); main full-text estimates on the open literature, whole-corpus
  weighted figures as sensitivity. Coverage detail tables show levels with 50+ papers only.

## 2026-12-08 (x) · Review of notebooks 21–25 outputs: findings and fixes

- **Retracted papers**: OpenAlex lists 27 retracted tick works 2000–2026; the corpus has 0. OpenAlex prefixes their titles
  with "RETRACTED:", which the notice rule (`record_kind.NOTICE`, `doc_types`) reads as a retraction notice. Notebook 21
  now lists every retracted work of the harvest with its screening decision (`retracted_in_harvest.csv`). To decide for
  v1.1: keep retracted articles as a flagged layer (not notices), excluded from analyses but counted.
- Notebook 21: "PubMed" (837) and blank (2,592) were shown as top journals: papers whose primary OpenAlex location is
  a repository or has no source. Journal tables now use journal-type sources only, with the shares printed.
- Notebook 22: the gender cache path was the anonymised repo path (0 names found); it is now searched on the Drive.
- Notebook 23: without Overton, the OpenAlex proxy finds 23 citations (22 from one ECDC report): not reportable.
- Notebook 24: ran as expected; trials are a context dataset (8 % of completed interventional trials link to a corpus
  paper, as tick-focused inclusion predicts).
- Notebook 25: no source configured yet.
- Open point: two permit rule sets give different shares (notebook 17 statements: collection 3.7 %, export 0.3 %;
  notebook 12 rules shown in 21: field 2.6 %, export 0.5 %) and full-text denominators differ (12,328 / 13,332 /
  14,064). One definition to choose before the papers.

## 2026-12-08 (y) · Repository cleaned to the current build

On request, every file not used by the current build was removed (124 files): the `sosci_pipeline` engine and its
config, `pipeline/reference/`, first-build notebooks (enrichment, extraction benchmarks, structure analysis, side
analyses, climate runners, legacy screening), `validation/`, `explorer/`, the paper placeholders, first-build data
tables (topics, GBD, World Bank, GBIF, funder list, validation sheets) and first-build docs (`REPRODUCIBILITY.md`,
engine docs, preliminary results). Kept data: `gold/gold_included_ids.parquet` (comparison set of notebooks 03, 04),
`lexicon/curated_additions.csv`, `validation/gtra_v1_validation_labels.parquet`. Everything removed is on the branch
`archive/first-build`. `pyproject.toml` now installs `gtra` + `fulltext`; README rewritten with current numbers.

## 2026-12-09 (z) · Data model and release builder (notebook 28)

`docs/DATA_MODEL.md` + `gtra/release.py` + notebook 28: the atlas is released as linked tables organised by what
one row is, in six layers (1_core, 2_content, 3_links, 4_reference, 5_indicators, 6_quality), keyed on `oa_id`,
`iso3`, `taxid`, `funder_key`, `nct_id`, `family`. `papers` merges every per-paper module output (columns prefixed
by module). Authorships carry OpenAlex author IDs only (no names, ORCID, raw affiliations). `scrub` removes
quote / evidence / abstract / text / name / ORCID / e-mail / gender columns and text columns > 400 characters;
`privacy_check` must be empty before writing. Gender only as aggregates with >= 10 papers per cell. Output:
parquet + csv per table, `data_dictionary.xlsx`, `datapackage.json` (Frictionless), `README.md`, `manifest.csv`,
DuckDB file, zip for Zenodo. `INCLUDE_PILOT = True` builds a preview with the 200-paper pilot tables marked
`stage = pilot`; v1.0 uses the full run only.

## 2026-12-09 (aa) · Release: everything openly allowed

On request, the release keeps all openly licensed information (`OPEN_DATA = True`, default): all OpenAlex CC0
metadata including author names, ORCID iDs and affiliations as printed (e-mail addresses masked), keywords, MeSH,
topics, concepts, SDGs, funders / awards, citations by year; new tables `cited_works` (reference lists, CC0),
`authorship_roles` (CRediT roles per author) and `abstracts_open` (abstracts only for CC BY, CC0 and public-domain
papers, licence per row; NC / ND / SA licences left out as they are not compatible with a CC BY 4.0 release).
Still never shared: other abstracts, full texts, quotes / evidence, inferred gender per person, licensed exports.
`OPEN_DATA = False` gives the stricter release. Table name `references` avoided (reserved word in SQL).

## 2026-12-09 (ab) · Review of all outputs; release adds the abstract dataset of notebook 07

Notebook 07's public layer (`entities_full/release_v11/public/`: papers 91 columns, organisms 155,892, places 64,024,
periods 34,293, drivers 32,533, control 30,064, relations 49,125; reference taxa, vocabulary, curated names) was
missing from the release spec: added as `abstract_*` tables, `taxa_in_corpus`, `vocabulary`, `curated_names`, and
its per-paper columns merged into `papers` with prefix `abs_`. Full-text denominators to name in the papers: 14,064
parsed full texts (notebooks 18, 20, 27), 13,332 scanned by the rules (12), 12,328 with a statement section (17),
10,922 with Methods / Results usable by the LLM (13).

## 2026-12-09 (ac) · Drive inventory (notebook 29)

The Drive connector returns 5 files per call, too slow for hundreds of files, so the inventory runs in Colab:
`gtra/inventory.py` walks data_raw, preprocessing_data, fulltext_store and release; one row per file (folders with
> 500 files summarised), parquet rows / columns from metadata; `CATALOG` maps each path pattern to notebook, kind
(raw, result, result_private, public, review_sheet, cache, test, report, reference, log, release) and purpose;
flags older prompt versions, duplicate names and unknown files; reports how much of each check sheet is filled.
Nothing is moved or deleted.

## 2026-12-09 (ad) · GBIF as second name authority everywhere NCBI was the only check

Notebooks 06, 07 and 13 (names step) checked unknown names and LLM corrections against the lexicon and NCBI only
(the occurrence step of 13 / 14 already used GBIF for ticks). Now `lookups.gbif_names` (GBIF Backbone, includes the
Catalogue of Life; free, cached like ncbi_names) is asked for every name NCBI lacks. `curation_queue(unres, ncbi,
gbif)`: an EXACT GBIF match (accepted or synonym -> accepted name; not doubtful; species / genus rank) in the right
facet is accepted automatically (`source = gbif`, `gbif_key`); a FUZZY match with confidence >= 90 is only suggested
(`gbif_fuzzy`). `add_llm_suggestions(..., gbif_fn)`: an LLM correction unconfirmed by lexicon / NCBI is accepted when
GBIF matches it exactly in the right facet (`verified_by = gbif`). GBIF facets: Ixodida -> ticks; Bacteria, Archaea,
Viruses, Protozoa, Chromista, Fungi, Apicomplexa, Euglenozoa -> pathogens; Chordata -> hosts; other animals and
plants -> other organisms. Tick-borne microbe genera that GBIF misplaces (Theileria matched to an animal homonym) or
leaves without a kingdom (Babesia, Coxiella, Cytauxzoon) are forced to pathogens; a match without a kingdom is never
accepted. Decisions accepted through GBIF are written to the curated additions with `taxid` empty and
`note = gbif:<key>`. Live check 2026-12-09: Dermacentor tamokensis, Bothriocroton concolor, Capra hircus exact;
Ixodes mashpiensis (new species) and Haemaphysalis fusca only at genus: left for review.

## 2026-12-09 (ae) · Review fixes of the 1,000-paper run (no LLM cost)

- Risk factors: `measure` stays as the model answered (v8); new `measure_detail` reads what an "other" measure is from
  the numbers and the evidence: odds / risk / prevalence / hazard / incidence-rate ratio, chi-square, Fisher,
  regression coefficient, correlation, t-test / ANOVA / non-parametric, percent difference, test_p_value_only (a
  comparison reported only by its p-value), other_estimate. 68 % "other" in the run.
- Claims: qualifiers stay as written (the prompt asks for it); new `qualifier_category` (questing, on_host,
  established_population, molecular_detection, serology, isolation_culture, imported_travel, human_case, in_ticks,
  geographic_scope, other) recognises English, Russian, Spanish, Portuguese, French and Chinese wording, and
  `qualifier_script` (latin / cyrillic / cjk / arabic / greek).
- Gap summaries copied from the paper (2.7 %): already blanked in the public file by `fulltext_gaps.public` (kept in
  the private table for review).
- Borrelia names stay as written (user decision): B. burgdorferi and B. burgdorferi s.l. are not merged.

## 2026-12-09 (af) · Rerun review (notebook 13, 1,000 papers): GBIF and measure_detail work; qualifiers widened

GBIF settled 25 names (7 exact, 18 LLM corrections confirmed): names left for review 105 -> 79; names not confirmed in
the dataset 141 -> 112; occurrence records 8,167 from 630 papers (8 failed papers recovered). measure_detail: "other"
973 -> 100 (test_p_value_only 535, odds_ratio 454, chi_square 131, regression_coefficient 105, correlation 62...).
Qualifier categories still left 385 / 597 as "other": widened (co_infection, naturally_infected, life_stage,
genotype_strain, morphological_identification, autochthonous_local, range_extension, more hosts, "in <Place>"),
and notebook 13 prints the most frequent remaining "other" qualifiers for the next round.

## 2026-12-09 (ag) · Qualifier categories, round 2 (from the 210 distinct "other" qualifiers of the run)

Restored `established_population` (lost in round 1, so "established populations" fell to other) and added
novel_taxon, genome_sequence, vector_role, acaricide_control, clinical_disease, abundance, habitat_setting,
infection_detection; broad groups are tested last so specific ones win ("seropositive" -> serology). Run before:
254 / 597 qualifiers "other"; the most frequent of them are now placed.

## 2026-12-09 (ah) · Qualifier categories, round 3

Rerun: "other" 385 -> 254 -> 131 of 597 qualifiers (22 %), 125 distinct, nearly all single phrases. Added
experimental_lab and tick_biology_molecular, and more words to on_host (squirrel, parasitizing, infestation, primary
host, Russian "sheep / goats / blood"), life_stage (unfed), novel_taxon (novel), range_extension (northward),
imported_travel (invasion), clinical_disease (outbreak). What remains "other" is vague wording ("possible
occurrence", "new records", "untargeted species"): left as is.

## 2026-12-09 (ai) · One-click validation of name suggestions (ok column)

Names review sheets of notebooks 06, 07, 13 (`names_to_review*.xlsx`): new first columns `ok` and `proposal` (what
`ok = y` will do, in words: an NCBI / GBIF match, the LLM's corrected name with its reason, or moving / ignoring a word
that is not an organism). `ok = y` -> the proposal becomes the decision (accept / edit / move / ignore); `ok = n` ->
kept as written (`skip`, not asked again); the edit columns stay for anything else. `entities.save_review_queue`
keeps what was typed before (ok, decision, edit columns) when the sheet is rebuilt, puts open rows on top and adds a
"how to fill" sheet; `apply_curation` also reads `ok`, so editing the sheet and rerunning only the apply cell works.
Occurrence tick names (`occurrence_names_to_review.xlsx`, notebooks 13 / 14): same `ok` + `proposal` columns;
`ok = y` = use_suggested, `ok = n` = keep_as_written.

## 2026-12-10 (aj) · Occurrence names sheet: non-ticks and medium-confidence rows

Review of the rebuilt `occurrence_names_to_review.xlsx` (37 rows): the LLM correctly flags fleas / lice (C. felis ->
Ctenocephalides felis, F. subrostratus -> Felicola subrostratus) but the proposal read "use ...", so ok = y would have
put a flea into the tick records. Now such rows propose "NOT A TICK ... ok = y removes these records" and `ok = y`
(or decision `not_a_tick`) sets them aside as non_tick. Medium-confidence names already accepted say "already using
X (please confirm)". Guesses to check by hand: Haemaphysalis "pitini" -> H. tiptoni; H. leachi -> Haemaphysalis
elliptica (correct for southern Africa).

## 2026-12-10 (ak) · 6,000-paper run review; clinical deaths check

6,000 papers (about 6 h): 48,935 tick records from 3,730 papers (species in text 99.8 %, country 97 %, coordinates
22 %, coordinates also found by rules 65 %, hemisphere 99.5 %); 30,373 field prevalence records (99.1 % in the text);
5,096 claims; 13,060 gaps; 8,777 risk factors; 2,611 co-infections; checklist mean 0.46; all rates as at 1,000 /
3,000 papers. Clinical deaths jumped to 618 (24 at 3,000): the headline summed every record, clinical surveys of sick
animals included, while the table leaves them out. New check `died_le_patients`; notebook 13 now splits deaths
(case reports / series vs clinical surveys) and lists records with 10+ deaths. Notebook 13 defaults now
LIMIT = 6000 and run switches on (the settings of the last run).

## 2026-12-11 (al) · Full run of notebook 13 (all 10,922 full texts): review

597 min; only unanswered papers sent (entities 4,922, facts 4,924, occurrences 4,941 incl. retries, claims 6,971,
gaps 8,720, clinical 142). Answers: entities 10,922, facts 10,919, occurrences 10,896 / 10,922; claims 10,334 /
10,334; gaps 13,649 / 13,649; clinical 369 / 369. Results: 91,084 tick records (Darwin Core) from 6,846 papers
(13,809 absences; species in text 99.8 %, country 97 %, date 80 %, coordinates 22.5 %, coordinates also found by rules
65 %, hemisphere 99.7 %); 55,713 field prevalence records (99.1 % in text); 147,243 organism items; 143,332
host-tick-pathogen links; 14,339 claims from 7,543 papers (evidence 99.7 %); 29,573 gaps from 11,817 papers (11,753
open); 15,479 risk factors (2,229 papers); 4,852 co-infection records; checklist on 10,919 papers (mean 0.46);
375 clinical records (deaths 65 in case reports / series, 589 in clinical surveys; none above the patients; 10+ deaths:
lumpy skin disease cattle 459 / 459 KAZ, wildlife infestation 110 / 110 USA, CCHF 17 / 34 IND, TBE 14 / 14 MNG,
Theileria cattle 11 / 20 ZWE). Names: 622 entity names and the occurrence sheet left for review.
Changes: occurrence names the LLM says with high confidence are not ticks (fleas, lice, mites, keds) are set aside
automatically (`name_method = llm_not_tick`) and listed in the sheet to confirm (ok = n puts them back); qualifier
categories round 4 (n. sp. / first described -> novel_taxon, nymphal, morphological_anomaly, genetic diversity /
phylogenetic -> genotype_strain, wild-caught, exotic, host words).

## 2026-12-12 (am) · Notebook 28 first preview: privacy check and write fixed

Preview v0.9: 53 of 58 tables. Privacy check flagged 17 items, none a real leak: long cells that are lists of IDs or
items (grant titles, earlier papers of a claim, accessions, primers, coordinates, funder lists, URLs), ORCID-shaped
digits inside DOIs / URLs, a boolean flag named `repository_has_fulltext`, and e-mail addresses inside OpenAlex author
names and CC BY abstracts. Now: those columns are allowed as long; DOI / URL / ISSN / accession columns skip the ORCID
test; boolean and numeric columns are never "private names"; e-mails are masked as "[e-mail]" in author names and open
abstracts (as already done for affiliations). Free text from the papers (evidence, quotes, context) is still refused.
Write failed on `women_authors.group` (decades and labels mixed): mixed columns are written as text. Built tables:
`facts_environment` from the `env_` columns of facts_sampling (moved out of it); `tick_taxa` from the versioned
lexicon file (`taxa_lexicon_<version>.parquet`, facet `tick_taxa`); `rules_per_paper` is marked full (the rule scan
covered every parsed full text; its file is in the pilot folder). Still missing by design: patents (key),
extraction_accuracy (after the check sheets, notebook 26).

## 2026-12-13 (an) · Answers to the specialist review: evidence levels, neutral equity fields, world list of ticks

- **Detection is not transmission** (`network.evidence_levels`): every pathogen-in-tick record gets a level:
  1 found in fed ticks from a host or of unknown origin, 2 found in questing ticks, 3 isolated / cultured,
  4 transstadial / transovarial (a sentence naming the pathogen with that cue, not negated), 5 transmission or vector
  competence shown (experiment record, or a sentence with a transmission cue), 0 tested and never found. Experimental
  records are no longer dropped: they are kind `pathogen_tick_experiment`, kept out of prevalence sums. Summary per
  link: `evidence_level` (highest), `papers_vector_evidence` (papers with level 4-5). Papers write "found in" for
  levels 1-3 and "vector" only for 4-5. Notebook 13 cell 9d uses the full texts; notebook 15 gives levels 0-3 and 5.
- **Neutral per-paper fields in the release**: `parachute` -> `no_author_in_study_country`; "local hands, foreign
  minds" columns -> `local_in_field_lab_roles`, `local_in_design_analysis_roles`, `foreign_in_design_analysis_roles`,
  `local_only_in_field_lab_roles`. Judgement words stay in aggregate tables only (`share_parachute` per country).
  README "Intended use": aggregate analyses, no ranking of named people or institutions.
- **World list of ticks** (`gtra/tick_checklist.py`, notebook 30): Guglielmone, Nava & Robbins (2023) Zootaxa 5251,
  GBIF checklist doi:10.15468/2b9vbx (CC0): 763 hard-tick species (5 fossil), countries parsed for 752 (4,851
  species x country pairs; 1 phrase left unparsed: an exclusion). Saved in `data/lexicon/world_list_hard_ticks.parquet`.
  Names: valid / synonym (old combinations such as *Boophilus*, subspecies, GBIF backbone synonyms) / genus /
  soft_tick (Argasidae not covered: the 2010 world list on GBIF holds only families) / not_listed. Records: in or
  outside the species' country list (outside = review sheet with `ok`), and dated complexes (`COMPLEXES`: *A.
  cajennense* before 2015, *R. sanguineus* before 2022, *R. microplus* in Australasia before 2013, *I. ricinus* in
  the range of *I. inopinatus* before 2015, *D. variabilis* before 2021): a starting list for a tick taxonomist.
  Release: `tick_records` takes the checked file when present; new tables `world_list_hard_ticks`, `tick_name_check`.
- **Language recall probe** (`gtra/language_probe.py`, notebook 31): the word for "tick" in 24 more languages
  (Russian, Ukrainian, Bulgarian, Serbian / Croatian, Polish, Czech, Slovak, Hungarian, Romanian, Baltic, Finnish,
  Scandinavian, Dutch, Greek, Turkish, Persian, Arabic, Hebrew, Chinese, Japanese, Korean, Thai, Indonesian / Malay).
  OpenAlex ignores accents, so "fästing" (= fasting) and "flåt" (= flat) are left out, and Vietnamese "ve" is too
  common. First run here (2026-12-13, without an API key, page paging): 4,923 records, 1,999 with a Block A term
  (the harvest could see them), 2,924 candidates. Reading samples: most candidates are mites (蜱螨亚纲 = Acari,
  Russian / Ukrainian / Persian "клещ / кліщ / کنه" for spider mites), the pesticide chlorpyrifos (毒死蜱), or
  homonyms (Lithuanian "erke" as a brand, "Puuk" as a village, "Flatt" as a surname). A word check finds about 240
  with tick or tick-borne words, many of them disease-only (out of scope). Expected gap: well under 1 % of the
  corpus; notebook 31 screens the candidates with gtra-screen-v1 for the number to report.

## 2026-12-13 (ao) · Notebook 30 first run reviewed; notebook 31 searched (not screened yet)

Notebook 30: 91,030 records; names 523 valid, 17 synonyms, 24 genera, 174 soft ticks, 81 not listed, 72 not species.
Records: 81,323 valid, 6,576 genus only, 2,465 soft ticks, 619 not listed; 5,493 present records (8.2 % of the
checkable ones) outside the known range; 3,828 kept at complex level. Fixes after reading the output:
- The GBIF (Plazi) version of the list has genus typos ("Amblyoma tigrinum", "Demacentor kamshadalus"): corrected
  (`fix_world_list`), which removes the 2nd and 4th most frequent "not listed" names (287 + 40 mentions).
- Old names added: *H. detritum* -> *H. scupense*, *H. plumbeum* -> *H. marginatum*, *Amblyomma transversale* ->
  *Africaniella transversale*. Strings with several names ("X and Y") -> not_species. Names missing from the list but
  accepted by GBIF in Ixodidae are marked "check" (list gap, recent or disputed).
- Most out-of-range records were *R. sanguineus* and *R. turanicus*: the list uses the narrow sense (R. sanguineus s.s.
  in 12 countries after the 2018 neotype; R. turanicus s.s. in Uzbekistan only). Outside those ranges the records are
  now kept as the group (s.l.), range not checkable, not errors (`RANGE_COMPLEXES`; also southern African *H. leachi*
  = probably *H. elliptica*). What remains outside the range is the real review list (e.g. *H. marginatum* in
  Germany: 46 records from 2 papers, adults found since 2018, brought in as immatures by migrating birds — genuine new records).
Notebook 31: 4,919 records in 24 languages, 1,999 with a Block A term, 1,460 already harvested, 2,916 candidates
(2,415 with an abstract). Screening not run yet (RUN_SCREEN False).

## 2026-12-13 (ap) · Second runs of notebooks 13 (cell 9d), 30 and 31 reviewed

- **Evidence levels (13, 9d)**: 47,482 pathogen-in-tick field records + 3,458 experimental records (no longer
  dropped). Records: found in fed / unknown-origin ticks 20,812; in questing ticks 14,750; isolated 434; passed between
  stages or to eggs 1,266; transmission shown 826; tested negative 12,852. Links (6,529 pathogen x tick): 194 with
  vector evidence (level 4-5), 4,669 found only, 1,666 never positive. Levels 4-5 come from a sentence cue, which can
  also fire on background sentences about other studies: the sentence is now kept (private `evidence_cue`) and a
  60-record check sheet (`network/evidence_levels_check.xlsx`, ok = y / n) gives their precision.
- **World list (30)**: after the fixes, outside the known range 2,074 present records (3.2 % of 64,183 checkable;
  was 8.2 %); not listed 169 records (was 619); 6,465 kept as groups. Still outside the range: a cluster of African or
  Mediterranean species reported from Pakistan (*H. marginatum*, *H. excavatum*, *R. decoloratus*, *H. truncatum*,
  *R. appendiculatus*, *A. variegatum*), likely misidentifications; *A. cajennense* outside the Amazon and *R.
  microplus* in Australia are now kept as groups (s.l.) too; adventive records (*H. marginatum* in Germany, *A.
  americanum* in Canada) are genuine. 434 species x country pairs to review.
- **Language probe (31)**: 2,916 candidates screened (2,859 agree, 57 tiebreak): 106 tick-research papers missed by
  the search (+0.3 % of the corpus), 15 uncertain. Most: Persian 26, Turkish 17, Japanese 11, Chinese 10. Some
  inclusions look wrong (event notices such as "Noc vědců 2019", "Den biologie 2018"), and 171 answers have evidence
  that is not a verbatim span: the 106 + 15 are to be read by a person before deciding. Search recall for languages
  outside Block A: at least 99.7 % of the included corpus size.

## 2026-12-14 (aq) · Second coder and fresh check sample (notebook 32)

- **Second coder** (`review_sheets.second_coder_sample`): 150 of the 598 coded records, same strata in the same
  shares, the same text coder 1 saw; the file holds no label of coder 1 or of the models (hidden key: stratum and
  coder 1's record number). Agreement = coder 1's blind codes (before adjudication) vs coder 2: Cohen's kappa on the 9
  classes and on include / exclude, bootstrap 95 % intervals, disagreements listed.
- **Fresh sample** (`review_sheets.fresh_sheets`): 100 full-run papers outside the 200-paper pilot, proportional to
  the parser, drawn once and kept; up to 6 rows per paper per extractor (facts, occurrences, claims, gaps, clinical,
  organism roles) + a coordinates tab (records with coordinates from 30 papers, 5 per paper, map link). Registered in
  `extraction_validation.SHEETS`, so notebook 26 reports precision per tab and parser with paper-level intervals.
  The pilot sheets stay as a second, optimistic estimate.

## 2026-12-17 (ar) · The names review sheet: the ok column accepts a typed name; abbreviations read from the papers

The first filled sheet (641 rows) showed how a reviewer actually answers: 332 rows ok = y, 4 n, 31 "/" (cannot tell),
15 empty — and **184 rows where the right name was written in the `ok` column** instead of y/n (ATNV -> Awat tick
nairovirus, B. parabrevis -> Brevibacillus parabrevis, H. spp. -> Hyalomma). `ok_to_decision` read only y/n, so all
184 would have been dropped. Now:
- a name typed in `ok` becomes `decision = edit` with that name (level from the words: one word = genus), and
  `verify_edits` looks it up in NCBI then GBIF, writing `edit_taxid` / `edit_authority` and, when the authority uses
  another combination, a note ("NCBI calls it Alectorobius puertoricensis"). Nothing is overwritten: the typed name
  is the reviewer's. Of the 184, NCBI confirms 140 (76 %; 90 viruses, 21 ticks, 21 bacteria, 8 plants).
- "/", "?", "-", "na", "unsure" = cannot tell: the row stays open instead of being read as a name.
- a typed answer that is a disease, a sign or a place is refused with a note asking for the pathogen or the facet
  (ECF, HFRS, NSD, ITBB, Heartworm, "South Africa" for Rsa, "Christia vespertilionis" for (E.) vespertilionis).
  With these rules 584 of the 641 rows are decided and 57 stay open (31 unsure, 15 blank, 11 flagged).
- the decided rows become `data/lexicon/abbreviations_reviewed.csv` (353 entries), reapplied by
  `abbreviations.apply_lexicon` so the same abbreviation is never asked twice, here or in another project.

Root cause: 536 of 641 rows were abbreviations and strain codes no authority can know. New module
`gtra/abbreviations.py` reads the definition from the paper's own text before any model is asked: "full name (ABBR)",
"ABBR (full name)", "ABBR, full name", "hereafter ABBR", and the genus spelled out elsewhere for "B. burgdorferi".
Letters must match the abbreviation and the phrase must look like an organism, so "(PCR)" or "(95 % CI)" cannot be
read as a name. On the reviewer's own 184 answers the rules recover 48 % from a standard definition sentence; strain
codes (Cox-asia, CLEOmar, DBSTV Hb-2019) still need a person. Notebook 13 cell 8 now runs, in order: NCBI, GBIF,
the reviewed lexicon, the papers' definitions, then the LLM for what is left.

## 2026-12-17 (as) · Second run of the names step reviewed; virus names follow ICTV

Cell 8 rerun: 622 rows written to the curated additions (9,558 in total), 584 of the 641 rows decided, 57 open
(31 unsure, 15 blank, 11 flagged). The papers' own definitions settled 88 names with no model and no cost. Of the
234 names typed in the `ok` column, 142 got a taxid; of the 241 model edits, 65 did. These taxids are now written
into the additions file (they were dropped before).

**Virus nomenclature.** 99 edits carry an authority note and 71 of them change the genus: almost all are the ICTV
binomials NCBI now uses for viruses the papers name in the old way (Dhori virus -> *Thogotovirus dhoriense*, Dugbe
virus -> *Orthonairovirus dugbeense*, Hantaan virus -> *Orthohantavirus hantanense*, Lassa virus ->
*Mammarenavirus lassaense*, Lloviu virus -> *Cuevavirus lloviuense*, CCHFV -> *Orthonairovirus haemorrhagiae*).
The atlas keeps the name the literature uses as the display name and the taxid as the link; the ICTV binomial should
be carried beside it as `accepted_name` so virologists can search either (to implement).
Two real corrections found this way: *Boophilus calcaratus* (typed) is a synonym of *Rhipicephalus annulatus*, and
"Rhipicephalus allguilleus" is not a species (NCBI matched the genus only; probably *R. appendiculatus* misread).

## 2026-12-17 (at) · Two names per organism: as the literature writes it, and as the authority writes it today

`accepted_name` added beside `name` everywhere a name is stored: `taxa_lexicon.ADDITION_COLS`, the mentions the
resolver returns, `paper_organisms.org_accepted_name`, `ref_taxa.accepted_name` and the release's `curated_names`
table. `name` stays the name the papers use (what the atlas shows and what a reader searches); `accepted_name` is
what NCBI, GBIF or ICTV uses today, filled by `verify_edits` when the two differ, and kept, not substituted. The
review sheet shows it in `edit_accepted_name` next to the typed name. On the current sheet 99 rows gain one: 76
viruses (the ICTV binomials: Dhori virus / *Thogotovirus dhoriense*, Hantaan virus / *Orthohantavirus hantanense*,
CCHFV / *Orthonairovirus haemorrhagiae*) and 6 ticks (*Boophilus calcaratus* / *Rhipicephalus annulatus*,
*Ornithodoros puertoricensis* / *Alectorobius puertoricensis*). A name accepted straight from an authority (ok = y on
an NCBI or GBIF match) needs no second name: there the name already is the accepted one.

## 2026-12-17 (au) · Many names, one organism: the same rule covers synonyms, acronyms and common names

Asked whether `accepted_name` also covers a virus the literature writes several ways (hepatitis C, hepatitis C virus,
HCV, *Hepacivirus hominis*). It does, because the two mechanisms work together:
- the lexicon already loads every NCBI name class (scientific name, synonym, equivalent name, common name, acronym)
  against the same taxid, and `display` keeps the familiar "... virus" form for virus species, so all four spellings
  of hepatitis C resolve to one taxid and one shown name;
- `_mention` now also fills `accepted_name` from the lexicon's `accepted` column when the shown name differs, not
  only for curated entries. So every organism in the atlas carries the name the papers use and the authority's name,
  whether it came from NCBI, GBIF, the reviewed lexicon or a reviewer.
The grouping key for counts stays the taxid, never the string: names without a taxid (strain codes, unresolved
abbreviations) cannot be merged and are reported as written.

## 2026-12-17 (av) · A name is never reported finer than it was written

Raised after the names review: a genus- or family-level mention ("Hyalomma spp.", "Ixodidae", "ticks") must not end
up as a species. Three places defaulted to `species` when no level was given: the occurrence records
(`fulltext_occurrence.table`), a reviewer's edit with `edit_level` left empty (`entities.apply_curation`), and an
abbreviation expanded from a paper (`abbreviations.expansions`). All three now call the new
`taxa_lexicon.level_from_name`, the single rule for how precise a written name can be:
species (binomial, or a named virus such as *Awat tick nairovirus*), complex (group, complex, sensu lato, s.l.),
genus (one capitalised word, or "spp." / "sp."), family (-idae, -inae, Acari, Ixodida), unspecified ("ticks",
"RNA virus", "Coxiella-like endosymbiont", "deer ticks").
`fulltext_occurrence.level_audit(d, fix=True)` lowers any record whose level is finer than its name supports, marks
it `name_method = ...:level_lowered`, and writes `level_audit.csv`; cell 9b of notebook 13 runs it and prints the
count and the tick records by level. Species-level counts must be read after this step.
Vernacular rules that do pick a species from a common name and the study country ("deer ticks" in the USA ->
*Ixodes scapularis*) are kept, but they carry `method = vernacular_context` and should be excluded from, or counted
apart in, any species-level analysis.

## 2026-12-17 (aw) · The level audit on the full run: 4,839 records corrected, one rule fixed

First run of `level_audit` on the 91,036 occurrence records: 4,839 corrected (5.3 %). The largest groups:
*Rhipicephalus sanguineus* s.l. called a species 3,059 times (now complex — the exact case the tick-taxonomy review
raised), ~890 records written only as "ticks" / "tick" / "Blue ticks" (genus -> unspecified), 93 written "Ixodidae"
or "Ixodid ticks" (genus -> family), and ~320 where a bare genus (Ixodes, Amblyomma, Rhipicephalus, Haemaphysalis,
Hyalomma, Dermacentor, Ornithodoros, Bothriocroton) carried a species or complex level. Tick records by level after
the fix: species 80,183, genus 6,972, complex 5,129, family 23, unspecified 1.
Bug the audit itself revealed and fixed: the family test matched "-inae" / "-idae" anywhere in the name, so
*Amblyomma argentinae* (22 records), *Ixodes martinae* and other species whose epithet ends that way were lowered to
family. The test now applies to the first word only. Those records return to species on the next run.

## 2026-12-21 (ax) · A code belongs to its paper: curated names can be scoped, and your answer outranks the machine

Second filled review sheet (94 rows, all answered) showed the risk the reviewer raised: the same short code means
different things in different papers. In this corpus, "AT" is *Amblyomma testudinarium* in a Japanese tick-bite survey
(W3013403935) and an AT-type *Rickettsia* genotype in a Japanese rickettsia paper (W1986630978); "BAL" is
*Balantidium* in one livestock survey and bronchoalveolar lavage everywhere else; "AMP", "STR", "TR", "SP1", "CA4",
"myc1", "G021", "XYHT19", "H39" are codes, not names. A global term -> name mapping would have tagged the wrong
organism in other papers.
- `ADDITION_COLS` gains `papers`. An entry with papers set applies only in those papers (`Resolver.for_paper`,
  `_in_scope`), and `entities.apply_curation` sets it automatically when `taxa_lexicon.needs_paper_scope(term)` says
  the term is a code. `taxa_lexicon.unscoped_codes` lists codes still applied everywhere; notebook 13 prints it.
- Three bugs the sheet exposed:
  (1) a decision the model had pre-filled (`ignore`, "group word") blocked the reviewer's own answer, so "H. spp." ->
      Haemaphysalis, "R. spp." -> Rhipicephalus and LST -> *Amblyomma americanum* were all discarded. A `decided_by`
      column now records who decided, and an answer in `ok` replaces a machine decision but never the reviewer's own.
  (2) `ok = y` on a row with no proposal did nothing and said nothing; it now says so.
  (3) `ok = y` accepted proposals that were wrong: "Caproleus caproleus" (roe deer, *Capreolus capreolus*) was kept as
      a misspelling after the model proposed a mite, "(E.) vespertilionis" (= *Ixodes vespertilionis*, subgenus
      *Eschatocephalus*) had been proposed as the plant *Christia vespertilionis*, and "Vero cells" was about to enter
      the atlas as a host. `not_a_taxon` now refuses cell lines, measured variables ("tick count") and local names.
- A pasted legend ("AMP: Amphistome, MON: Moniezia, ...") is parsed so each row takes its own code's name
  (`legend_names`), and a disease typed as an answer is translated to its pathogen with a note
  (`DISEASE_TO_PATHOGEN`: ECF -> *Theileria parva*, NSD -> Nairobi sheep disease virus, HFRS -> *Orthohantavirus*,
  ITBB -> *Borrelia burgdorferi* s.l., heartworm -> *Dirofilaria immitis*).
- 77 of the 94 rows were finalized from the answers plus the papers' own titles (45 of them scoped to their papers)
  and added to `data/lexicon/curated_additions.csv` (173 -> 250 rows). Left for the reviewer: "Rsa" (answered "South
  Africa" in a protein paper), "H. niveus" (answered *Helianthus niveus*, a sunflower, in a CCHFV / *Hyalomma*
  paper), "H. deuterium" (parsing noise), five local tick names from N'Djamena, and "клещевой энцефалит?" where the
  pasted quote came from another paper.

## 2026-12-21 (ay) · Rerun after scoping: 6 names left, and 381 old codes still global

Cell 8 rerun on the full corpus: the review sheet is down to **6 open rows** (from 641 at the first full run, then 94),
72 rows added to the local curated file (9,588 names in total), 11 settled from the papers' own definitions and 21 from
the reviewed lexicon. Names unknown to any list: 68 of 94,885 organism records.
It also showed what scoping does not reach: **381 codes curated in the earlier rounds are still applied to every
paper** (ATNV, BLTV1, YBRTV4, YCNV, ALT, RNAV, GST, IRS3...), because they were written before the `papers` column
existed. New in `abbreviations.scope_codes`: a code is tied to the papers it occurs in when that is at most three
papers (its meaning was read there and it cannot apply anywhere else); a code used in more papers is left alone and
listed in `codes_to_scope.csv`, because the meaning was verified in one paper only and the others may differ -- the
"AT" case (a tick species in one paper, a Rickettsia genotype in another) is exactly that. Notebook 13 cell 8 runs it
and reports both counts.
Occurrence records after the level audit: 91,037 records from 6,869 papers, species 80,206, genus 6,972, complex
5,129, family 1, unspecified 1; 1,089 set aside as unidentified and 1,353 as not ticks. Names still without a taxon
are down to 7 (from 622 at the first run): "R. sanguineus group" 52 records, *C. felis orientis* 8, and five others.

## 2026-12-21 (az) · Sentences were being stored as organism names; how other languages are handled

The reviewer reported that text which is not an organism was being kept as an organism name. True, and the review
sheet shows how it happened: `typed_name` accepted anything that looked like words, so a phrase copied from the paper
became the name. In the last pass that wrote, among others, "Phylogeny of the Ixodes scapularis-associated nematode
(ISN)", "At least 3 strains of Coxiella were found prevalent in the investigated area..." (XYHT19), "Babesia SP1 18S
ribosomal RNA gene", "hemoplasmas (myc1)", "B. burgdorferi strain CA4", "Dermacentor taiwanensis Sugimoto (DT)".
New `entities.clean_typed_name` takes the name out of the phrase and refuses the rest:
- removes a describing authority (*Ixodes ricinus* Linnaeus 1758, *Haemaphysalis hystricis* Supino), a trailing code
  in brackets, a strain / isolate / genotype tail, and sequence words (18S ribosomal RNA gene);
- keeps what is part of a name: "sensu lato", "s.l.", "subsp.", "var.";
- refuses a sentence or a title (verbs, "including", ";", a percentage, a new sentence, over 90 characters or more
  than six words) and a vernacular group word ("hemoplasmas" -> asks for *Mycoplasma*).
`entities.name_audit` / `fix_names` apply the same test to names already curated: a name that can be cleaned is
cleaned, a name that is a sentence is set to facet `ignore` with the reason, so it stops being assigned. Notebook 13
cell 8 runs it over the local curated file and writes `curated_name_audit.csv`.
**Languages**: handled as designed, and the design is right. The paper's own wording stays the lookup term and the
scientific name is the value, so "возбудителю ГЛПС" -> *Orthohantavirus*, "クリミア-コンゴ出血熱の病因剤" ->
Crimean-Congo hemorrhagic fever virus, "клещевой вирусный энцефалит" -> tick-borne encephalitis virus. No non-Latin
string is stored as a name. The limit is that matching is literal, so each inflected Russian form needs its own entry
(the file already holds several of the same phrase); the model supplies new ones as they appear.

## 2026-12-21 (ba) · The name cleaner was too blunt: report, do not rewrite

The first run of `fix_names` over the 9,588 curated names changed 162 entries, and most of those changes were wrong.
Two faults:
- The "group word" rule, written for "hemoplasmas", refused every informal taxon the tick literature actually uses:
  *Coxiella*-like endosymbiont (and CLE / CLB / CLS variants), *Rickettsia*-like symbiont, *Anaplasma*-like bacteria,
  *Chlamydia*-like organisms, spirochetes, haemoplasmas -- 84 entries set aside although they are the only name those
  papers give. They are now kept exactly as written; `level_from_name` already calls them `unspecified`, which is the
  honest statement: a real mention, not a species.
- The tail-stripping rules cut real names: "Nipah and Hendra viruses" -> "Nipah and", "University of Helsinki virus"
  -> "University of", "novel RNA viruses" -> "novel", "Ecotype 1" -> "Ecotype", "CRESS DNA viruses" -> "CRESS".
  Sequence-record stripping is now limited to a real tail ("18S ribosomal RNA gene", "complete genome"); the
  author-stripping never runs inside a name containing virus / phage / viroid, and never over a function word; the
  blanket code-tail rule is gone.
`fix_names` no longer applies anything by default: notebook 13 reports `curated_name_audit.csv` and changes nothing.
A curated name is somebody's reading of a paper and is not rewritten without being read. `repair_curated_names.csv`
restores the 162 entries (134 exactly as they were, 26 with only a bracketed abbreviation dropped, 2 real sentences
set aside: the ISN paper title and the XYHT19 sentence), each with the level its wording supports.
Also still open: `scope_codes` matched no papers for any of the 382 unscoped codes ("not in this corpus any more"),
so the term keys in the additions file do not line up with the layer items it looks them up by. To fix before the
scoping of old codes can work.

## 2026-12-21 (bb) · Why no code could be scoped, and how spelling variants are judged

`scope_codes` reported 0 papers for all 382 unscoped codes. The cause was not the corpus and not the abstract-vs-
full-text difference: it was the index it searched. `papers_of` reads the curation layer rows, and those rows are
written only for names that still need a decision -- a name the resolver already knows carries no "not in lexicon"
note and gets no row. So every code already in the lexicon was, by construction, absent from the list it was being
looked up in. `papers_written(records)` indexes every `as_written` / `name` / `en` in the records themselves, across
ticks, pathogens, other organisms and hosts, so a curated code is found in the papers that use it. Notebook 13 passes
that index.

`name_normalize` groups curated names that look like one organism written several ways. The key folds case, accents,
plurals and ae/oe ("haemoplasma" / "hemoplasmas"), and a second pass joins keys one edit apart, which catches plain
typos ("Caproelus" / "Capreolus"). Each cluster is then typed:
- `surface` -- the members differ only by case, plural or a bracketed abbreviation. Merging loses nothing.
- `numbered` -- they differ by a number, a roman numeral or a short code: "Ecotype 1" / "Ecotype 2", "genomic group I"
  / "II", "Qinghai Lake virus 1" / "2", "hemoplasma genotype (myc1)" / "(myc2)", "T. spp. MK" / "TO3". These are never
  merged and are marked paper-specific, **even when the model answers that they are the same organism** -- the answer
  is overridden in `judge` and the model's words kept in `why` marked `[held back]`. That number is the paper's own
  labelling, so merging would assert that two things are one, and carrying it across papers would assert that two
  papers mean the same by "variant 1".
- `mixed` -- a real judgement call ("Borrelia burgdorferi" / "B. burgdorferi sensu lato"), sent to the model with the
  titles of the papers each name was read in.
The model proposes `canonical`, `accepted_name` and `level` and may answer "unsure"; NCBI / GBIF / ICTV confirm what
they can afterwards; the curator answers in `accept` / `keep_name`, and what they type always wins. The module never
writes a name into the lexicon -- the same rule the cleaner now follows.

## 2026-12-21 (bc) · The 162 repaired names merged into the shared lexicon

`curated_additions.csv` 250 -> 392 rows. Of the 162 repaired names, 7 were already in the repo with a resolution
reviewed earlier and better than the raw phrase (term `myc1` resolves to *Mycoplasma*, not "hemoplasmas (myc1)"):
those rows were left untouched. 142 were appended as written, 84 of them at level `unspecified` -- the informal taxa
("Coxiella-like endosymbiont", "hemoplasmas", "spirochetes") that the cleaner had discarded, now kept as the papers
write them with a level that does not claim a species.

13 were held back into `codes_awaiting_scope.csv`: `EU1 GGI GGII "genotype II" LDB "phylotype G021" "variant 1"
"variant 2" EHt224 TRV1 XYHT29 ISN XYHT19`. Each needs a paper scope and has none, and a bare code in the shared
lexicon applies to every paper -- the false assignment this project has been guarding against all along. With
`papers_written` fixed, `scope_codes` can now tie them to the papers they were read in, and they re-enter the lexicon
from there, scoped, or stay out.

## 2026-12-21 (bd) · Standard virus codes are global; the remaining 76 codes reviewed one by one

The first working scoping run tied 213 codes to their papers and left 169 open. 93 of those 169 were standard virus
abbreviations (POWV, LGTV, JMTV, ALSV, CCHFV, HIV...). Such a code is spelled from its own name in the ICTV style and
means the same in every paper, so scoping it would only stop it being recognised elsewhere. `standard_virus_code`
accepts a code when it ends in V, its name contains "virus", the first letters match, and the code's letters occur in
the name in order. "DTV" for Powassan virus (deer tick virus) does not spell its name and is still reviewed.
`needs_paper_scope` takes the name as a second argument for this. Its label-word rule also matched any word starting
with "sp", "type" or "group" ("spruce", "Spirosoma"); a separator or digit is now required ("sp. TO3", "group2").

The other 76 are listed in `codes_to_scope_reviewed.xlsx` with a proposed reading: 14 keep global (B31, WA-1, EU1, SCFT,
DTV...), 19 global once the stored name is fixed (the name was the code itself or a word: HSV-1 -> "virus", BVDV ->
"viral", CLE -> "CLE"; CLB was stored as *Coxiella burnetii* though it means Coxiella-LIKE bacteria), 42 stay scoped
(Bb, CNS, the 1-2 letter genus abbreviations, paper-numbered labels), 1 is a protein (GST). These are proposals with a
confidence column. The curator decides.

`name_normalize` changes: names that fold to nothing ("R.", "10", "novel", "Doe") formed one meaningless cluster of 11.
They are now left out of clustering and listed by `short_names`. The model's accepted names are checked against NCBI
then GBIF (`check_accepted`). In the first run it put "Chimay betaricinrhavirus" ahead of ICTV's binomial and dropped
an "i" from *Zaglossus bruijnii*, so an accepted name no authority confirms is marked and not used.
