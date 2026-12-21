"""
GTRA v1.1 · Taxon lexicon and mention resolver (ticks, tick-borne pathogens, hosts).

What it does, for each taxon mention in a title/abstract:
    as written  ->  resolved name (NCBI taxid), level, how it was resolved, other candidates

Levels   species | complex (s.l., species group, split taxa) | genus | family | unspecified ("ticks")
Methods  scientific | synonym | common_name | acronym | abbreviation | group_word |
         vernacular_context (resolved with the study country) | vernacular_ambiguous | rule (date/place)

Sources
  1. NCBI Taxonomy dump (scientific names, synonyms, common names, acronyms) for
     ticks (Ixodida), tick-borne pathogen groups and vertebrate hosts.   build_lexicon()
  2. CURATED below: group words and common names in several languages, ambiguous common
     names with country rules, and taxonomic splits that depend on year or place.

Nothing here infers a tick that the text does not name: a record that only says "ticks"
gets level "unspecified". Inferred vectors are a separate, flagged field (see entities).
"""
from __future__ import annotations

import re
import sys
import tarfile
from pathlib import Path

import pandas as pd

from . import screen_llm as G

TAXDUMP_URL = "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz"
LEXICON_VERSION = "2026-12-03a"      # bump when build rules change; the saved lexicon is rebuilt

ROOTS = {   # NCBI taxids checked on the 2026-11-30 dump
    "tick_taxa": [6935],                                           # Ixodida
    "pathogens": [138, 64895, 766, 5863, 1980415, 11050, 1980418, 137992, 35323, 10911,
                  776, 262, 773, 75741, 59195, 2132, 637, 278038, 6276],
    "hosts": [40674, 8782, 8504, 8459, 1294634, 8292],             # mammals, birds, reptiles, amphibians
    # other arthropods and biocontrol organisms (ticks inside Acari stay in tick_taxa: assigned first)
    "other_organisms": [6933, 7509, 85819, 7147, 30078, 70999, 6893, 6855, 5529, 5581, 45234, 291363, 150366,
                        34507, 37861, 7399, 7524, 7041, 7088, 30001, 6340, 6231, 6157],
}
OTHER_ANCHORS = [  # nearest ancestor wins -> kind
    (7157, "mosquito"), (7198, "sand_fly"), (41819, "biting_midge"), (7190, "black_fly"), (81710, "ked_louse_fly"),
    (7392, "tsetse_fly"), (7147, "other_fly"), (7509, "flea"), (85819, "louse"), (30078, "true_bug"),
    (70999, "true_bug"), (6893, "spider"), (6855, "scorpion"), (6933, "mite"), (7399, "bee_wasp_ant"), (7524, "other_insect"),
    (7041, "other_insect"), (7088, "other_insect"), (30001, "other_arthropod"), (6340, "free_living_worm"), (6231, "free_living_worm"), (6157, "free_living_worm"),
    # parasitic clades (nearest ancestor wins over the free-living default of Nematoda / Platyhelminthes)
    (6274, "helminth"), (6329, "helminth"), (3695485, "helminth"), (6246, "helminth"), (27829, "helminth"),
    (6315, "helminth"), (33278, "helminth"), (27838, "helminth"), (119093, "helminth"),
    (5529, "biocontrol_fungus"), (5581, "biocontrol_fungus"), (45234, "biocontrol_fungus"),
    (291363, "biocontrol_fungus"), (150366, "biocontrol_fungus"), (34507, "biocontrol_nematode"),
    (37861, "biocontrol_nematode")]
OTHER_KINDS = sorted({k for _, k in OTHER_ANCHORS})
HOST_ANCHORS = [  # nearest ancestor wins
    ("Homo", "humans"), ("Canis lupus familiaris", "dogs"), ("Felis catus", "cats"),
    ("Bos", "cattle"), ("Bubalus", "cattle"), ("Ovis", "small_ruminants"), ("Capra", "small_ruminants"),
    ("Equidae", "horses"), ("Sus", "pigs"), ("Camelidae", "camels"), ("Rodentia", "rodents"),
    ("Aves", "birds"), ("Lepidosauria", "reptiles"), ("Testudines", "reptiles"), ("Crocodylia", "reptiles"),
    ("Amphibia", "amphibians"), ("Mammalia", "wild_mammals")]
KEEP_CLASSES = {"scientific name", "synonym", "equivalent name", "genbank common name", "common name", "acronym"}
RANK_LEVEL = {"species": "species", "subspecies": "species", "varietas": "species", "forma": "species",
              "species group": "complex", "species subgroup": "complex",
              "genus": "genus", "subgenus": "genus",
              "tribe": "family", "subfamily": "family", "family": "family", "superfamily": "family",
              "suborder": "unspecified", "order": "unspecified"}
_JUNK = re.compile(r"\d|uncultured|unclassified|unidentified|endosymbiont|environmental|\bsp\.|\bspp\.|bacterium\b|"
                   r"\bclone\b|\bisolate\b|\bstrain\b|\bcf\.|\baff\.|\bnr\.|<|'", re.I)
HOST_WORDS = {"cattle", "cow", "cows", "bovine", "dog", "dogs", "cat", "cats", "goat", "goats", "sheep", "horse",
              "horses", "donkey", "donkeys", "pig", "pigs", "swine", "camel", "camels", "dromedary", "deer", "fox",
              "foxes", "hare", "hares", "rabbit", "rabbits", "rat", "rats", "mouse", "mice", "hedgehog",
              "hedgehogs", "boar", "buffalo", "human", "humans", "chicken", "chickens", "lizard", "lizards",
              "tortoise", "tortoises", "moose", "elk", "wolf", "jackal", "opossum", "raccoon", "squirrel",
              "squirrels", "chipmunk", "vole", "voles", "shrew", "shrews", "badger", "zebu", "yak", "llama",
              "alpaca", "ox"}
STOP_COMMON = {"turkey", "guinea", "jersey", "java", "chad", "niger", "georgia", "seal", "crane", "swift", "kite",
               "jay", "rail", "robin", "martin", "mole", "ticks", "tick", "bobwhite", "ruff", "dunlin", "knot"}

# ----------------------------------------------------------------------------------------- curated
# term (regex, case-insensitive) | facet | level | resolves to (NCBI name or label) | candidates | country rule
CURATED = [
    # group words -> unspecified / family
    (r"ticks?|zecken?|carrapatos?|garrapatas?|tiques?|kleszcz[ea]?|kleszczy|teek|zecche|zecca|"
     r"клещ[а-я]*|кліщ\w*|kene|keneler|ακάρε?ι|кърлеж[а-я]*|kliešt\w*|klíšť\w*|klisť\w*|klist\w*|kullancs\w*|fästing\w*|flått\w*",
     "tick_taxa", "unspecified", "Ixodida", "", ""),
    (r"マダニ|蜱虫?|硬蜱|참진드기|진드기류", "tick_taxa", "unspecified", "Ixodida", "", ""),
    (r"hard ticks?|ixodid(?:s|ae|ea|eans?)?(?: ticks?)?|ixodic ticks?|(?:hematophagous |haematophagous )ixodidae|"
     r"иксодов\w* клещ\w*|schildzecken|carrapatos duros|garrapatas duras|tiques dures|zecche dure",
     "tick_taxa", "family", "Ixodidae", "", ""),
    (r"soft ticks?|argasid(?:s|ae|ea|eans?)?(?: ticks?)?|аргасов\w* клещ\w*|lederzecken|carrapatos moles|"
     r"garrapatas blandas|tiques molles|zecche molli",
     "tick_taxa", "family", "Argasidae", "", ""),
    # common names, unambiguous
    (r"brown dog ticks?|kennel ticks?|carrapato[- ]vermelho[- ]do[- ]c[ãa]o|garrapata (café|marr[oó]n) del perro|"
     r"braune hundezecken?|tiques? brunes? du chien", "tick_taxa", "complex", "Rhipicephalus sanguineus s.l.", "", ""),
    (r"american dog ticks?", "tick_taxa", "species", "Dermacentor variabilis", "", ""),
    (r"rocky mountain wood ticks?", "tick_taxa", "species", "Dermacentor andersoni", "", ""),
    (r"(western )?black-?legged ticks?", "tick_taxa", "species", "Ixodes scapularis", "",
     "western=Ixodes pacificus"),
    (r"lone star ticks?", "tick_taxa", "species", "Amblyomma americanum", "", ""),
    (r"gulf coast ticks?", "tick_taxa", "species", "Amblyomma maculatum", "", ""),
    (r"(winter|moose) ticks?", "tick_taxa", "species", "Dermacentor albipictus", "", ""),
    (r"(asian )?long-?horned ticks?|bush ticks?", "tick_taxa", "species", "Haemaphysalis longicornis", "", ""),
    (r"castor[- ]bean ticks?|gemeiner holzbock|holzbock", "tick_taxa", "species", "Ixodes ricinus", "", ""),
    (r"taiga ticks?", "tick_taxa", "species", "Ixodes persulcatus", "", ""),
    (r"ornate (cow|dog) ticks?|meadow ticks?|auwaldzecken?|marsh ticks?", "tick_taxa", "species", "Dermacentor reticulatus", "", ""),
    (r"brown ear ticks?", "tick_taxa", "species", "Rhipicephalus appendiculatus", "", ""),
    (r"tropical bont ticks?", "tick_taxa", "species", "Amblyomma variegatum", "", ""),
    (r"south african bont ticks?", "tick_taxa", "species", "Amblyomma hebraeum", "", ""),
    (r"bont ticks?", "tick_taxa", "genus", "Amblyomma", "Amblyomma variegatum;Amblyomma hebraeum", ""),
    (r"bont-?legged ticks?", "tick_taxa", "genus", "Hyalomma", "", ""),
    (r"red-?legged ticks?", "tick_taxa", "species", "Rhipicephalus evertsi", "", ""),
    (r"blue ticks?", "tick_taxa", "species", "Rhipicephalus decoloratus", "", ""),
    (r"(asiatic blue|southern cattle|tropical cattle) ticks?|carrapato[- ]do[- ]boi|garrapata (com[uú]n )?del ganado",
     "tick_taxa", "species", "Rhipicephalus microplus", "", ""),
    (r"camel ticks?", "tick_taxa", "species", "Hyalomma dromedarii", "", ""),
    (r"(fowl|poultry|chicken) ticks?", "tick_taxa", "species", "Argas persicus", "", ""),
    (r"pigeon ticks?", "tick_taxa", "species", "Argas reflexus", "", ""),
    (r"spinose ear ticks?", "tick_taxa", "species", "Otobius megnini", "", ""),
    (r"relapsing fever ticks?|tampans?", "tick_taxa", "genus", "Ornithodoros", "", ""),
    (r"carrapato[- ]estrela", "tick_taxa", "complex", "Amblyomma cajennense complex", "Amblyomma sculptum", ""),
    # common names, ambiguous -> resolved with the study country, otherwise kept ambiguous
    (r"dog ticks?|tiques? du chien|hundezecken?|garrapatas? del perro|carrapatos? de c[ãa]es",
     "tick_taxa", "unspecified", "", "Rhipicephalus sanguineus s.l.;Dermacentor variabilis;Haemaphysalis elliptica;Ixodes canisuga",
     "USA,CAN=Dermacentor variabilis;ZAF=Haemaphysalis elliptica;*=Rhipicephalus sanguineus s.l."),
    (r"deer ticks?", "tick_taxa", "unspecified", "", "Ixodes scapularis;Ixodes ricinus",
     "USA,CAN=Ixodes scapularis"),
    (r"cattle ticks?|cow ticks?", "tick_taxa", "unspecified", "", "Rhipicephalus microplus;Rhipicephalus annulatus;Rhipicephalus australis",
     "AUS,NCL=Rhipicephalus australis;BRA,ARG,URY,PRY,COL,MEX,IND,CHN,THA,VNM,PHL,IDN,MYS,ZAF,MOZ,TZA,KEN,UGA,BEN,CIV,CMR,MDG=Rhipicephalus microplus"),
    (r"sheep ticks?", "tick_taxa", "unspecified", "", "Ixodes ricinus;Melophagus ovinus",
     "GBR,IRL=Ixodes ricinus"),
    (r"paralysis ticks?", "tick_taxa", "unspecified", "", "Ixodes holocyclus;Dermacentor andersoni;Dermacentor variabilis",
     "AUS=Ixodes holocyclus;USA,CAN=Dermacentor andersoni"),
    (r"wood ticks?", "tick_taxa", "unspecified", "", "Dermacentor variabilis;Dermacentor andersoni;Ixodes ricinus",
     "USA,CAN=Dermacentor variabilis"),
    # other arthropods: group words in several languages ("kind:" = no single taxon, only the kind)
    (r"mites?|acariens?|milben?|ácaros?|acari mites|acarids?|roztoč\w*|roztoc\w*", "other_organisms", "unspecified", "kind:mite", "", ""),
    (r"chiggers?|trombiculids?|harvest mites?", "other_organisms", "unspecified", "kind:mite", "", ""),
    (r"fleas?|puces?|flöhe|pulgas?|pulci|blech\w*|blch\w*", "other_organisms", "unspecified", "kind:flea", "", ""),
    (r"lice|louse|poux|läuse|piojos?|piolhos?|pidocchi", "other_organisms", "unspecified", "kind:louse", "", ""),
    (r"mosquito(e)?s?|moustiques?|stechmücken|zanzare|pernilongos?|komár\w*|komar\w*", "other_organisms", "unspecified", "kind:mosquito", "", ""),
    (r"sand ?fl(y|ies)|phlebotomines?|phlébotomes?|flebotom[ií]neos?", "other_organisms", "unspecified", "kind:sand_fly", "", ""),
    (r"(biting )?midges?|culicoides", "other_organisms", "unspecified", "kind:biting_midge", "", ""),
    (r"black ?fl(y|ies)|simuliids?", "other_organisms", "unspecified", "kind:black_fly", "", ""),
    (r"tsetse( fl(y|ies))?", "other_organisms", "unspecified", "kind:tsetse_fly", "", ""),
    (r"keds?|louse ?fl(y|ies)|hippoboscids?", "other_organisms", "unspecified", "kind:ked_louse_fly", "", ""),
    (r"(stable|house|blow|bot|horn) ?fl(y|ies)|flies|mouches|fliegen|moscas|mouch\w*", "other_organisms", "unspecified", "kind:other_fly", "", ""),
    (r"bed ?bugs?|kissing bugs?|triatomines?|barbeiros?|vinchucas?", "other_organisms", "unspecified", "kind:true_bug", "", ""),
    (r"spiders?|araignées?|aranhas?|arañas?|pavouci|pavouk\w*", "other_organisms", "unspecified", "kind:spider", "", ""),
    (r"wasps?|hornets?|bees?|honey ?bees?|bumble ?bees?|ants?|hymenopter\w*|guêpes?|frelons?|abeilles?|fourmis|"
     r"wespen?|hornissen?|bienen?|ameisen?|vespas?|abelhas?|formigas?|avispas?|abejas?|hormigas?|"
     r"vosy|sršn\w*|srsn\w*|včel\w*|vcel\w*|mravenc\w*", "other_organisms", "unspecified", "kind:bee_wasp_ant", "", ""),
    (r"springtails?|collembolans?|collembola|chvostoskok\w*", "other_organisms", "unspecified", "kind:other_arthropod", "", ""),
    (r"aphids?|beetles?|moths?|butterfl(y|ies)|cockroach(es)?|grasshoppers?|"
     r"pucerons?|coléoptères?|blattes?|blattodea|mšic\w*|brouc\w*", "other_organisms", "unspecified", "kind:other_insect", "", ""),
    (r"earthworms?|worms?|annelids?|planarians?|free-living nematodes?|lombrics?|regenwürmer|minhocas?|lombrices?|žížal\w*|zizal\w*|červ\w*",
     "other_organisms", "unspecified", "kind:free_living_worm", "", ""),
    (r"helminths?|helminthes|nematodes?|roundworms?|tapeworms?|flukes?|filari(ae|al worms?)|cestodes?|trematodes?",
     "other_organisms", "unspecified", "kind:helminth", "", ""),
    (r"horse ?fl(y|ies)|tabanids?|ovád\w*|ovad\w*|bremsen?|taons?|mutucas?|tábanos?", "other_organisms", "unspecified",
     "kind:other_fly", "", ""),
    (r"scorpions?|escorpi[oõ]n?es?|skorpione?", "other_organisms", "unspecified", "kind:scorpion", "", ""),
    (r"entomopathogenic (fungi|fungus)|fungos entomopatogênicos|hongos entomopatógenos", "other_organisms", "unspecified", "kind:biocontrol_fungus", "", ""),
    (r"entomopathogenic nematodes?", "other_organisms", "unspecified", "kind:biocontrol_nematode", "", ""),
    # pathogens: group words and old names NCBI lacks
    (r"piroplasms?|piroplasmids?", "pathogens", "unspecified", "Piroplasmida", "", ""),
    (r"(spotted fever group |sfg )?rickettsiae|rickettsial agents?", "pathogens", "genus", "Rickettsia", "", ""),
    (r"anaplasmataceae", "pathogens", "family", "Anaplasmataceae", "", ""),
    (r"tick-borne pathogens?|tbps?|tick-borne agents?|tick-borne microorganisms?", "pathogens", "unspecified", "", "", ""),
    (r"borrelia burgdorferi (sensu lato|s\.\s?l\.)|lyme (disease )?borreliae|lyme borrelia|borrelia burgdorferi complex",
     "pathogens", "complex", "Borrelia burgdorferi s.l.", "", ""),
    (r"borrelia burgdorferi( sensu stricto| s\.\s?s\.)?", "pathogens", "species", "Borrelia burgdorferi", "", ""),
    (r"hge agent|human granulocytic ehrlichiosis agent|ehrlichia equi|ehrlichia phagocytophila",
     "pathogens", "species", "Anaplasma phagocytophilum", "", ""),
    (r"cowdria ruminantium", "pathogens", "species", "Ehrlichia ruminantium", "", ""),
    (r"african swine fever virus|asfv", "pathogens", "species", "African swine fever virus", "", ""),
]
_CJK = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")
_CUR = [(re.compile(t if _CJK.search(t) else rf"(?<![\w-])(?:{t})(?![\w-])", re.I), f, lev, to, cand, rule)
        for t, f, lev, to, cand, rule in CURATED]      # CJK has no word boundaries: match anywhere

# taxonomic rules that depend on year, place or wording: (accepted name, condition, new name, level, note)
RULES = [
    ("Rhipicephalus sanguineus", lambda txt, yr, cc: not re.search(r"sensu stricto|\bs\.\s?s\.", txt, re.I),
     "Rhipicephalus sanguineus s.l.", "complex", "s.l. unless the text says sensu stricto (R. linnaei split 2020)"),
    ("Amblyomma cajennense", lambda txt, yr, cc: (yr or 9999) < 2015 or re.search(r"sensu lato|\bs\.\s?l\.|complex", txt, re.I),
     "Amblyomma cajennense complex", "complex", "split in 2014 into A. cajennense s.s., A. sculptum, A. mixtum and others"),
    ("Rhipicephalus microplus", lambda txt, yr, cc: bool({"AUS", "NCL"} & set(cc or [])),
     "Rhipicephalus australis", "species", "Australian R. microplus is R. australis (reinstated 2012)"),
    ("Borrelia burgdorferi", lambda txt, yr, cc: bool(re.search(r"sensu lato|\bs\.\s?l\.", txt, re.I)),
     "Borrelia burgdorferi s.l.", "complex", "Lyme borreliae as a group"),
]


# ----------------------------------------------------------------------------------------- build
def _tokens(s: str) -> list[str]:
    return re.findall(r"[^\W_](?:[\w'’-]*[^\W_])?", s)


def _key(s: str) -> str:
    return " ".join(t.lower() for t in _tokens(s))


def download_taxdump(dest: str | Path) -> Path:
    import urllib.request
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    tgz = dest / "taxdump.tar.gz"
    if not (dest / "names.dmp").exists():
        print("downloading NCBI taxdump (~80 MB)", file=sys.stderr)
        urllib.request.urlretrieve(TAXDUMP_URL, tgz)
        with tarfile.open(tgz) as t:
            for m in ("names.dmp", "nodes.dmp"):
                t.extract(m, dest)
    return dest


def build_lexicon(dump_dir: str | Path, out: str | Path | None = None) -> pd.DataFrame:
    """One row per (name, taxid): key, name, taxid, facet, name_class, rank, level, accepted, host_group."""
    d = Path(dump_dir)
    nodes = pd.read_csv(d / "nodes.dmp", sep="\t", header=None, usecols=[0, 2, 4], names=["taxid", "parent", "rank"],
                        dtype={0: "int32", 2: "int32", 4: str}, quoting=3, keep_default_na=False)
    names = pd.read_csv(d / "names.dmp", sep="\t", header=None, usecols=[0, 2, 6], names=["taxid", "name", "cls"],
                        dtype={0: "int32", 2: str, 6: str}, quoting=3, keep_default_na=False)
    parent = dict(zip(nodes["taxid"], nodes["parent"]))
    rank = dict(zip(nodes["taxid"], nodes["rank"]))
    children = nodes.groupby("parent")["taxid"].apply(list).to_dict()
    sci = names[names["cls"] == "scientific name"].drop_duplicates("taxid").set_index("taxid")["name"].to_dict()

    facet_of = {}
    for facet, roots in ROOTS.items():
        stack = list(roots)
        while stack:
            t = stack.pop()
            if t in facet_of:
                continue
            facet_of[t] = facet
            stack.extend(children.get(t, []))
    anchors = {}
    for n, grp in HOST_ANCHORS:
        for t in names.loc[(names["name"] == n) & (names["cls"] == "scientific name"), "taxid"]:
            if facet_of.get(t) == "hosts":
                anchors[t] = grp

    def host_group(t):
        while t in parent and t != 1:
            if t in anchors:
                return anchors[t]
            t = parent[t]
        return ""

    n = names[names["taxid"].isin(facet_of.keys()) & names["cls"].isin(KEEP_CLASSES)].copy()
    n["rank"] = n["taxid"].map(rank)
    n["facet"] = n["taxid"].map(facet_of)
    # named viruses sit as "no rank" under their species (Tick-borne encephalitis virus -> Orthoflavivirus encephalitidis)
    virus_name = n["rank"].eq("no rank") & n["facet"].eq("pathogens") & \
        n["taxid"].map(lambda t: rank.get(parent.get(t)) == "species") & ~n["name"].str.contains(r"[()\[\]/]")
    n["level"] = n["rank"].map(RANK_LEVEL).where(~virus_name, "species")
    n = n[n["level"].notna()]
    n = n[~n["name"].str.contains(_JUNK)]
    n["accepted"] = n["taxid"].map(sci)
    n["key"] = n["name"].map(_key)
    common = n["cls"].isin(["common name", "genbank common name"])
    one = n["key"].str.count(" ").eq(0)
    n = n[~(common & one & n["facet"].eq("hosts") & ~n["key"].isin(HOST_WORDS))]     # single host words: whitelist only
    common = n["cls"].isin(["common name", "genbank common name"])
    n = n[~(common & n["key"].isin(STOP_COMMON))]
    n = n[~(n["cls"].eq("acronym") & ~n["name"].str.fullmatch(r"[A-Z][A-Za-z]{2,7}"))]
    oanch = dict(OTHER_ANCHORS)

    def other_kind(t):
        while t in parent and t != 1:
            if t in oanch:
                return oanch[t]
            t = parent[t]
        return ""

    n["host_group"] = [host_group(t) if f == "hosts" else (other_kind(t) if f == "other_organisms" else "")
                       for t, f in zip(n["taxid"], n["facet"])]
    n = n[~(n["facet"].eq("other_organisms") & n["key"].eq("acari"))]      # "Acari" usually means ticks here
    one_w = n["key"].str.count(" ").eq(0)
    bio = n["host_group"].str.startswith("biocontrol")
    n = n[~(n["facet"].eq("other_organisms") & one_w & ~bio &
            n["cls"].isin(["common name", "genbank common name"]))]
    n["genus"] = [_genus_of(t, parent, rank, sci) for t in n["taxid"]]
    # display: virus species keep their familiar "... virus" name (CCHFV -> Crimean-Congo hemorrhagic fever virus)
    vir = n[n["facet"].eq("pathogens") & n["name"].str.lower().str.endswith("virus") & ~n["cls"].eq("acronym")]
    vir = vir.sort_values("cls", key=lambda c: c.map({"scientific name": 0, "synonym": 1, "equivalent name": 2}).fillna(3))
    vdisp = vir.drop_duplicates("taxid").set_index("taxid")["name"]
    n["display"] = n["accepted"]
    is_vir = n["facet"].eq("pathogens") & n["taxid"].isin(vdisp.index) & ~n["accepted"].str.lower().str.endswith("virus")
    n.loc[is_vir, "display"] = n.loc[is_vir, "taxid"].map(vdisp)
    n["display"] = n["display"].str.replace(r"[\[\]]", "", regex=True)               # "[Borrelia] lusitaniae"
    # Lyme borreliae: NCBI uses Borreliella (2014 proposal, still debated); tick literature mostly writes Borrelia.
    # Display Borrelia, keep the NCBI taxid.
    n["display"] = n["display"].str.replace(r"^Borreliella\b", "Borrelia", regex=True)
    lowgrp = n["display"].str.match(r"^[a-z]") & n["genus"].ne("")                   # "spotted fever group"
    n.loc[lowgrp, "display"] = n.loc[lowgrp, "genus"] + " (" + n.loc[lowgrp, "display"] + ")"
    out_df = n[["key", "name", "taxid", "facet", "cls", "rank", "level", "accepted", "display", "genus", "host_group"]] \
        .drop_duplicates(["key", "taxid"]).reset_index(drop=True)
    print(out_df.groupby(["facet", "cls"]).size().unstack(fill_value=0).to_string(), file=sys.stderr)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(out, index=False)
    return out_df


def _genus_of(t, parent, rank, sci):
    while t in parent and t != 1:
        if rank.get(t) == "genus":
            return sci.get(t, "")
        t = parent[t]
    return ""


# ----------------------------------------------------------------------------------------- resolve
ADDITIONS_REPO = Path(__file__).resolve().parents[2] / "data" / "lexicon" / "curated_additions.csv"
# `name` = the name the literature uses (what the atlas shows); `accepted_name` = the name the authority (NCBI /
# GBIF / ICTV) uses today, when it differs. Both are kept: virus papers say "Dhori virus", ICTV says
# "Thogotovirus dhoriense", and a reader must be able to search either.
ADDITION_COLS = ["term", "facet", "name", "accepted_name", "level", "kind", "taxid", "papers", "note"]

# A short code means whatever the paper that defines it says it means: "AT" is Amblyomma testudinarium in one paper
# and an AT-type Rickettsia genotype in another; "BAL" is Balantidium here and bronchoalveolar lavage almost
# everywhere else; "AMP", "STR", "TR", "SP1", "CA4", "myc1", "G021" are codes, not names. Such an entry is kept
# with the papers it was read in (`papers`) and is applied in those papers only.
_CODE_RX = re.compile(r"^(?=.{1,6}$)(?:[A-Z][A-Za-z]?\d*|[A-Z]{2,6}\d*|[A-Za-z]{1,4}[-_]?\d+|\d+[A-Za-z]{1,3})$")
# a label word followed by a separator or a digit: "variant 1", "genotype II", "sp. TO3", "group2" --
# never a word that merely starts with one ("spruce", "Spirosoma", "groupers")
_CODEY = re.compile(r"(?i)^(?:strain|genotype|isolate|phylotype|clone|type|variant|group|sp)(?:[ ._-]{1,2}\w{0,8}|\d\w{0,7})$")


def standard_virus_code(term: str, name: str) -> bool:
    """True for a virus abbreviation in the ICTV style, spelled from its own name: POWV = POWassan Virus,
    CCHFV = Crimean-Congo Hemorrhagic Fever Virus, TcTV-1 = Tacheng Tick Virus 1. Such a code means the same in
    every paper, so it needs no paper scope. "DTV" for Powassan virus (deer tick virus) does not spell its name and
    stays for review."""
    t = re.sub(r"[-_]?\d+$", "", G.S(term).strip())
    n = G.S(name).lower()
    if len(t) < 2 or not t.upper().endswith("V") or "virus" not in n:
        return False
    letters, words = t[:-1].lower(), re.sub(r"[^a-z ]", " ", n).split()
    if not letters or not words or letters[0] != words[0][0]:
        return False
    it = iter("".join(words))
    return all(ch in it for ch in letters)              # the letters occur in order in the name


def needs_paper_scope(term: str, name: str = "") -> bool:
    """True when a term is a code or a label whose meaning belongs to one paper, not to the literature.
    Given the curated name, a standard virus abbreviation spelled from that name is not paper-specific."""
    t = G.S(term).strip().strip(".")
    if name and standard_virus_code(t, name):
        return False
    if not t or " " in t.strip():
        return bool(_CODEY.match(t))
    return bool(_CODE_RX.match(t)) or bool(_CODEY.match(t))


def load_additions(paths=None) -> pd.DataFrame:
    """Curated additions: the repo file plus any local files (e.g. on Drive). facet "ignore" = not a taxon."""
    frames = []
    for p in [ADDITIONS_REPO] + [Path(x) for x in (paths or [])]:
        if Path(p).exists():
            frames.append(pd.read_csv(p, dtype=str).fillna(""))
    if not frames:
        return pd.DataFrame(columns=ADDITION_COLS)
    a = pd.concat(frames).reindex(columns=ADDITION_COLS).fillna("")
    a = a[a["term"].str.strip().ne("")]
    return tidy_additions(a)          # tidy_additions decides between duplicates (reviewed rows win)


_MICROBE_KINDS = {"bacteria", "virus", "protozoa", "fungus"}
# words that say "some animals / some people", never one host: their group depends on each paper, so they are never
# stored as a global name (the paper's own host groups, from the LLM, already carry that information)
GENERIC_HOST_RX = re.compile(r"^(the |domestic |wild |farm |small |large |other )?(animals?|livestock|offspring|mammals?|"
                             r"mammalia|hosts?|wildlife|vertebrates?|people|persons?|patients?|humans?|pastoralists?|"
                             r"foresters?|farmers?|workers?|residents?|population|bovines?|canines?|equines?|felines?|"
                             r"ovines?|caprines?|ruminants?|reptilia|aves|birds?|rodents?|fowls?|poultry)$"
                             r"|^(indigenous|native|local|exotic|crossbred|cross-bred|purebred|hybrids?|imported|"
                             r"endemic|feral|stray|captive|domestic|wild|indigenous breeds?|local breeds?)$", re.I)
_PATHOGEN_GROUPS = {"tick_borne", "tick_symbiont", "tick_associated_virus", "other_microbe", "unknown"}


def unscoped_codes(add: pd.DataFrame) -> pd.DataFrame:
    """Curated codes that are still applied to every paper. A code means what its own paper says it means, so each
    of these is a chance of a wrong name in another paper: give it a `papers` scope or drop it."""
    if not len(add):
        return add
    d = add.fillna("")
    m = pd.Series([needs_paper_scope(t, n) for t, n in zip(d.term, d.get("name", ""))], index=d.index) & d.get("papers", pd.Series("", index=d.index)).eq("") & d.facet.ne("ignore")
    return d[m][[c for c in ("term", "facet", "name", "note") if c in d]]


def tidy_additions(a: pd.DataFrame) -> pd.DataFrame:
    """Policy fixes applied to every curated list when it is read (old decisions follow the current rules):
    - nothing is ignored any more when the same term is also filed as information (organism, molecule...), and old
      "ignore" decisions for group words / proteins (before 2026-12-02) are dropped -> they get a kind or move again;
    - microbes are never "other organisms" (-> pathogens); ticks carry no kind; a pathogen's kind is its group."""
    a = a.copy()
    t = a["term"].str.strip().str.lower()
    real = set(t[a["facet"].ne("ignore")])
    old_policy = a["facet"].eq("ignore") & a["note"].str.fullmatch(r"LLM: (?:group_word|protein_or_gene)")
    a = a[~(a["facet"].eq("ignore") & (t.isin(real) | old_policy))]
    # a tick family word ("ARGASIDEA", "ixodideans") is known by the curated patterns: no ignore / move for it
    fam = [rx for rx, f, lev, *_ in _CUR if f == "tick_taxa" and lev == "family"]
    t = a["term"].str.strip()
    fam_hit = t.map(lambda x: any(rx.fullmatch(x) for rx in fam))
    a = a[~(fam_hit & a["facet"].isin(["ignore", "stage", "molecule", "place"]))]
    kk = a["term"].map(_key)
    letters = kk.str.replace(" ", "", regex=False).str.len()
    a = a[~((letters <= 1) & ~kk.map(lambda x: bool(_CJK.search(x))))]          # "I", "R.", "H.": never a name
    kk = a["term"].map(_key)
    a = a[~(a["facet"].eq("ignore") & ~kk.str.contains(" ") & (kk.str.len() <= 4)
            & ~kk.map(lambda x: bool(_CJK.search(x))))]                           # "Rh.", "LST": too short to ignore
    a = a[~(a["facet"].eq("hosts") & a["term"].str.strip().str.match(GENERIC_HOST_RX))]   # "Animal" -> dogs: no
    mic = a["facet"].eq("other_organisms") & a["kind"].isin(_MICROBE_KINDS)
    a.loc[mic, ["facet", "kind"]] = ["pathogens", ""]
    a.loc[a["facet"].eq("tick_taxa"), "kind"] = ""
    pk = a["facet"].eq("pathogens") & ~a["kind"].isin(_PATHOGEN_GROUPS)
    a.loc[pk, "kind"] = ""
    # priority: a reviewed row (repo list) > a row with a kind > the rest; one row per term among organism lists
    a = a.assign(_k=a["kind"].ne("").astype(int) + 2 * a["note"].str.contains("reviewed", case=False).astype(int))
    a = a.sort_values("_k", kind="stable").drop_duplicates(["term", "facet"], keep="last")
    org = a["facet"].isin(["tick_taxa", "pathogens", "other_organisms", "hosts"])
    lo = a["term"].str.strip().str.lower()
    a = pd.concat([a[~org], a[org].assign(_t=lo[org]).drop_duplicates("_t", keep="last").drop(columns="_t")])
    # a reviewed row wins over any other decision for the same term (e.g. "lone star nymphs": tick, not stage)
    lo = a["term"].str.strip().str.lower()
    rev = set(lo[a["_k"] >= 2])
    a = a[~(lo.isin(rev) & a["_k"].lt(2))]
    return a.drop(columns="_k").reset_index(drop=True)


def _additions_as_lex(add: pd.DataFrame, lex: pd.DataFrame) -> pd.DataFrame:
    if add.empty:
        return lex.iloc[0:0]
    by_name = lex[lex["cls"] == "scientific name"].drop_duplicates("accepted").set_index("accepted")
    rows = []
    for r in add.itertuples():
        hit = by_name.loc[r.name] if r.name in by_name.index else None
        k = _key(r.term)
        short = (" " not in k and len(k) <= 4 and not _CJK.search(k)    # "Ir", "BDT", "Man": per-paper acronyms
                 or (r.level == "unspecified" and r.facet in ("pathogens", "hosts"))   # "RNA virus", "febrile patients"
                 or (r.facet == "hosts" and r.level == "breed" and hit is None))     # a breed/local name: LLM names only
        acc = G.S(getattr(r, "accepted_name", ""))
        rows.append({"key": k, "name": r.term, "accepted_name": acc, "papers": G.S(getattr(r, "papers", "")),
                     "taxid": int(r.taxid) if str(r.taxid).isdigit() else (int(hit["taxid"]) if hit is not None else None),
                     "facet": r.facet, "cls": "curated_short" if short else "curated",
                     "rank": r.level or (hit["rank"] if hit is not None else ""),
                     "level": r.level or (hit["level"] if hit is not None else "species"),
                     "accepted": r.name, "display": r.name,
                     "genus": (hit["genus"] if hit is not None else (r.name.split()[0] if r.name else "")),
                     "host_group": r.kind or (hit["host_group"] if hit is not None else "")})
    return pd.DataFrame(rows)


class Resolver:
    """resolve(title, abstract, year, countries) -> list of mention dicts."""

    def __init__(self, lex: pd.DataFrame, additions=None):
        add = additions if isinstance(additions, pd.DataFrame) else load_additions(additions)
        if len(add):
            lex = pd.concat([lex, _additions_as_lex(add, lex)], ignore_index=True)
        if "papers" not in lex.columns:
            lex["papers"] = ""
        lex["papers"] = lex["papers"].fillna("")
        self.paper = ""                        # set it per paper: entries scoped to other papers are then ignored
        self.lex = lex
        self.by_key: dict[str, list[dict]] = {}
        for r in lex.to_dict("records"):
            self.by_key.setdefault(r["key"], []).append(r)
        self.maxn = min(8, int(lex["key"].str.count(" ").max()) + 1)
        if "display" not in lex.columns:
            lex = lex.assign(display=lex["accepted"])
            self.lex = lex
        self.sci_by_name = {r["name"]: r for r in lex[lex["cls"] == "scientific name"].to_dict("records")}
        self.disp_by_name = {r["display"]: r for r in lex.to_dict("records")}
        sp = lex[(lex["level"] == "species") & lex["cls"].isin(["scientific name", "synonym"])]
        self.by_epithet: dict[str, list[dict]] = {}
        for r in sp.to_dict("records"):
            parts = r["name"].split()
            if len(parts) == 2 and parts[0][:1].isupper() and r["rank"] == "species":
                self.by_epithet.setdefault(parts[1].lower(), []).append(r)

    # -- helpers
    def _entry(self, name: str, facet: str) -> dict | None:
        base = re.sub(r"\s+(s\.l\.|complex)$", "", name)
        r = self.sci_by_name.get(base) or self.disp_by_name.get(base) or \
            self.sci_by_name.get(re.sub(r"^Borrelia\b", "Borreliella", base))
        if r is None:
            hits = [h for h in self.by_key.get(_key(base), []) if h["facet"] == facet and self._in_scope(h)]
            r = hits[0] if hits else None
        return r

    def _apply_rules(self, m: dict, txt: str, year, countries) -> dict:
        for acc, cond, new, lev, note in RULES:
            if m["name"] == acc and cond(txt, year, countries):
                m.update(name=new, level=lev, method=m["method"] + "+rule", note=note)
        return m

    def _mention(self, facet, written, start, entry=None, name="", level="", method="", cands="", note=""):
        e = dict(entry or {})
        if e and facet in ("tick_taxa", "pathogens") and not name:
            if e.get("rank") == "subspecies" and len(e["display"].split()) >= 3:
                e["display"] = " ".join(e["display"].split()[:2])
                note = note or "subspecies rolled up to species"
            elif e.get("rank") == "subgenus" and e.get("genus"):
                e["display"], e["level"] = e["genus"], "genus"
        shown = name or e.get("display", e.get("accepted", ""))
        # the authority's own name, when the atlas shows another one: NCBI's scientific name for a virus shown by its
        # familiar name (Hepatitis C virus / Hepacivirus hominis, CCHFV / Orthonairovirus haemorrhagiae), or the name
        # a reviewer's curated entry carries. Every variant in the papers already maps to one taxid.
        acc = G.S(e.get("accepted_name", "")) or (G.S(e.get("accepted")) if G.S(e.get("accepted")).lower()
                                                  != G.S(shown).lower() else "")
        return {"facet": facet, "as_written": written, "start": start, "name": shown,
                "accepted_name": acc,
                "taxid": int(e["taxid"]) if e.get("taxid") is not None and pd.notna(e.get("taxid")) else None, "rank": e.get("rank", ""),
                "level": level or e.get("level", ""), "method": method, "candidates": cands,
                "genus": e.get("genus", ""), "host_group": e.get("host_group", "") if facet == "hosts" else "",
                "kind": e.get("host_group", "") if facet in ("other_organisms", "pathogens") else "", "note": note}

    # -- main
    def for_paper(self, oa_id: str):
        """Entries curated for one paper apply only there. Call this at the start of each paper."""
        self.paper = G.S(oa_id)
        return self

    def _in_scope(self, e: dict) -> bool:
        ps = G.S(e.get("papers"))
        return (not ps) or (self.paper and self.paper in ps.split())

    def resolve_name(self, name: str, year=None, countries=None, paper: str | None = None) -> list[dict]:
        """Resolve ONE name given as an organism (by the LLM or a reviewer): a bare capitalised genus may match."""
        if paper is not None:
            self.paper = G.S(paper)
        return self.resolve(name, "", year, countries, standalone=True)

    def resolve(self, title: str, abstract: str = "", year=None, countries=None, standalone: bool = False,
                paper: str | None = None) -> list[dict]:
        if paper is not None:
            self.paper = G.S(paper)
        txt = f"{G.S(title)}. {G.S(abstract)}"
        out, taken = [], []

        def free(a, b):
            return all(b <= x or a >= y for x, y in taken)

        # 1) curated phrases, longest match first (so "deer ticks" beats "ticks"), incl. CJK
        found = [(m, facet, lev, to, cand, rule) for rx, facet, lev, to, cand, rule in _CUR for m in rx.finditer(txt)]
        found.sort(key=lambda x: (-(x[0].end() - x[0].start()), x[0].start()))
        for m, facet, lev, to, cand, rule in found:
            if not free(m.start(), m.end()):
                continue
            name, method, level = to, ("group_word" if lev in ("unspecified", "family") and not cand else "common_name"), lev
            if rule:
                pick = _rule_pick(rule, countries, m.group(0))
                if pick:
                    name, level, method = pick, "complex" if pick.endswith(("s.l.", "complex")) else "species", "vernacular_context"
                elif not to:
                    method = "vernacular_ambiguous"
            kind = ""
            if name.startswith("kind:"):
                kind, name = name[5:], ""
            e = self._entry(name, facet) if name else None
            mm = self._mention(facet, m.group(0), m.start(), e, name=name, level=level, method=method, cands=cand)
            if kind:
                mm["kind"] = kind
            if e is not None and name and not name.endswith(("s.l.", "complex")):
                mm["name"] = e["display"]
            out.append(mm)
            taken.append((m.start(), m.end()))
        # 2) NCBI names: longest n-gram first, scientific names need a capital genus
        toks = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[^\W_](?:[\w'’-]*[^\W_])?", txt)]
        i = 0
        while i < len(toks):
            hit = None
            for n in range(min(self.maxn, len(toks) - i), 0, -1):
                k = " ".join(t[0].lower() for t in toks[i:i + n])
                cands = self.by_key.get(k) or (self.by_key.get("borreliella" + k[8:]) if k.startswith("borrelia ") else None)
                if not cands:
                    continue
                a, b = toks[i][1], toks[i + n - 1][2]
                if not free(a, b):
                    continue
                written = txt[a:b]
                ok = [c for c in cands if not (c["cls"] in ("scientific name", "synonym", "equivalent name")
                                                and not c["name"].lower().endswith("virus")
                                                and not written[:1].isupper()
                                                and not (n >= 2 and c["facet"] != "hosts"))]
                ok = [c for c in ok if not (c["cls"] == "acronym" and written != c["name"])]
                # short curated terms come from one paper's own acronyms ("Ir", "BDT", "H."): only for a name given
                # alone (an LLM name), never matched in free text
                ok = [c for c in ok if not (c["cls"] == "curated_short" and not (standalone and len(toks) == n))]
                ok = [c for c in ok if self._in_scope(c)]      # an entry curated for one paper applies there only
                ok = [c for c in ok if not (c["facet"] in ("hosts", "other_organisms") and n == 1
                                            and not c["host_group"].startswith("biocontrol")
                                            and c["cls"] not in ("curated", "curated_short")
                                            and not (standalone and len(toks) == 1 and written[:1].isupper())
                                            and c["cls"] != "common name"
                                            and c["cls"] != "genbank common name"
                                            and (c["rank"] in ("genus", "subgenus") or written.isupper()))]
                if ok:
                    hit = (n, a, b, written, ok)
                    break
            if hit is None:
                i += 1
                continue
            n, a, b, written, ok = hit
            if any(c["facet"] == "ignore" for c in ok):
                if standalone:                 # a name you decided to ignore: reported, so it is not asked again
                    out.append(self._mention("ignore", written, a, None, method="ignore"))
                taken.append((a, b))
                i += n
                continue
            if ok[0]["facet"] == "hosts" and re.match(
                    r"\s*(and (animal|human|veterinary) )?(pathogens?|health|medicine|diseases?|activit\w*|impacts?|factors|"
                    r"influences?|interventions?|populations? growth|societ\w*|risk)\b", txt[b:b + 40], re.I) \
                    and written.lower() in ("human", "humans", "animal", "animals", "veterinary"):
                i += n
                continue                       # "human pathogens", "human health": not a host studied
            ok.sort(key=lambda c: (not c["cls"].startswith("curated"), c["cls"] != "scientific name", c["facet"] != "tick_taxa"))
            e = ok[0]
            method = {"scientific name": "scientific", "synonym": "synonym", "equivalent name": "synonym",
                      "acronym": "acronym"}.get(e["cls"], "common_name")
            others = sorted({c["display"] for c in ok if c["taxid"] != e["taxid"]})
            out.append(self._mention(e["facet"], written, a, e, method=method, cands=";".join(others)))
            taken.append((a, b))
            i += n
        # 3) abbreviations "I. ricinus", prefer genera named in full in this record
        named = {m["genus"] or m["name"].split()[0] for m in out if m["name"]}
        for m in re.finditer(r"(?<![\w.])([A-Z][a-z]{0,2})\.\s?(?:\([A-Z][a-z]{0,3}\.?\)\s?)?([a-z][a-z-]{2,})\b", txt):
            if not free(m.start(), m.end()):
                continue
            c = [x for x in self.by_epithet.get(m.group(2), []) if x["name"].startswith(m.group(1))]
            pref = [x for x in c if x["name"].split()[0] in named]
            # tick corpus: prefer ticks, then pathogens, then hosts, when the genus is not named in full
            c = pref or c
            c = next((g for g in ([x for x in c if x["facet"] == f] for f in ("tick_taxa", "pathogens", "hosts")) if g), c)
            taxa = {x["taxid"] for x in c}
            if len(taxa) == 1:
                out.append(self._mention(c[0]["facet"], m.group(0), m.start(), c[0], method="abbreviation"))
            elif len(taxa) > 1:
                out.append(self._mention(c[0]["facet"], m.group(0), m.start(), None, name="", level="genus",
                                         method="abbreviation_ambiguous",
                                         cands=";".join(sorted({x["accepted"] for x in c}))))
            taken.append((m.start(), m.end()))
        for m in out:
            self._apply_rules(m, txt, year, countries)
            w0 = re.split(r"[\s.]", m["as_written"].strip())[0]
            if m["facet"] == "tick_taxa" and m["name"].startswith(("Alectorobius ", "Pavlovskyella ", "Subparmatus ")) \
                    and (w0 == "Ornithodoros" or w0 == "O"):
                m["note"] = f"NCBI files it as {m['name']}; kept as Ornithodoros (most tick checklists)"
                m["name"] = "Ornithodoros " + m["name"].split()[1]
            if m["method"].endswith("ambiguous") and not m["name"] and m["candidates"]:
                gen = {c.split()[0] for c in m["candidates"].split(";") if c}
                if len(gen) == 1:
                    m["name"], m["level"] = gen.pop(), "genus"
        return sorted(out, key=lambda m: m["start"])


def _rule_pick(rule: str, countries, written: str) -> str:
    if rule.startswith("western=") and written.lower().startswith("western"):
        return rule.split("=", 1)[1]
    cc = set(countries or [])
    star = ""
    for part in rule.split(";"):
        if "=" not in part:
            continue
        lhs, rhs = part.split("=", 1)
        if lhs == "*":
            star = rhs
        elif cc & set(lhs.split(",")):
            return rhs
    return star if cc else ""


LEVEL_ORDER = ["species", "complex", "genus", "family", "unspecified"]

# --- how precise a written name really is -------------------------------------------------------------------
# "Hyalomma spp.", "Ixodidae", "ticks", "Coxiella-like endosymbiont" are not species, and nothing downstream may
# claim they are: a count of species records must not be inflated by names that never named a species.
_FAMILY_RX = re.compile(r"(?i)(idae|inae|oidea|aceae|ales|phyta|mycota)$|^(acari|ixodida|ixodides|metastigmata)$")
_NO_EPITHET = re.compile(r"(?i)\b(sp|spp|spec|species|sps)\.?$")
_GROUP_RX = re.compile(r"(?i)\b(group|complex|sensu lato|s\.? ?l\.?|agg\.?|clade|lineage|genogroup|serogroup|"
                       r"genotype|biovar|pathovar)\b")
_VIRUS_GROUP = re.compile(r"(?i)^(rna|dna|ss|ds|tick[- ]borne|novel|new|unclassified|unknown|several|other)\b|"
                          r"^arbovirus(es)?$|viruses$|\bvirus (?:family|genus|group|species)\b")
_VAGUE_RX = re.compile(r"(?i)-like\b|\b(endosymbiont|symbiont|bacterium|bacteria|organism|agent|pathogens?|"
                       r"unclassified|uncultured|unidentified|environmental sample|ticks?|mites?|rodents?|birds?|"
                       r"livestock|wildlife|cattle|dogs?|humans?|patients?)\b")


def level_from_name(name: str, default: str = "unspecified") -> str:
    """The finest level a written name can support. Never guesses finer than the words allow."""
    n = re.sub(r"\s+", " ", G.S(name)).strip().strip(".")
    if not n:
        return default
    core = re.sub(r"\s*\([^)]*\)", " ", n).strip()          # drop a subgenus in brackets
    if _GROUP_RX.search(core):
        return "complex"
    # a family name stands alone ("Ixodidae", "Ixodidae ticks"); never the epithet of a binomial, where "-inae" and
    # "-idae" are ordinary endings (Amblyomma argentinae, Ixodes martinae)
    if _FAMILY_RX.search(core.split()[0]):
        return "family"
    if _NO_EPITHET.search(core):
        return "genus"
    if re.search(r"(?i)\w*virus\b|\bviroid\b|\bphage\b", core):     # a named virus is a species-level name
        return "unspecified" if _VIRUS_GROUP.search(core) else "species"
    if _VAGUE_RX.search(core):
        return "unspecified"
    w = core.split()
    if len(w) == 1:
        return "genus" if w[0][:1].isupper() else "unspecified"
    if len(w) >= 2 and re.fullmatch(r"[a-zà-ÿ][a-zà-ÿ\-]+", w[1]):
        return "species"
    return default


def too_specific(written: str, claimed: str) -> bool:
    """True when `claimed` is finer than the written name allows (species claimed for "Hyalomma spp.")."""
    c, w = G.S(claimed).strip().lower(), level_from_name(written, default="")
    if not c or not w or c not in LEVEL_ORDER or w not in LEVEL_ORDER:
        return False
    return LEVEL_ORDER.index(c) < LEVEL_ORDER.index(w)


def summarize(mentions: list[dict]) -> dict:
    """Record-level facets from mentions: names per facet, finest tick level, host groups."""
    out = {"tick_taxa": set(), "pathogens": set(), "hosts": set(), "host_taxa": set(), "tick_level": "none",
           "other_organisms": set(), "other_kinds": set()}
    levels = []
    for m in mentions:
        if m["facet"] == "tick_taxa":
            levels.append(m["level"] or "unspecified")
            if m["name"] and m["level"] in ("species", "complex", "genus"):
                out["tick_taxa"].add(m["name"])
        elif m["facet"] == "pathogens" and m["name"] and m["level"] in ("species", "complex", "genus"):
            out["pathogens"].add(m["name"])
        elif m["facet"] == "other_organisms":
            if m["kind"]:
                out["other_kinds"].add(m["kind"])
            if m["name"] and m["level"] in ("species", "complex", "genus"):
                out["other_organisms"].add(m["name"])
        elif m["facet"] == "hosts":
            if m["host_group"]:
                out["hosts"].add(m["host_group"])
            if m["level"] == "species" and m["name"]:
                out["host_taxa"].add(m["name"])
    if levels:
        out["tick_level"] = min(levels, key=lambda x: LEVEL_ORDER.index(x) if x in LEVEL_ORDER else 9)
    for f in ("tick_taxa", "pathogens", "other_organisms"):   # bare genus dropped when one of its species is named
        sp_gen = {x.split()[0] for x in out[f] if len(x.split()) > 1}
        out[f] = {x for x in out[f] if not (len(x.split()) == 1 and x in sp_gen)}
    return {k: (sorted(v) if isinstance(v, set) else v) for k, v in out.items()}


def load_or_build(lex_dir: str | Path, dump_dir: str | Path) -> pd.DataFrame:
    """Lexicon saved as <lex_dir>/taxa_lexicon_<LEXICON_VERSION>.parquet; rebuilt when the version changes."""
    p = Path(lex_dir)
    p = p / f"taxa_lexicon_{LEXICON_VERSION}.parquet" if p.suffix != ".parquet" else \
        p.with_name(f"{p.stem}_{LEXICON_VERSION}.parquet")
    if p.exists():
        return pd.read_parquet(p)
    return build_lexicon(download_taxdump(dump_dir), p)
