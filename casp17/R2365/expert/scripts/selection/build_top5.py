#!/usr/bin/env python3
"""Combined TOP-5 bundle: re-select the v10 methodology (gate + benchmark + >=1 triplet + >=1
quartet, tertiary-richness-first) over ALL pools — Nucleo earlier (combined_screen JOIN
pocket_multiplets_gated), unpinned (unpinned_full), and MassiveFold AF3 (massivefold_screen) —
best per realized cytosine, top 5 sites, with >=1 MassiveFold slot. A coplanar floor (<35) keeps
the final picks from being badly-distorted pairs. Stages raw (converts MassiveFold LIG_B->GTP)."""
import csv, os, json, glob, shutil
from collections import defaultdict
import gemmi
PROJ = "$NUCLEO_REPO/projects/CAMPAIGN"
MAP = json.load(open("/tmp/lig_map.json"))
COP_MAX = 35.0
def L(f): return list(csv.DictReader(open(f), delimiter="\t"))
def I(r, k):
    try: return int(float(r[k]))
    except: return 0
def F(r, k):
    try: return float(r[k])
    except: return 99
def convert_af3(cif, out):
    s = gemmi.read_structure(cif); s.setup_entities()
    for c in s[0]:
        for r in c:
            if r.name == "LIG_B":
                r.name = "GTP"
                for a in r:
                    if a.name in MAP: a.name = MAP[a.name]
    s.write_pdb(out)

cands = []
cs = {r["pdb"]: r for r in L(f"{PROJ}/analysis/combined_screen.tsv")}
pm = {r["pdb"]: r for r in L(f"{PROJ}/analysis/pocket_multiplets_gated.tsv")}
for pdb, r in cs.items():
    if r["gate"] != "1" or pdb not in pm: continue
    cands.append(dict(method="Nucleo", wc=r["wc_cyt"], stack=I(r, "n_stack"), pair=I(r, "n_pair"),
                      sand=I(r, "sandwich"), trip=I(pm[pdb], "n_triplet"), quart=I(pm[pdb], "n_quartet"),
                      cop=F(r, "coplanar"), plddt=F(r, "plddt"), pdb=pdb))
for r in L(f"{PROJ}/analysis/unpinned_full.tsv"):
    if r["gate"] != "1": continue
    cands.append(dict(method="Nucleo-unpin", wc=r["wc_cyt"], stack=I(r, "n_stack"), pair=I(r, "n_pair"),
                      sand=I(r, "sandwich"), trip=I(r, "n_triplet"), quart=I(r, "n_quartet"),
                      cop=F(r, "coplanar"), plddt=F(r, "plddt"), pdb=r["pdb"]))
mf_paths = {os.path.basename(p): p for p in glob.glob(f"{PROJ}/pool_massivefold/*/*.cif")}
for r in L(f"{PROJ}/analysis/massivefold_screen.tsv"):
    if r["gate"] != "1": continue
    cands.append(dict(method="MassiveFold", wc=r["wc_cyt"], stack=I(r, "n_stack"), pair=I(r, "n_pair"),
                      sand=I(r, "sandwich"), trip=I(r, "n_triplet"), quart=I(r, "n_quartet"),
                      cop=F(r, "coplanar"), plddt=F(r, "plddt"), cif=mf_paths.get(r["cif"])))
# full-v10 + coplanar floor
full = [c for c in cands if c["stack"] >= 3 and c["pair"] >= 2 and c["trip"] >= 1 and c["quart"] >= 1 and c["cop"] < COP_MAX]
def qual(c): return (c["trip"] + c["quart"], c["quart"], c["sand"], 1 if c["cop"] < 20 else 0, c["plddt"], c["stack"])
bysite = defaultdict(list)
for c in full: bysite[c["wc"]].append(c)
best = {s: max(v, key=qual) for s, v in bysite.items()}
top5 = sorted(best.values(), key=qual, reverse=True)[:5]
if not any(c["method"] == "MassiveFold" for c in top5):
    mf = [c for c in best.values() if c["method"] == "MassiveFold"]
    if mf: top5[-1] = max(mf, key=qual)
os.makedirs(f"{PROJ}/bundle_top5/raw", exist_ok=True)
print(f"{'label':<9}{'site':<5}{'method':<14}{'trip':>5}{'quart':>6}{'stack':>6}{'pair':>5}{'2sid':>5}{'cop':>6}{'plddt':>6}")
rows = []
for i, c in enumerate(sorted(top5, key=qual, reverse=True), 1):
    lab = f"M{i}_C{c['wc']}"
    if c["method"] == "MassiveFold":
        convert_af3(c["cif"], f"{PROJ}/bundle_top5/raw/{lab}.pdb"); src = os.path.basename(c["cif"])
    else:
        shutil.copy(c["pdb"], f"{PROJ}/bundle_top5/raw/{lab}.pdb"); src = c["pdb"]
    print(f"{lab:<9}C{c['wc']:<4}{c['method']:<14}{c['trip']:>5}{c['quart']:>6}{c['stack']:>6}{c['pair']:>5}{c['sand']:>5}{c['cop']:>6.1f}{c['plddt']:>6.0f}")
    rows.append([lab, c["wc"], c["method"], c["trip"], c["quart"], c["stack"], c["pair"], c["sand"], c["cop"], c["plddt"], src])
csv.writer(open(f"{PROJ}/bundle_top5/picks.tsv", "w"), delimiter="\t").writerows(
    [["label", "wc", "method", "n_triplet", "n_quartet", "n_stack", "n_pair", "sandwich", "coplanar", "plddt", "source"]] + rows)
print(f"\nstaged 5 picks -> bundle_top5/raw ; methods: {dict((m, sum(1 for c in top5 if c['method']==m)) for m in set(c['method'] for c in top5))}")
