"""3D structural clustering of the entire 5-SL prediction pool (Nucleo 5-SL + AF3),
on the RRE insert only (res 31-149, C1'). Computes the full pairwise Kabsch RMSD
matrix, saves it, hierarchical-clusters (average linkage), and reports basin
populations + per-basin representatives (lowest gPDE; medoid).
Reusable: re-cluster from the saved matrix at any cutoff without recomputing."""
import csv, json, numpy as np
from pathlib import Path
import biotite.structure.io.pdbx as pdbx
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

RNAROOT = Path("$NUCLEO_REPO")
EXP = RNAROOT / "projects/CAMPAIGN"
AF3REL = "projects/CAMPAIGN/other_methods/alphafold_r2341"
LO, HI, CUT = 31, 149, 10.0
fl = lambda x: float(x) if x not in ("", "nan", None) else None

# ---- assemble candidates (Nucleo 5-SL + 5 AF3) ------------------------------
C = []
for r in csv.DictReader(open(EXP / "master_table.tsv"), delimiter="\t"):
    if r["fold_f1"] == "5SL":
        C.append(dict(id=f"{r['source'][:8]}|{r['variant'][:24]}|s{r['seed']}.{r['sample']}",
                      source=r["source"], variant=r["variant"], gpde=r["gpde"], plddt=r["plddt"],
                      clash=r["clashscore"], relpath=r["file"]))
af = {r["model"]: r for r in csv.DictReader(open(EXP / "other_methods_af3.tsv"), delimiter="\t")}
for i in range(5):
    fd = json.load(open(RNAROOT / AF3REL / f"fold_r2341_full_data_{i}.json"))
    plddt = sum(fd["atom_plddts"]) / len(fd["atom_plddts"])
    row = af[f"af3_model_{i}"]
    C.append(dict(id=f"AF3|model_{i}", source="alphafold3", variant="AF3", gpde="",
                  plddt=f"{plddt:.1f}", clash=row["clashscore"], relpath=f"{AF3REL}/fold_r2341_model_{i}.cif"))

def insert_c1(relpath):
    arr = pdbx.get_structure(pdbx.CIFFile.read(str(RNAROOT / relpath)), model=1)
    sub = arr[(arr.atom_name == "C1'") & (arr.res_id >= LO) & (arr.res_id <= HI)]
    coord = {int(r): c for r, c in zip(sub.res_id, sub.coord)}
    if len(coord) != HI - LO + 1: return None
    return np.array([coord[r] for r in range(LO, HI + 1)])

coords, kept = [], []
for c in C:
    x = insert_c1(c["relpath"])
    if x is not None: coords.append(x); kept.append(c)
print(f"clustering {len(kept)} structures (Nucleo 5-SL + AF3); insert res {LO}-{HI}", flush=True)

def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    V, S, Wt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Wt.T @ V.T))
    return float(np.sqrt(((Pc @ (Wt.T @ np.diag([1, 1, d]) @ V.T).T - Qc) ** 2).sum() / len(P)))

n = len(kept); D = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        D[i, j] = D[j, i] = kabsch(coords[i], coords[j])
np.save(EXP / "insert_rmsd_matrix.npy", D)
json.dump(kept, open(EXP / "cluster_candidates.json", "w"), indent=0)
print(f"RMSD matrix: mean={D[np.triu_indices(n,1)].mean():.1f} max={D.max():.1f}", flush=True)

# ---- hierarchical clustering -------------------------------------------------
Z = linkage(squareform(D, checks=False), method="average")
labels = fcluster(Z, t=CUT, criterion="distance")
nclust = labels.max()
print(f"\n=== {nclust} basins at avg-linkage cutoff {CUT} A ===")
print(f"{'basin':<6}{'size':>5}{'rep gPDE':>9}{'rep clash':>10}  sources(rep variant)")
order = sorted(range(1, nclust + 1), key=lambda k: -(labels == k).sum())
reps = []
for k in order:
    idx = [i for i in range(n) if labels[i] == k]
    # representative = lowest gPDE member (fallback: medoid by min row-sum within cluster)
    withg = [i for i in idx if fl(kept[i]["gpde"]) is not None]
    if withg:
        rep = min(withg, key=lambda i: fl(kept[i]["gpde"]))
    else:
        rep = min(idx, key=lambda i: sum(D[i, j] for j in idx))   # medoid
    srcs = {}
    for i in idx: srcs[kept[i]["source"]] = srcs.get(kept[i]["source"], 0) + 1
    g = kept[rep]["gpde"] or "-"
    print(f"{k:<6}{len(idx):>5}{str(g)[:8]:>9}{str(kept[rep]['clash'])[:8]:>10}  {dict(srcs)}  rep={kept[rep]['id']}")
    reps.append((k, len(idx), rep))

# save per-structure cluster assignment
with (EXP / "cluster_assignments.tsv").open("w") as fh:
    fh.write("basin\tsize_rank\tid\tsource\tvariant\tgpde\tplddt\tclash\trelpath\n")
    sizerank = {k: r for r, k in enumerate(order, 1)}
    for i in range(n):
        c = kept[i]; k = labels[i]
        fh.write(f"{k}\t{sizerank[k]}\t{c['id']}\t{c['source']}\t{c['variant']}\t{c['gpde']}\t{c['plddt']}\t{c['clash']}\t{c['relpath']}\n")
print(f"\n[OK] wrote insert_rmsd_matrix.npy, cluster_candidates.json, cluster_assignments.tsv")
