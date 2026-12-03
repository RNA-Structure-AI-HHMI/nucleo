#!/usr/bin/env python3
"""Swap models that FAIL the OST/Phenix validity gate (and can't be fixed by re-relax) for fresh
un-selected members of the SAME guest-conformation cluster, then relax + return the new paths.
Keeps rank numbering + population proportions intact (skill: swap a bad rank for the next candidate).

Usage: swap_bad_models.py --bad-ranks 5,12 [--iter 600]
Writes replacements into ensemble/final/model_NN.pdb and updates ensemble/selected.tsv (path column).
"""
import os, sys, csv, subprocess, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE); ENS = os.path.join(PROJ, "ensemble")
sys.path.insert(0, HERE)
from ensemble_select import read_tsv, greedy_cluster
from relax_ensemble import cif_to_rna_pdb, restore_bfactors_only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bad-ranks", required=True)
    ap.add_argument("--iter", type=int, default=600)
    ap.add_argument("--guest-clust", type=float, default=7.0)
    args = ap.parse_args()
    bad = [int(x) for x in args.bad_ranks.split(",")]

    pool = read_tsv(os.path.join(PROJ, "pool", "pool_ensemble.tsv"))
    D = np.load(os.path.join(PROJ, "pool", "guest_dist.npy"))
    plddt = {r["idx"]: (r["plddt"] if r["plddt"] == r["plddt"] else 0.0) for r in pool}
    by_idx = {r["idx"]: r for r in pool}
    gated = [r["idx"] for r in pool if r["gate_scaffold"] == 1]
    clusters = greedy_cluster(gated, D, args.guest_clust, plddt)     # {seed: [members]}
    idx2cluster = {i: s for s, members in clusters.items() for i in members}

    sel = list(csv.DictReader(open(os.path.join(ENS, "selected.tsv")), delimiter="\t"))
    sel_idx = {int(r["idx"]) for r in sel}
    by_rank = {int(r["rank"]): r for r in sel}

    fix_in = os.path.join(ENS, "swap_in"); fix_out = os.path.join(ENS, "swap_out")
    for d in (fix_in, fix_out):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d): os.remove(os.path.join(d, f))

    chosen = {}
    for rk in bad:
        old_idx = int(by_rank[rk]["idx"]); cl = idx2cluster[old_idx]
        cands = sorted([i for i in clusters[cl] if i not in sel_idx and i not in chosen.values()],
                       key=lambda i: -plddt[i])
        if not cands:
            print(f"rank {rk}: NO un-selected member in cluster {cl} — will DROP instead"); continue
        new_idx = cands[0]; chosen[rk] = new_idx
        cif_to_rna_pdb(os.path.join(PROJ, by_idx[new_idx]["path"]), os.path.join(fix_in, f"model_{rk:02d}.pdb"))
        print(f"rank {rk}: swap pool idx {old_idx} (pLDDT {plddt[old_idx]:.1f}) -> {new_idx} (pLDDT {plddt[new_idx]:.1f}), cluster {cl}")

    subprocess.run([sys.executable, os.path.join(HERE, "run_openmm_variant.py"),
                    "--input-dir", fix_in, "--input-glob", "model_*.pdb", "--out-dir", fix_out,
                    "--variant", "openmm_only", "--model-family", "v1", "--openmm-iter", str(args.iter)], check=True)
    for rk, new_idx in chosen.items():
        nn = f"model_{rk:02d}"; refined = os.path.join(fix_out, nn + ".openmm.pdb"); orig = os.path.join(fix_in, nn + ".pdb")
        if os.path.exists(refined):
            restore_bfactors_only(refined, orig, os.path.join(ENS, "final", nn + ".pdb"))
            by_rank[rk]["idx"] = str(new_idx); by_rank[rk]["path"] = by_idx[new_idx]["path"]
            by_rank[rk]["plddt"] = f"{plddt[new_idx]:.1f}"
            print(f"  {nn}: swapped + relaxed")
    # rewrite selected.tsv
    cols = sel[0].keys()
    with open(os.path.join(ENS, "selected.tsv"), "w") as f:
        f.write("\t".join(cols) + "\n")
        for rk in sorted(by_rank): f.write("\t".join(str(by_rank[rk][c]) for c in cols) + "\n")
    print("updated selected.tsv")


if __name__ == "__main__":
    main()
