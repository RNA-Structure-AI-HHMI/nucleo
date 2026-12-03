#!/usr/bin/env python3
"""Re-relax a SUBSET of ensemble models (by rank) in an ISOLATED dir, harder (more OpenMM iters), and
overwrite ensemble/final/model_NN.pdb. Fixes models that failed the OST stereochem gate after the
default iter=100 relax (run_openmm_variant globs its whole input dir, so a targeted re-relax needs an
isolated input dir — this script provides that).

Usage: rerelax_subset.py --ranks 4,5,12,16 [--iter 500]
"""
import os, sys, csv, subprocess, argparse
import gemmi

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
ENS = os.path.join(PROJ, "ensemble")
sys.path.insert(0, HERE)
from relax_ensemble import cif_to_rna_pdb, restore_bfactors_only  # reuse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", required=True, help="comma-separated ranks to re-relax")
    ap.add_argument("--iter", type=int, default=500)
    ap.add_argument("--selected", default=os.path.join(ENS, "selected.tsv"))
    args = ap.parse_args()
    ranks = {int(x) for x in args.ranks.split(",")}
    rows = {int(r["rank"]): r for r in csv.DictReader(open(args.selected), delimiter="\t")}

    fix_in = os.path.join(ENS, "fix_in"); fix_out = os.path.join(ENS, "fix_out")
    for d in (fix_in, fix_out):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
    for rk in sorted(ranks):
        cif_to_rna_pdb(os.path.join(PROJ, rows[rk]["path"]), os.path.join(fix_in, f"model_{rk:02d}.pdb"))
    subprocess.run([sys.executable, os.path.join(HERE, "run_openmm_variant.py"),
                    "--input-dir", fix_in, "--input-glob", "model_*.pdb", "--out-dir", fix_out,
                    "--variant", "openmm_only", "--model-family", "v1", "--openmm-iter", str(args.iter)],
                   check=True)
    for rk in sorted(ranks):
        nn = f"model_{rk:02d}"
        refined = os.path.join(fix_out, nn + ".openmm.pdb"); orig = os.path.join(fix_in, nn + ".pdb")
        out = os.path.join(ENS, "final", nn + ".pdb")
        if os.path.exists(refined):
            restore_bfactors_only(refined, orig, out); print(f"  {nn}: re-relaxed (iter {args.iter}) -> {out}")
        else:
            print(f"  {nn}: OpenMM STILL failed — leaving prior final/ (consider SWAP)")


if __name__ == "__main__":
    main()
