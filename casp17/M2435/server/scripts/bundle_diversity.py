#!/usr/bin/env python3
"""Pairwise protein CA RMSD between models, in a COMMON RNA frame.

🚨 This replaces protein-centroid separation, which was the diversity metric the first selector used
and is wrong: two poses can have well-separated centroids and still be the same pose, or share a
centroid and differ completely. On the delivered M2435 bundle the centroid clustering put rank_01 and
rank_02 in different "docking modes" while their protein CA RMSD in a common frame is **0.7 A** --
one hypothesis occupying two of five best-of-5 slots.

Method: superpose each model on the RNA core (chain C, which every model reproduces from the same
template) with the Kabsch rotation, apply that transform to the protein CA, and take the RMSD between
protein CA sets pairwise. No USalign realignment -- the correspondence is exact (same sequence, same
numbering), so a direct superposition is both correct and interpretable.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd


def coords(p: Path):
    st = gemmi.read_structure(str(p))
    st.setup_entities()
    st.remove_hydrogens()
    rna, prot = {}, {}
    for ch in st[0]:
        for r in ch:
            for a in r:
                if ch.name == "C" and a.name == "C1'":
                    rna[r.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z])
                elif ch.name == "A" and a.name == "CA":
                    prot[r.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return rna, prot


def kabsch(P, Q):
    """rotation+translation taking P onto Q"""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - R @ pc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--min-rmsd", type=float, default=5.0,
                    help="two models closer than this in protein CA RMSD are the SAME hypothesis")
    a = ap.parse_args()

    files = sorted(a.bundle.glob("rank_*.pdb"))
    if len(files) < 2:
        raise SystemExit(f"need >=2 models in {a.bundle}")
    data = {f.name: coords(f) for f in files}
    ref_rna, _ = data[files[0].name]
    # restrict the frame to chain-C residues present everywhere, and the protein to shared CA
    common_rna = sorted(set.intersection(*[set(d[0]) for d in data.values()]))
    common_pro = sorted(set.intersection(*[set(d[1]) for d in data.values()]))
    aligned = {}
    for n, (rna, prot) in data.items():
        P = np.array([rna[i] for i in common_rna])
        Q = np.array([ref_rna[i] for i in common_rna])
        R, t = kabsch(P, Q)
        aligned[n] = (np.array([prot[i] for i in common_pro]) @ R.T) + t

    names = [f.name for f in files]
    M = pd.DataFrame(index=names, columns=names, dtype=float)
    for x, y in itertools.combinations_with_replacement(names, 2):
        v = float(np.sqrt(((aligned[x] - aligned[y]) ** 2).sum(1).mean()))
        M.loc[x, y] = M.loc[y, x] = round(v, 2)
    print(f"protein CA RMSD (A) in a common RNA frame — {len(common_rna)} chain-C C1', "
          f"{len(common_pro)} protein CA\n")
    print(M.to_string())
    bad = [(x, y, M.loc[x, y]) for x, y in itertools.combinations(names, 2)
           if M.loc[x, y] < a.min_rmsd]
    print()
    if bad:
        print(f"🚨 {len(bad)} pair(s) below {a.min_rmsd} A — these are the SAME hypothesis:")
        for x, y, v in bad:
            print(f"     {x} vs {y}: {v} A")
        return 1
    print(f"OK — every pair is at least {a.min_rmsd} A apart; five distinct hypotheses.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
