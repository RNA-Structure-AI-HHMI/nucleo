#!/usr/bin/env python3
"""How crystal-like is the C+*G-C triple? Superpose the WC pair, measure where C12 lands.

This replaces two metrics that both misled:
  * the two Hoogsteen H-bond DISTANCES -- present in ALL ten delivered models, old and new,
    so they never discriminated anything;
  * DSSR multiplet membership -- `C12+G7+C38` does NOT mean C12 paired G7 (C12...G7 is
    4.4-5.8 A in every structure INCLUDING the crystal). DSSR was pulling the whole G7:C38
    Watson-Crick doublet into the multiplet because C12 made a spurious contact with C38.
  * the centroid-to-plane offset -- a binary that flips on a ~0.5 A margin.

The honest question is simply: with the C8-G37 pair superposed on the crystal's, how far is
C12's base from where the crystal puts it? One number, no threshold, directly comparable.
"""
from __future__ import annotations
import argparse, csv, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dssr_cgc_pair import bases  # gemmi-based, format-agnostic

FULL = {"A": "N9 C8 N7 C5 C6 N1 C2 N3 C4 N6".split(),
        "G": "N9 C8 N7 C5 C6 N1 C2 N3 C4 O6 N2".split(),
        "C": "N1 C2 N3 C4 C5 C6 N4 O2".split(),
        "U": "N1 C2 N3 C4 C5 C6 O4 O2".split()}
REF = Path(__file__).resolve().parents[1] / "expert_review/chimerax/template_RNA_4PLX.pdb"


def atoms(res, key, names=None):
    r = res[key]
    sel = names or FULL[r["name"]]
    return {n: v for n, v in r["atoms"].items() if n in sel}


def kabsch(P, Q):
    """rotation+translation taking P onto Q"""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    dsign = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, dsign]) @ U.T
    return R, qc - R @ pc


def triple_rmsd(path, ref_res=None):
    res = bases(path)
    ref = ref_res if ref_res is not None else bases(str(REF))
    try:
        # fit on the Watson-Crick pair (well determined), score on the third strand
        fit_names = sorted(set(atoms(res, ("C", 8))) & set(atoms(ref, ("C", 8))))
        fit_names2 = sorted(set(atoms(res, ("C", 37))) & set(atoms(ref, ("C", 37))))
        P = np.array([atoms(res, ("C", 8))[n] for n in fit_names]
                     + [atoms(res, ("C", 37))[n] for n in fit_names2])
        Q = np.array([atoms(ref, ("C", 8))[n] for n in fit_names]
                     + [atoms(ref, ("C", 37))[n] for n in fit_names2])
        R, t = kabsch(P, Q)
        pair_rmsd = float(np.sqrt(((P @ R.T + t - Q) ** 2).sum(1).mean()))
        cn = sorted(set(atoms(res, ("B", 12))) & set(atoms(ref, ("B", 12))))
        C = np.array([atoms(res, ("B", 12))[n] for n in cn])
        Cr = np.array([atoms(ref, ("B", 12))[n] for n in cn])
        moved = C @ R.T + t
        return {"file": str(path),
                "pair_fit_rmsd": round(pair_rmsd, 3),
                "C12_rmsd": round(float(np.sqrt(((moved - Cr) ** 2).sum(1).mean())), 3),
                "C12_centroid_shift": round(float(np.linalg.norm(moved.mean(0) - Cr.mean(0))), 3)}
    except KeyError as e:
        return {"file": str(path), "error": f"missing {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--root"); ap.add_argument("--glob", default="**/predictions/*.cif")
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    files = list(a.files) + ([str(p) for p in sorted(Path(a.root).glob(a.glob))] if a.root else [])
    print(f"{len(files)} structures", file=sys.stderr)
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "pair_fit_rmsd", "C12_rmsd",
                                           "C12_centroid_shift", "error"],
                           delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for row in ex.map(triple_rmsd, files, chunksize=8):
            w.writerow(row)
    print("wrote", a.out, file=sys.stderr)


if __name__ == "__main__":
    main()
