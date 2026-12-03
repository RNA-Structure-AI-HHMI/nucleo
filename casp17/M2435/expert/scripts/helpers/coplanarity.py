#!/usr/bin/env python3
"""Is C12's base COPLANAR with the G37-C8 pair it is supposed to read?

This measures the point raised in the feedback (summarised): C12(+) should be coplanar with the
G37-C8 pair, but in these models it lies in the plane of a different base pair.

`triple_rmsd.C12_rmsd` is the summary number, but it mixes translation and orientation, so a
model can improve it by luck in position while staying just as non-coplanar. The shipped round-2
bundle is the proof: rank_04 carries its entire 0.712 A in a 27.2 deg plane tilt, with the
centroid essentially exact (0.056 A in-plane, 0.102 A out-of-plane) and glycosidic chi within
6 deg of the crystal. So report the decomposition, not just the RMSD.

  plane_ang  -- angle between the model's and the crystal's C12 base planes, after superposing
                the model's own C8-G37 Watson-Crick pair onto the crystal's. THE metric.
  in_plane / out_of_plane -- the centroid offset split in the crystal base frame.
  chi_dev    -- glycosidic torsion deviation, to rule the base's own rotation in or out.

Planes come from an SVD of the base ring + exocyclic atoms (`triple_rmsd.FULL`), i.e. the full
base, matching the coplanarity definition the repo's metric rule requires rather than a
ring-only shortcut.
"""
from __future__ import annotations
import argparse, csv, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dssr_cgc_pair import bases
from triple_rmsd import kabsch, atoms, REF

PYRIMIDINE_CHI = ("O4'", "C1'", "N1", "C2")


def _plane(A):
    """unit normal of the best-fit plane through points A"""
    C = A - A.mean(0)
    return np.linalg.svd(C)[2][2]


def _chi(res, key):
    try:
        p = [np.array(res[key]["atoms"][n]) for n in PYRIMIDINE_CHI]
    except KeyError:
        return None
    b0, b1, b2 = p[1] - p[0], p[2] - p[1], p[3] - p[2]
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    m = np.cross(n1, b1 / np.linalg.norm(b1))
    return float(np.degrees(np.arctan2(np.dot(m, n2), np.dot(n1, n2))))


def coplanarity(path, ref_res=None):
    try:
        m = bases(str(path))
        ref = ref_res if ref_res is not None else bases(str(REF))
        # superpose on the model's OWN Watson-Crick pair -> the crystal's
        P, Q = [], []
        for key in (("C", 8), ("C", 37)):
            names = sorted(set(atoms(m, key)) & set(atoms(ref, key)))
            P += [atoms(m, key)[n] for n in names]
            Q += [atoms(ref, key)[n] for n in names]
        R, t = kabsch(np.array(P), np.array(Q))

        cn = sorted(set(atoms(m, ("B", 12))) & set(atoms(ref, ("B", 12))))
        C = np.array([atoms(m, ("B", 12))[n] for n in cn]) @ R.T + t
        Cr = np.array([atoms(ref, ("B", 12))[n] for n in cn])

        nref, nmod = _plane(Cr), _plane(C)
        ang = float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(nref, nmod)))))))
        d = C.mean(0) - Cr.mean(0)
        oop = float(abs(np.dot(d, nref)))
        ip = float(np.linalg.norm(d - np.dot(d, nref) * nref))
        chi_m, chi_r = _chi(m, ("B", 12)), _chi(ref, ("B", 12))
        chi_dev = None if chi_m is None or chi_r is None else round((chi_m - chi_r + 180) % 360 - 180, 1)
        return {"file": str(path),
                "C12_rmsd": round(float(np.sqrt(((C - Cr) ** 2).sum(1).mean())), 3),
                "plane_ang": round(ang, 1),
                "in_plane": round(ip, 3),
                "out_of_plane": round(oop, 3),
                "chi_dev": chi_dev}
    except Exception as e:
        return {"file": str(path), "error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--root"); ap.add_argument("--glob", default="**/predictions/*.cif")
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    files = list(a.files) + ([str(p) for p in sorted(Path(a.root).glob(a.glob))
                              if "fleet_top" not in str(p)] if a.root else [])
    print(f"{len(files)} structures", file=sys.stderr)
    cols = ["file", "C12_rmsd", "plane_ang", "in_plane", "out_of_plane", "chi_dev", "error"]
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for row in ex.map(coplanarity, files, chunksize=8):
            w.writerow(row)
    print("wrote", a.out, file=sys.stderr)


if __name__ == "__main__":
    main()
