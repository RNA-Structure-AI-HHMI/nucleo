#!/usr/bin/env python3
"""Re-planarize OpenMM-puckered bases by grafting each offending base's RAW (planar)
geometry, rigid-fit IN PLACE onto the shipped (relaxed) base.

Rationale (R2390-specific): the raw predictions are perfectly planar (max ~0.01 A); the
free-base OpenMM relax puckers some bases (a known artifact, invisible to the OST sterics
filter). R2365 kept the pucker because flattening broke its tightly-packed QUARTET — but
R2390 has NO quartet, so this should flatten cleanly. For each base with plane-RMSD >=
thresh, Kabsch-fit the raw base atoms onto the shipped base atoms (minimal displacement)
and replace: the base ends up PLANAR with ideal geometry, in ~the relaxed position (so the
in-plane declashing motion is kept; only the out-of-plane pucker is removed). Backbone +
sugar atoms are untouched. VERIFY clashscore / OST / PK after (no free lunch is guaranteed).
"""
import sys, argparse
import numpy as np

BASE = {
    "A": ["N1","C2","N3","C4","C5","C6","N6","N7","C8","N9"],
    "G": ["N1","C2","N2","N3","C4","C5","C6","O6","N7","C8","N9"],
    "C": ["N1","C2","O2","N3","C4","N4","C5","C6"],
    "U": ["N1","C2","O2","N3","C4","O4","C5","C6"],
}


def plane_rmsd(coords):
    c = coords - coords.mean(0)
    return float(np.sqrt((( c @ np.linalg.svd(c)[2][2])**2).mean()))


def parse(pdb):
    """ordered list of lines + {resid: {atom: (idx_in_lines, xyz)}} for RNA."""
    lines = open(pdb).read().splitlines()
    res = {}
    for i, l in enumerate(lines):
        if l.startswith(("ATOM", "HETATM")) and l[17:20].strip() in BASE:
            rid = int(l[22:26]); an = l[12:16].strip()
            res.setdefault(rid, {})[an] = (i, np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]))
    return lines, res


def kabsch(P, Q):
    """R,t mapping P onto Q (least squares)."""
    Pc, Qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, Qc - R @ Pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--thresh", type=float, default=0.05)
    a = ap.parse_args()
    lines, mres = parse(a.model)
    _, rres = parse(a.raw)
    fixed = []
    for rid, matoms in sorted(mres.items()):
        resn = None
        # base name from any atom's line
        for an, (i, _) in matoms.items():
            resn = lines[i][17:20].strip(); break
        names = [n for n in BASE[resn] if n in matoms and n in rres.get(rid, {})]
        if len(names) < 4:
            continue
        M = np.array([matoms[n][1] for n in names])
        if plane_rmsd(M) < a.thresh:
            continue
        Rraw = np.array([rres[rid][n][1] for n in names])
        R, t = kabsch(Rraw, M)               # fit raw base onto shipped base (in place)
        for n in names:
            i = matoms[n][0]
            x, y, z = R @ rres[rid][n][1] + t
            lines[i] = lines[i][:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + lines[i][54:]
        fixed.append(f"{resn}{rid}")
    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"  planarized {len(fixed)} bases: {' '.join(fixed) if fixed else '(none)'}")


if __name__ == "__main__":
    main()
