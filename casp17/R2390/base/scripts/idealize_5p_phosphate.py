#!/usr/bin/env python3
"""Place residue-1's 5'-terminal phosphate by SUPERPOSING the raw prediction's (ideal,
non-clashing) phosphate onto the relaxed sugar frame.

Background: the post-OpenMM `restore_pdb_atoms_and_bfactors` re-injects the RAW 5'-PO3
coords verbatim onto the RELAXED residue 1; because res1 moved during minimization, the
`G1.P-O5'` bond comes out 1.1-1.4 A (12-27 sigma) -> OST StereoCheck drops the 5' residue.
An earlier fix rebuilt P/OP1/OP2/OP3 by NeRF with a fixed dihedral, but that arbitrary
orientation CLASHED into res1's own sugar + res2's phosphate (clashscore 2.7 -> 11).

This version instead Kabsch-fits the raw res1 sugar anchor {O5',C5',C4'} onto the relaxed
res1 anchor and applies that rigid transform to the raw {P,OP1,OP2,OP3}. The raw phosphate
is ideal (P-O5' ~1.59, P-O5'-C5' ~121) AND non-clashing, so the transformed phosphate keeps
both properties while bonding correctly to the relaxed O5'. B-factors (pLDDT) preserved.
"""
import sys, argparse
import numpy as np

ANCHOR = ["O5'", "C5'", "C4'"]
PHOS = ["P", "OP1", "OP2", "OP3"]


def res1(pdb):
    # RNA residue 1 only — raw holo predictions also have NMN as residue 1 (separate chain)
    # whose atoms (incl. a phosphate P) would otherwise collide with the RNA atom names.
    at = {}
    for l in open(pdb):
        if l.startswith(("ATOM", "HETATM")) and int(l[22:26]) == 1 and l[17:20].strip() in ("A", "C", "G", "U"):
            at[l[12:16].strip()] = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    return at


def kabsch(P, Q):
    Pc, Qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, Qc - R @ Pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refined", required=True, help="relaxed RNA (target frame)")
    ap.add_argument("--raw", required=True, help="raw prediction (ideal/non-clashing 5'-PO3 source)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raw, ref = res1(a.raw), res1(a.refined)
    for x in ANCHOR + PHOS:
        if x not in raw:
            sys.exit(f"[idealize] raw missing {x}; cannot graft 5'-PO3")
    for x in ANCHOR:
        if x not in ref:
            sys.exit(f"[idealize] refined missing {x}")
    R, t = kabsch(np.array([raw[x] for x in ANCHOR]), np.array([ref[x] for x in ANCHOR]))
    newp = {x: R @ raw[x] + t for x in PHOS}
    lines = open(a.refined).read().splitlines()
    out = []
    for l in lines:
        if l.startswith(("ATOM", "HETATM")) and int(l[22:26]) == 1 and l[12:16].strip() in newp:
            x, y, z = newp[l[12:16].strip()]
            l = l[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + l[54:]
        out.append(l)
    open(a.out, "w").write("\n".join(out) + "\n")
    po5 = float(np.linalg.norm(newp["P"] - ref["O5'"]))
    print(f"  {a.out.split('/')[-1]}: grafted raw 5'-PO3, P-O5'={po5:.2f} A")


if __name__ == "__main__":
    main()
