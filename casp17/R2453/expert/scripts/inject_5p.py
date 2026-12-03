#!/usr/bin/env python3
"""Re-inject the 5'-phosphate (P/OP1/OP2) that PDBFixer strips during OpenMM relax.

CASP checks every model against the organizer template, and the R2453 template carries
P/OP1/OP2 on residue 1. A model missing them fails the template atom check -- the same
rejection class that bounced M1377 (verified on R2452, 2026-07-31). The terminal OP3 is
OPTIONAL and is not added.

Geometry: the donor residue-1 (a raw prediction, which still has its phosphate) is
superposed onto the target's residue 1 by its own ribose atoms, and P/OP1/OP2 are copied
through that transform. The 5'-terminal phosphate is free to rotate about O5'-C5', so what
must be right is the bond geometry and the absence of a clash -- both are checked here.
B-factor is set to the residue-1 mean pLDDT so the column stays non-uniform and honest.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import gemmi

FIT = ["O5'", "C5'", "C4'"]   # exactly the frame that fixes P: bond O5'-P, angle C5'-O5'-P, torsion beta
ADD = ["P", "OP1", "OP2"]


def xyz(res, names):
    d = {a.name.strip(): np.array([a.pos.x, a.pos.y, a.pos.z]) for a in res}
    return d


def kabsch(P, Q):
    """rotation+translation mapping P onto Q"""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, pc, qc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", required=True, help="structure whose residue 1 has P/OP1/OP2")
    ap.add_argument("--files", nargs="+", required=True)
    a = ap.parse_args()

    ds = gemmi.read_structure(a.donor); ds.setup_entities()
    d1 = xyz(ds[0][0][0], FIT)
    if any(n not in d1 for n in ADD + FIT):
        raise SystemExit(f"donor residue 1 lacks {set(ADD+FIT) - set(d1)}")

    for f in [Path(x) for x in a.files]:
        st = gemmi.read_structure(str(f)); st.setup_entities()
        res = st[0][0][0]
        have = {at.name.strip() for at in res}
        if set(ADD) <= have:
            print(f"{f.name}: already has P/OP1/OP2 -- untouched")
            continue
        t1 = xyz(res, FIT)
        R, pc, qc = kabsch(np.array([d1[n] for n in FIT]), np.array([t1[n] for n in FIT]))
        fitrms = float(np.sqrt((((np.array([d1[n] for n in FIT]) - pc) @ R
                                 - (np.array([t1[n] for n in FIT]) - qc)) ** 2).sum(1).mean()))
        b = float(np.mean([at.b_iso for at in res]))
        new = {}
        for i, n in enumerate(ADD):
            p = (d1[n] - pc) @ R + qc
            new[n] = p
            at = gemmi.Atom()
            at.name = n
            at.element = gemmi.Element("P" if n == "P" else "O")
            at.pos = gemmi.Position(*p)
            at.occ = 1.0
            at.b_iso = b
            res.add_atom(at, pos=i)     # phosphate first, canonical order
        # geometry + contact checks
        bond = float(np.linalg.norm(new["P"] - t1["O5'"]))
        others = [np.array([at.pos.x, at.pos.y, at.pos.z]) for r in st[0][0] for at in r
                  if at.name.strip() not in ADD and not (r.seqid.num == 1 and at.name.strip() in ("O5'", "C5'"))]
        mind = min(float(np.linalg.norm(o - new[n])) for n in ADD for o in others)
        ok = (1.50 <= bond <= 1.70) and mind >= 2.4
        print(f"{f.name}: added P/OP1/OP2  fitRMS {fitrms:.3f}  P-O5' {bond:.2f} A  "
              f"min contact {mind:.2f} A  {'OK' if ok else '*** CHECK ***'}")
        st.write_pdb(str(f))


if __name__ == "__main__":
    main()
