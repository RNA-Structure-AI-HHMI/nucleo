#!/usr/bin/env python3
"""Set the CONSTRUCTED 5'-phosphate bond lengths to their OST reference values.

inject_5p.py placed P/OP1/OP2 by superposing a donor residue-1 on the O5'/C5'/C4' frame. That
reproduces the donor's bond lengths, and the donor's own P-O5' ran short: 1.553-1.564 A against
OST's 1.6140 +- 0.0178, i.e. -2.8 to -3.4 sigma. It PASSES (OST flags at 12 sigma) but it is the
largest geometric deviation in the bundle and it is ours, not the model's.

Geometry, chosen so that nothing except the three bond lengths changes:
  - P slides ALONG the O5'->P ray to |P-O5'| = 1.6140. Staying on the ray leaves the
    P-O5'-C5' angle exactly as it was.
  - OP1/OP2 translate rigidly with P first, so the phosphate group's internal geometry and
    every angle at P survive the move.
  - each P-OP bond is then set to 1.5170 along its own P->OP ray, which again preserves the
    O5'-P-OP and OP1-P-OP2 angles exactly.
No other atom is touched. Reports the before/after deviation in sigma and re-checks clearance.

Usage: python scripts/fix_5p_bonds.py --files R2453_bundle_v11/slot*.pdb
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import gemmi

# OST GetDefaultStereoData()['bond_data']['G']
P_O5, P_O5_SD = 1.6140, 0.0178
P_OP, P_OP_SD = 1.5170, 0.0192
ADD = ["P", "OP1", "OP2"]


def v(a):
    return np.array([a.pos.x, a.pos.y, a.pos.z])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    a = ap.parse_args()
    for f in [Path(x) for x in a.files]:
        st = gemmi.read_structure(str(f)); st.setup_entities()
        res = st[0][0][0]
        d = {at.name.strip(): at for at in res}
        if not {"P", "OP1", "OP2", "O5'"} <= set(d):
            print(f"{f.name}: no constructed phosphate -- skipped"); continue
        o5, P = v(d["O5'"]), v(d["P"])
        before = np.linalg.norm(P - o5)
        # 1. slide P along the O5'->P ray; OP1/OP2 ride along rigidly
        u = (P - o5) / before
        Pnew = o5 + u * P_O5
        shift = Pnew - P
        for n in ADD:
            d[n].pos = gemmi.Position(*(v(d[n]) + shift))
        # 2. set each P-OP bond to ideal along its own ray (angles at P unchanged)
        Pn = v(d["P"])
        for n in ("OP1", "OP2"):
            w = v(d[n]) - Pn
            d[n].pos = gemmi.Position(*(Pn + w / np.linalg.norm(w) * P_OP))
        # checks
        after = np.linalg.norm(v(d["P"]) - v(d["O5'"]))
        b1 = np.linalg.norm(v(d["OP1"]) - Pn); b2 = np.linalg.norm(v(d["OP2"]) - Pn)
        others = np.array([[at.pos.x, at.pos.y, at.pos.z] for r in st[0][0] for at in r
                           if not (r.seqid.num == 1 and at.name.strip() in set(ADD) | {"O5'", "C5'"})])
        mind = min(np.linalg.norm(others - v(d[n]), axis=1).min() for n in ADD)
        st.write_pdb(str(f))
        print(f"{f.name:<38} P-O5' {before:.3f} ({(before-P_O5)/P_O5_SD:+.1f}s) -> {after:.3f} "
              f"({(after-P_O5)/P_O5_SD:+.1f}s)   P-OP1 {b1:.3f} ({(b1-P_OP)/P_OP_SD:+.1f}s)  "
              f"P-OP2 {b2:.3f} ({(b2-P_OP)/P_OP_SD:+.1f}s)   P moved {np.linalg.norm(shift):.3f} A  "
              f"min contact {mind:.2f} A")


if __name__ == "__main__":
    main()
