#!/usr/bin/env python3
"""Relax a NAMED HANDFUL of atoms, freezing the entire rest of the structure.

For a single localized clash (e.g. a hydrogen-level contact from a graft), moving the
whole molecule -- or even a whole residue -- to fix it is overkill and risks disturbing
everything we have already validated. This freezes every atom in the structure except
an explicit whitelist, so only the clashing region has any freedom to move.
"""
from __future__ import annotations
import argparse, os, sys
import gemmi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R2454_g4 as G
import R2454_relax as R


def all_atom_keys(pdb_path):
    st = gemmi.read_structure(pdb_path); st.setup_entities()
    return {(r.seqid.num, a.name) for r in st[0][0] for a in r}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--free", nargs="+", required=True,
                    help="resnum:atomname pairs to leave mobile, e.g. 13:C5' 13:O5' 13:C4'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=100)
    a = ap.parse_args()

    free = set()
    for spec in a.free:
        rn, an = spec.split(":", 1)
        free.add((int(rn), an))
    print(f"mobile atoms: {sorted(free)}")

    everything = all_atom_keys(a.input)
    freeze_atoms = everything - free
    print(f"freezing {len(freeze_atoms)}/{len(everything)} atoms")

    stripped = a.out + ".nop.pdb"
    kept = R.strip_5p(a.input, stripped)
    R.minimise(stripped, a.out, specs=None, iters=a.iters, freeze_atoms=freeze_atoms)
    R.restore_5p(a.out, kept, a.input)
    os.remove(stripped)

    # verify: everything outside `free` must be UNCHANGED
    import numpy as np
    st0 = gemmi.read_structure(a.input); st0.setup_entities()
    st1 = gemmi.read_structure(a.out); st1.setup_entities()
    p0 = {(r.seqid.num, at.name): np.array([at.pos.x, at.pos.y, at.pos.z])
          for r in st0[0][0] for at in r}
    p1 = {(r.seqid.num, at.name): np.array([at.pos.x, at.pos.y, at.pos.z])
          for r in st1[0][0] for at in r}
    moved = {k: float(np.linalg.norm(p1[k] - p0[k])) for k in p0 if k in p1}
    unexpected = {k: d for k, d in moved.items() if k not in free and d > 0.001}
    print(f"unexpected movement outside the whitelist: {len(unexpected)} atoms"
          + (f"  max {max(unexpected.values()):.4f} A" if unexpected else ""))
    for k in sorted(free):
        if k in moved:
            print(f"  {k}: moved {moved[k]:.3f} A")
