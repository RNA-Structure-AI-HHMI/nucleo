#!/usr/bin/env python3
"""Restore pLDDT into the B-factor column, and re-inject the 5'-phosphate.

Both are hard CASP rejection causes, and our pipeline lost both:

  * B-FACTORS. OpenMM has no concept of a B-factor, so the core-frozen loop relax wrote
    every atom at 0.00. A uniform B column is rejected (the v5 defect in the sibling R2453
    campaign). pLDDT is recovered per-atom from the prediction the model was built from,
    keyed on (residue number, atom name) -- the relax moves atoms but never renames or
    reorders them.

  * 5'-PHOSPHATE. Slots 3 and 4 descend from pool `.relax*` variants whose phosphate had
    already been stripped by PDBFixer (479 atoms, not 483). Verified on R2452 (2026-07-31):
    dropping P/OP1/OP2 makes casp_format_check report `template rna atoms MISSING` on every
    model, the same rejection class that bounced M1377. The official template carries them,
    so they must be present -- even though the biology here is a 5'-OH. OP3 is optional and
    is NOT re-added (accepted without it on another target).

The phosphate is placed by rigid-superposing the donor's residue 1 onto the target's on
their shared atoms, so it lands in the geometry the model actually has.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import gemmi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R2454_g4 as G

FIVE_P = ("P", "OP1", "OP2")


def donor_for(entry):
    """The prediction carrying pLDDT: the raw source, or its un-relaxed parent."""
    raw = entry["source_raw"]
    if ".relax" in os.path.basename(raw):
        base = raw.replace(".relax100.pdb", ".pdb").replace(".relax500.pdb", ".pdb")
        if os.path.exists(base):
            return base
    return raw


def restore(target, donor, out):
    st = gemmi.read_structure(target); st.setup_entities()
    dn = gemmi.read_structure(donor);  dn.setup_entities()
    tc, dc = st[0][0], dn[0][0]

    bmap = {(r.seqid.num, a.name): a.b_iso for r in dc for a in r}
    n_set, n_miss = 0, []
    for r in tc:
        for a in r:
            key = (r.seqid.num, a.name)
            if key in bmap:
                a.b_iso = bmap[key]; n_set += 1
            else:
                n_miss.append(f"{r.seqid.num}:{a.name}")

    added = []
    r1t, r1d = tc[0], dc[0]
    if not all(r1t.find_atom(x, "*") for x in FIVE_P):
        common = [a.name for a in r1t if r1d.find_atom(a.name, "*") is not None]
        P = np.array([[(r1d.find_atom(n, "*")).pos.x, (r1d.find_atom(n, "*")).pos.y,
                       (r1d.find_atom(n, "*")).pos.z] for n in common])
        Q = np.array([[(r1t.find_atom(n, "*")).pos.x, (r1t.find_atom(n, "*")).pos.y,
                       (r1t.find_atom(n, "*")).pos.z] for n in common])
        pc, qc = P.mean(0), Q.mean(0)
        V, S, W = np.linalg.svd((P - pc).T @ (Q - qc))
        d = np.sign(np.linalg.det(V @ W))
        R = V @ np.diag([1, 1, d]) @ W
        fit = float(np.sqrt((((P - pc) @ R - (Q - qc)) ** 2).sum(1).mean()))
        for nm in FIVE_P:
            src = r1d.find_atom(nm, "*")
            if src is None or r1t.find_atom(nm, "*") is not None:
                continue
            v = (np.array([src.pos.x, src.pos.y, src.pos.z]) - pc) @ R + qc
            at = gemmi.Atom(); at.name = nm
            at.element = gemmi.Element("P" if nm == "P" else "O")
            at.pos = gemmi.Position(*map(float, v)); at.b_iso = src.b_iso
            r1t.add_atom(at); added.append(nm)
        if added:
            print(f"    re-injected {added} (residue-1 superposition fit {fit:.3f} A)")
    st.setup_entities()
    st.write_pdb(out)
    return n_set, n_miss, added


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="R2454_human/bundle/MANIFEST.json")
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    for m in man:
        d = donor_for(m)
        print(f"{m['slot']}: donor {os.path.basename(d)}")
        n, miss, added = restore(m["file"], d, m["file"])
        print(f"    pLDDT set on {n} atoms" + (f", {len(miss)} unmatched: {miss[:6]}" if miss else ""))
    print("\nverification:")
    for m in man:
        st = gemmi.read_structure(m["file"]); st.setup_entities(); ch = st[0][0]
        b = [x.b_iso for r in ch for x in r]
        r1 = [x.name for x in ch[0]]
        ok5 = all(x in r1 for x in FIVE_P)
        seq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in ch)
        print(f"  {m['slot']}: {sum(1 for r in ch for x in r):3d} atoms  "
              f"B {min(b):.1f}-{max(b):.1f} {'VARIES' if max(b)-min(b)>1e-6 else 'UNIFORM'}  "
              f"5'P={ok5}  seq={'OK' if seq==G.TARGET_SEQ else 'WRONG'}")
