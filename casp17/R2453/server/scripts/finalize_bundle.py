#!/usr/bin/env python3
"""Make a relaxed bundle shippable: restore pLDDT B-factors and REBUILD the 5'-phosphate.

Two defects the QC table caught in the relaxed models, both introduced by PDBFixer/OpenMM:
  1. residue 1 loses P / OP1 / OP2 / OP3 entirely. Dropping P/OP1/OP2 FAILS the CASP
     template atom check (R2452: "template rna atoms MISSING [(1,'OP1'),(1,'OP2'),(1,'P')]").
     OP3 is optional (accepted with and without).
  2. every B-factor becomes 0.0 — a uniform B column, which CASP rejects. The B column must
     carry per-atom pLDDT.

The phosphate is REBUILT, not copied. Relax moves the sugar, so pasting the raw P/OP1/OP2
onto the relaxed O5' breaks the P-O5' bond and the C5'-O5'-P angle (OST bad-bond/angle) and
can clash. `scripts/rebuild_5p_phosphate.py::rebuild_phosphate` reconstructs it from the raw
residue's internal geometry onto the relaxed C4'/C5'/O5' frame and sweeps the O5'-C5' torsion
to declash — preserving bond lengths and angles exactly, changing only the rotamer.

The declash sweep must NOT be given residue 1's own O5'/C5' as neighbours: they lie ON the
rotation axis, so min_dist becomes invariant and the sweep is a provable no-op (this shipped a
1.925 A OP1...C8 overlap on an earlier CASP17 target). They are excluded below.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import gemmi

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
REPO = Path("$NUCLEO_REPO")
sys.path.insert(0, str(REPO / "scripts"))
from rebuild_5p_phosphate import rebuild_phosphate            # noqa: E402

FRAME = ["O5'", "C5'", "C4'"]
PHOS = ["P", "OP1", "OP2"]
EXCLUDE_RES1 = {"P", "OP1", "OP2", "OP3", "O5'", "C5'"}


def xyz(a):
    return np.array([a.pos.x, a.pos.y, a.pos.z])


def load(p):
    st = gemmi.read_structure(str(p))
    st.setup_entities()
    return st


def finalize(raw_pdb: Path, relaxed_pdb: Path, out_pdb: Path, keep_op3=True):
    raw, rel = load(raw_pdb), load(relaxed_pdb)
    rch, lch = raw[0][0], rel[0][0]

    # ---- 1. restore B-factors (pLDDT) keyed on (resnum, atom name)
    bmap = {(i, a.name): a.b_iso for i, r in enumerate(rch, 1) for a in r}
    nb = 0
    for i, r in enumerate(lch, 1):
        for a in r:
            if (i, a.name) in bmap:
                a.b_iso = bmap[(i, a.name)]
                nb += 1

    # ---- 2. rebuild the 5'-phosphate on the RELAXED sugar frame
    r1_raw, r1_rel = rch[0], lch[0]
    have = {a.name for a in r1_rel}
    added = []
    if not PHOS[0] in have:
        raw_frame = {n: xyz(r1_raw.find_atom(n, "*")) for n in FRAME
                     if r1_raw.find_atom(n, "*")}
        raw_phos = {n: xyz(r1_raw.find_atom(n, "*")) for n in PHOS
                    if r1_raw.find_atom(n, "*")}
        rel_frame = {n: xyz(r1_rel.find_atom(n, "*")) for n in FRAME
                     if r1_rel.find_atom(n, "*")}
        if len(raw_frame) == 3 and len(raw_phos) == 3 and len(rel_frame) == 3:
            others, elems = [], []
            for i, r in enumerate(lch, 1):
                for a in r:
                    if a.element.name == "H":
                        continue
                    if i == 1 and a.name in EXCLUDE_RES1:   # on-axis -> no-op trap
                        continue
                    others.append(xyz(a)); elems.append(a.element.name.upper())
            new = rebuild_phosphate(raw_frame, raw_phos, rel_frame,
                                    others, other_elements=elems)
            for n in PHOS:
                at = gemmi.Atom()
                at.name = n
                at.element = gemmi.Element("P" if n == "P" else "O")
                at.pos = gemmi.Position(*[float(v) for v in new[n]])
                at.occ = 1.0
                at.b_iso = bmap.get((1, n), 50.0)
                r1_rel.add_atom(at)
                added.append(n)
            # OP3 is optional; re-add only if the raw model had it, placed by the same
            # rigid transform used for P/OP1/OP2 is not available, so we skip it.
            # CASP accepts residue 1 with P/OP1/OP2 only (verified on an earlier CASP17 target).
    # reorder residue 1 so the phosphate leads, matching the template atom order.
    # NB copy to PLAIN DATA first: holding gemmi.Atom references into a residue you are
    # about to clear leaves dangling pointers (std::bad_alloc on re-add).
    if added:
        order = {n: i for i, n in enumerate(
            ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"])}
        snap = sorted([(a.name, a.element.name, a.pos.x, a.pos.y, a.pos.z, a.occ, a.b_iso)
                       for a in r1_rel], key=lambda t: order.get(t[0], 99))
        while len(r1_rel):
            del r1_rel[0]
        for name, el, x, y, z, occ, b in snap:
            at = gemmi.Atom()
            at.name = name
            at.element = gemmi.Element(el)
            at.pos = gemmi.Position(x, y, z)
            at.occ = occ
            at.b_iso = b
            r1_rel.add_atom(at)

    rel.setup_entities()
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    rel.write_pdb(str(out_pdb))
    return nb, added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--bundle", required=True)
    a = ap.parse_args()
    raw_dir = PROJ / "picks" / a.target / a.bundle
    rel_dir = PROJ / "picks" / a.target / f"{a.bundle}_final"
    out_dir = PROJ / "picks" / a.target / f"{a.bundle}_ship"
    n = 0
    for rel in sorted(rel_dir.glob("rank_*.pdb")):
        raw = raw_dir / rel.name
        if not raw.exists():
            print(f"  [skip] no raw for {rel.name}"); continue
        nb, added = finalize(raw, rel, out_dir / rel.name)
        print(f"  {rel.name}: restored {nb} B-factors, re-added {added or 'nothing (already present)'}")
        n += 1
    print(f"wrote {n} models to {out_dir}")


if __name__ == "__main__":
    main()
