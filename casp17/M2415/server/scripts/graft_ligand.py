#!/usr/bin/env python3
"""Reseat the specialist ligand into the free-relaxed frame (AHS postprocess step).

The AHS ligand is atom-template-seated in the pocket but mildly over-inserted (the
M2415 triazine core is bigger than branaplam's, so it cannot be both anchor-docked AND
clash-free). A free-ligand OpenMM relax (relax_complex.py, K_LIG=0) declashes the
protein/RNA but EJECTS the seated ligand (6-8 A out of the pocket). Restraining it does
not work: FREEZE_LIG (mass=0) does not hold particles in OpenMM's L-BFGS minimizer (mass
only affects dynamics), and a K_LIG harmonic tether is overpowered by the over-insertion
clash. So: free-relax the complex, then GRAFT the predicted docked-pose ligand back here.

Method: superpose the declashed (pre-relax) pick onto the free-relaxed complex on the
polymer backbone (protein CA + RNA C1'), transform the declashed ligand into the relaxed
frame, and write relaxed-polymer + reseated-ligand. Because the relax is backbone-
restrained (K_BB=10), the transform is near-identity, so all three pharmacophore anchors
are preserved (R3 partner is a restrained backbone phosphate; R1/R2 shift <=0.5 A).

Captures an inline step run during the M2415 AHS build (relaxed/AHS_rank*.pdb, ~04:10).
BASE does NOT use this (its misplaced ligand is left where the free relax lands).

Usage: graft_ligand.py <free_relaxed.pdb> <declashed_pick.pdb> <out.pdb>
"""
import sys, gemmi


def backbone(m):
    d = {}
    for c in m:
        for r in c:
            for nm in ("CA", "C1'"):
                a = next((a for a in r if a.name == nm), None)
                if a:
                    d[(c.name, r.seqid.num, nm)] = a.pos
    return d


rel = gemmi.read_structure(sys.argv[1])[0]
raw = gemmi.read_structure(sys.argv[2])[0]
rb, wb = backbone(rel), backbone(raw)
keys = [k for k in rb if k in wb]
# superpose_positions(fixed, moving).transform maps moving -> fixed; fixed=relaxed, moving=declashed
T = gemmi.superpose_positions([rb[k] for k in keys], [wb[k] for k in keys]).transform
out = gemmi.Structure()
out.add_model(gemmi.Model("1"))
for c in rel:                      # relaxed polymer (everything except the ejected ligand)
    if c.name != "M":
        out[0].add_chain(c)
for c in raw:                      # the declashed-pose ligand, transformed into the relaxed frame
    if c.name == "M":
        nc = gemmi.Chain("M")
        for r in c:
            nr = gemmi.Residue()
            nr.name = r.name
            nr.seqid = r.seqid
            for a in r:
                v = T.apply(a.pos)
                na = gemmi.Atom()
                na.name = a.name
                na.element = a.element
                na.pos = gemmi.Position(v.x, v.y, v.z)
                na.b_iso = a.b_iso
                nr.add_atom(na)
            nc.add_residue(nr)
        out[0].add_chain(nc)
out.setup_entities()
out.write_pdb(sys.argv[3])
print(f"grafted ligand into {sys.argv[3]} ({len(keys)} backbone atoms superposed)")
