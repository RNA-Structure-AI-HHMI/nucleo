#!/usr/bin/env python3
"""Reduce an atom-level scaffold CIF to a C1'/token-3D template: ONE atom per residue,
all named C1' -- RNA keeps its own C1', a protein residue puts its CA under the name C1'.

This is the load-bearing "protein CA -> C1' mapping" for the whole-assembly scaffold
(the 2026-07-06 mechanism split): nucleo/data/infer_data_pipeline_rna.py builds a
token-3D template by looking up ONLY the "C1'" atom per (chain,res) for polymer tokens,
so proteins must present their CA under that name to be templated. (An atom-level
template of the whole assembly is out-of-distribution and degrades; the per-residue
C1'/token-3D unified slot is what the ITT ckpt obeys.)

Captures an inline step run during the M2415 AHS build. Reproduces
atom_templates/scaffold_<donor>_c1.cif from atom_templates/scaffold_<donor>.cif.

Usage: make_c1_scaffold.py <scaffold_donor.cif> <out_c1.cif>
"""
import sys, gemmi

RNA = {"A", "U", "G", "C"}
st = gemmi.read_structure(sys.argv[1])
m = st[0]
out = gemmi.Structure()
out.add_model(gemmi.Model("1"))
for c in m:
    nc = gemmi.Chain(c.name)
    for r in c:
        want = "C1'" if r.name in RNA else "CA"
        a = next((a for a in r if a.name == want), None)
        if a is None:
            continue
        nr = gemmi.Residue()
        nr.name = r.name
        nr.seqid = r.seqid
        na = gemmi.Atom()
        na.name = "C1'"
        na.element = gemmi.Element("C")
        na.pos = a.pos
        na.occ = 1.0
        na.b_iso = a.b_iso
        nr.add_atom(na)
        nc.add_residue(nr)
    out[0].add_chain(nc)
out.setup_entities()
doc = out.make_mmcif_document()
doc.write_file(sys.argv[2])
n = sum(1 for c in out[0] for r in c)
print(f"wrote {sys.argv[2]}: {n} residues, 1 atom each (all named C1')")
