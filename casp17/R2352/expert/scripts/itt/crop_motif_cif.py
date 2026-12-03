#!/usr/bin/env python3
"""Crop 9K9G to the IC3 TLR region of interest -> atom_template/9K9G_motif.cif (source numbering preserved).

Mirrors the R2351 pattern (R1_swm.cif kept loop+closing-pair and receptor strands + ~2-residue flanks).
Functionally optional: build_corrected_motif.py and the atom-template inference pipeline both index the
reference by residue id, so the FULL 9K9G.cif works identically. We crop anyway for (a) consistency with
R2351, (b) self-containment, and (c) SAFETY — 9K9G has a SECOND, decoy TLR (P9.1-TL@266-269 -> receptor
94-115); cropping to only TLR-1 removes any chance of the wrong receptor being referenced.

ROI windows (9K9G chain A numbering): GNRA loop 55-60 (mapped 56-59 + closing pair A55:U60);
receptor strand-1 204-213 (mapped 206-212 + flanks); receptor strand-2 219-226 (mapped 221-225 + flanks).
"""
import os
import biotite.structure.io.pdbx as pdbx
import numpy as np

ATDIR = "$NUCLEO_REPO/projects/CAMPAIGN/atom_template"
SRC = os.path.join(ATDIR, "9K9G.cif")
OUT = os.path.join(ATDIR, "9K9G_motif.cif")

KEEP = list(range(55, 61)) + list(range(204, 214)) + list(range(219, 227))

c = pdbx.get_structure(pdbx.CIFFile.read(SRC), model=1)
c = c[c.chain_id == "A"]
mask = np.isin(c.res_id, KEEP)
sub = c[mask]
kept = sorted(set(int(r) for r in sub.res_id))
print(f"kept {len(kept)} residues: {kept}")
assert all(r in kept for r in [56, 57, 58, 59] + list(range(206, 213)) + list(range(221, 226))), \
    "ALL mapped residues must be present in the crop"

f = pdbx.CIFFile()
pdbx.set_structure(f, sub, data_block="9K9G_motif")
f.write(OUT)
# round-trip check
rt = pdbx.get_structure(pdbx.CIFFile.read(OUT), model=1)
print(f"wrote {OUT}: {len(set(int(r) for r in rt.res_id))} residues, {rt.array_length()} atoms (round-trip OK)")
