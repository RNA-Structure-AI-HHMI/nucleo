#!/usr/bin/env python3
"""Crop 3MXH to the Vc2 TLR region of interest -> atom_template/3MXH_motif.cif (chain R, source numbering).

Mirrors R2352's crop_motif_cif.py. Functionally optional (build_corrected_motif + the atom-template pipeline
index the reference by residue id), but done for consistency, self-containment, and to drop the protein chain P
+ ligands. ROI windows (3MXH chain R numbering): loop 31-36 (GAAA@32-35 + closing pair C31:G36); receptor
strand-1 56-66 (CCUAAAC@58-64 + flanks); receptor strand-2 74-82 (GUAGG@76-80 + flanks). 3MXH has only ONE GNRA
TLR so there is no decoy to exclude (unlike 9K9G), but cropping still drops the protein + ligands.
"""
import os
import numpy as np
import biotite.structure.io.pdbx as pdbx

ATDIR = "$NUCLEO_REPO/projects/CAMPAIGN/atom_template"
SRC = os.path.join(ATDIR, "3MXH.cif")
OUT = os.path.join(ATDIR, "3MXH_motif.cif")

KEEP = list(range(31, 37)) + list(range(56, 67)) + list(range(74, 83))
MAPPED = [32, 33, 34, 35] + list(range(58, 65)) + list(range(76, 81))

c = pdbx.get_structure(pdbx.CIFFile.read(SRC), model=1)
c = c[c.element != "H"]
c = c[c.chain_id == "R"]
c = c[[str(x).strip() in ("A", "U", "G", "C") for x in c.res_name]]   # RNA only
mask = np.isin(c.res_id, KEEP)
sub = c[mask]
sub.chain_id[:] = "A"   # relabel R->A so R2353 mirrors the proven R2352 chain-A template machinery
kept = sorted(set(int(r) for r in sub.res_id))
print(f"kept {len(kept)} residues: {kept}")
assert all(r in kept for r in MAPPED), f"ALL mapped residues must be present: missing {[r for r in MAPPED if r not in kept]}"

f = pdbx.CIFFile()
pdbx.set_structure(f, sub, data_block="3MXH_motif")
f.write(OUT)
rt = pdbx.get_structure(pdbx.CIFFile.read(OUT), model=1)
print(f"wrote {OUT}: {len(set(int(r) for r in rt.res_id))} residues, {rt.array_length()} atoms (round-trip OK)")
