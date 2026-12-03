#!/usr/bin/env python3
"""Clear the mild C15<->NMN clash introduced when close_breaks drags C15 into the pocket.
Nudge the whole NMN a small step AWAY from the C15 base centroid (toward C29), preserving the
N7->C29 anchor + G5/G6 sandwich, then hand to the standard holo-relax to settle. RNA untouched.
Usage: python nudge_nmn_declash.py IN_holo.pdb OUT_holo.pdb [mag_A]
"""
import sys, subprocess, tempfile
from pathlib import Path
import numpy as np

inp, out = sys.argv[1], sys.argv[2]
MAG = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
C15_BASE = {"N1","C2","N3","C4","C5","C6","O2","N4"}

rna15 = []; nmn = []; other = []
for l in open(inp):
    if l.startswith(("ATOM","HETATM")):
        rn = l[17:20].strip(); nm = l[12:16].strip(); resid = l[22:26].strip()
        c = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        if rn == "NMN":
            nmn.append((l, c)); continue
        if resid == "15" and nm in C15_BASE:
            rna15.append(c)
c15c = np.mean(rna15, axis=0)
nmnc = np.mean([c for _, c in nmn], axis=0)
d = nmnc - c15c; d = d / (np.linalg.norm(d) + 1e-9)
# write nudged holo (RNA unchanged, NMN shifted by d*MAG)
tmp = Path(tempfile.NamedTemporaryFile(suffix="_nudged.pdb", delete=False).name)
with open(tmp, "w") as fh:
    for l in open(inp):
        if l.startswith(("ATOM","HETATM")) and l[17:20].strip() == "NMN":
            c = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]) + d * MAG
            l = f"{l[:30]}{c[0]:8.3f}{c[1]:8.3f}{c[2]:8.3f}{l[54:]}"
        fh.write(l)
print(f"  nudged NMN {MAG}A away from C15 (dir {d.round(2)})")
# hand to standard holo-relax
rx = Path(__file__).resolve().parent / "relax_holo_nmn_bb.py"
subprocess.run([sys.executable, str(rx), str(tmp), out, "1000"], check=True)
tmp.unlink(missing_ok=True)
