#!/usr/bin/env python3
"""Restore CCD GTP atom names onto a relaxed PDB.

OpenFF re-emits the GTP residue with generic atom names (C1x/N1x/...). Since the GTP
is fully position-restrained during relax (displacement < 0.1 A), each relaxed GTP atom
maps unambiguously to its raw counterpart by nearest coordinate -- so we copy the raw
CCD name (N9/C8/.../N1/N2/O6) onto the matched relaxed atom. Rewrites in place.
Usage: python restore_gtp_names.py relaxed.pdb raw.pdb
"""
import sys
import numpy as np


def gtp_rows(pdb):
    rows = []
    for i, ln in enumerate(open(pdb).read().splitlines()):
        if ln.startswith("HETATM") and ln[17:20].strip() == "GTP":
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            rows.append((i, ln, xyz, ln[12:16]))
    return rows


def main(relaxed, raw):
    lines = open(relaxed).read().splitlines()
    rel = gtp_rows(relaxed); rawg = gtp_rows(raw)
    raw_xyz = np.array([r[2] for r in rawg])
    raw_names = [r[3] for r in rawg]
    used = set()
    maxd = 0.0
    for i, ln, xyz, _ in rel:
        d = np.linalg.norm(raw_xyz - xyz, axis=1)
        order = np.argsort(d)
        j = next(k for k in order if k not in used)
        used.add(j); maxd = max(maxd, d[j])
        name = raw_names[j]                         # 4-char field, cols 13-16
        lines[i] = ln[:12] + name + ln[16:]
    open(relaxed, "w").write("\n".join(lines) + "\n")
    print(f"  {relaxed}: restored {len(rel)} GTP names (max match dist {maxd:.3f} A)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
