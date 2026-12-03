#!/usr/bin/env python3
"""Restore the raw (predicted) triphosphate pose onto a relaxed GTP.

GAFF2 mildly compresses the GTP triphosphate during minimization (P-P 2.8 -> 2.4 A),
which is cosmetically wrong and breaks RDKit bond perception for the LG file. The
triphosphate is solvent-exposed and plays no part in the guanine.cytosine recognition
WC pair, so we copy the raw triphosphate coordinates back onto the relaxed GTP (matched
by CCD atom name), leaving the docked base + ribose at their relaxed positions. In place.
Usage: python restore_triphosphate.py relaxed.pdb raw.pdb
"""
import sys

TRIPHOS = {"PA", "O1A", "O2A", "O3A", "PB", "O1B", "O2B", "O3B",
           "PG", "O1G", "O2G", "O3G"}


def gtp_coords(pdb):
    out = {}
    for ln in open(pdb):
        if ln.startswith("HETATM") and ln[17:20].strip() == "GTP":
            out[ln[12:16].strip()] = ln[30:54]   # x,y,z fields (cols 31-54)
    return out


def main(relaxed, raw):
    rawc = gtp_coords(raw)
    lines = open(relaxed).read().splitlines()
    n = 0
    for i, ln in enumerate(lines):
        if ln.startswith("HETATM") and ln[17:20].strip() == "GTP":
            nm = ln[12:16].strip()
            if nm in TRIPHOS and nm in rawc:
                lines[i] = ln[:30] + rawc[nm] + ln[54:]
                n += 1
    open(relaxed, "w").write("\n".join(lines) + "\n")
    print(f"  {relaxed}: restored {n} triphosphate atoms from raw pose")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
