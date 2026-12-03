#!/usr/bin/env python3
"""Build the OpenMM-relax inputs declashed/<SRV>_rankNN.pdb from the selected picks:
copy each pick's raw prediction and STRIP the structural Zn ion (resname ZN), which
amber14 has no template for. The fold was predicted WITH the Zn (it seats the U1-C zinc
finger); only the bare ion atom is dropped, and it is not in the CASP M-target format
either. NO geometry change otherwise: declashed == raw pick minus ZN; all declashing is
done by the subsequent OpenMM relax (relax_complex.py).

Captures an inline step of the M2415 build (Gen-2). NOTE: scripts/declash.py is the
SUPERSEDED Gen-1 geometric declash (reads redocked/, writes resname LIG / B=0) and did
NOT produce the shipped inputs -- do not use it.

Usage:
  build_declashed.py ahs    # reads ahs_shortlist.json (top 5)  -> declashed/AHS_rank01..05.pdb
  build_declashed.py base   # reads base_top5/manifest.tsv       -> declashed/BASE_rank01..05.pdb
"""
import sys, os, json

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(PROJ))
srv = sys.argv[1].lower()


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(REPO, p) if p.startswith("projects/") else os.path.join(PROJ, p)


if srv == "ahs":
    picks = [c["pdb"] for c in json.load(open(f"{PROJ}/ahs_shortlist.json"))[:5]]
    tag = "AHS"
elif srv == "base":
    picks = []
    for ln in open(f"{PROJ}/base_top5/manifest.tsv"):
        if ln.startswith(("rank", "#")) or not ln.strip():
            continue
        picks.append(ln.rstrip("\n").split("\t")[-1])  # last column = source prediction path
    tag = "BASE"
else:
    sys.exit("arg must be 'ahs' or 'base'")

os.makedirs(f"{PROJ}/declashed", exist_ok=True)
for i, src in enumerate(picks, 1):
    src = resolve(src)
    lines = [l for l in open(src)
             if not (l.startswith(("ATOM", "HETATM")) and l[17:20].strip() == "ZN")]
    out = f"{PROJ}/declashed/{tag}_rank{i:02d}.pdb"
    open(out, "w").writelines(lines)
    print(f"{tag}_rank{i:02d} <- {os.path.relpath(src, REPO)}  (ZN stripped)")
