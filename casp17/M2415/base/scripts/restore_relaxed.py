#!/usr/bin/env python3
"""Restore what the amber14 relax stripped: the 5'-phosphate (OP3/P/OP1/OP2 of res 1 of each RNA chain) and the
per-atom pLDDT B-factors — both copied from the original declashed pick (chains A-M preserved through the relax).
Ligand (resname l01) B-factor set to the ligand pLDDT. Writes relaxed_restored/<name>.pdb (chains A-M)."""
import sys, os, glob
PROJ = "projects/CAMPAIGN"
LIG_PLDDT = 36.0

def load_orig(orig):
    bmap = {}; p5 = {"A": [], "B": []}
    for ln in open(orig):
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        ch, resid, nm, rn = ln[21], ln[22:26], ln[12:16].strip(), ln[17:20].strip()
        bmap[(ch, resid, nm)] = ln[60:66]
        if ch in ("A", "B") and resid.strip() == "1" and nm in ("OP3", "P", "OP1", "OP2"):
            p5[ch].append(ln)
    return bmap, p5

def restore(relaxed, orig, out):
    bmap, p5 = load_orig(orig)
    inserted = {"A": False, "B": False}
    with open(out, "w") as o:
        for ln in open(relaxed):
            if not ln.startswith(("ATOM", "HETATM")):
                o.write(ln); continue
            ch, resid, nm, rn = ln[21], ln[22:26], ln[12:16].strip(), ln[17:20].strip()
            if ch in ("A", "B") and resid.strip() == "1" and not inserted[ch] and rn in ("A", "U", "G", "C"):
                for pl in p5[ch]:
                    o.write(pl)
                inserted[ch] = True
            if rn in ("l01", "LIG"):
                ln = ln[:60] + f"{LIG_PLDDT:6.2f}" + ln[66:]
            else:
                b = bmap.get((ch, resid, nm))
                if b:
                    ln = ln[:60] + b + ln[66:]
            o.write(ln)

os.makedirs(f"{PROJ}/relaxed_restored", exist_ok=True)
n = 0
for relaxed in sorted(glob.glob(f"{PROJ}/relaxed/*.pdb")):
    b = os.path.basename(relaxed)
    if b.startswith("_"):
        continue
    orig = f"{PROJ}/declashed/{b}"
    restore(relaxed, orig, f"{PROJ}/relaxed_restored/{b}")
    n += 1
# quick check on one
chk = f"{PROJ}/relaxed_restored/BASE_rank01.pdb"
nop3 = sum(1 for l in open(chk) if l[12:16].strip() == "OP3")
nb = len(set(l[60:66] for l in open(chk) if l.startswith("ATOM")))
print(f"restored {n} models -> relaxed_restored/  | check BASE_rank01: OP3={nop3} (want 2), distinct B={nb}")
