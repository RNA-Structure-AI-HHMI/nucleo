#!/usr/bin/env python
"""Pick the scaffold that makes the donor graft CLOSABLE.

For every low-core-RMSD candidate: fit the donor's two P4 receptor pairs onto that scaffold's
G83.C180 + C84.G179, place A152/A153, and measure
  - fit RMSD (receptor must stay put -> a bad fit disqualifies the scaffold)
  - span_151 = O3'(150) -> P(152)     must be <= ~9.4 A (one fully extended nucleotide)
  - span_154_156 = O3'(153) -> P(157) must be <= ~19.5 A (three nucleotides)
  - hard clashes of the placed adenosines against the frozen scaffold
"""
import csv, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graft import read_pdb, kabsch, gather, fit_atoms, DONOR, ADE_MAP, stack_metrics, hbonds

BASE = ("$NUCLEO_REPO/projects/CAMPAIGN/iterations/"
        "iter04_expert_r2/work")
POOL = f"{BASE}/gen/pool"
TWO = {109: 83, 212: 180, 110: 84, 211: 179}
MOTIF_ATOMS = None  # all

donor = read_pdb(DONOR, chains={"B"})

rows = []
for f in ["cp_ab.tsv", "cp_b153.tsv", "cp_a297.tsv"]:
    for r in csv.DictReader(open(f"{BASE}/score/{f}"), delimiter="\t"):
        r["_arm"] = f[:-4]
        rows.append(r)
cand = [r for r in rows if r["C_p1_intact"] == "1" and float(r["C_core_rmsd"]) <= 1.8]
cand.sort(key=lambda r: float(r["C_core_rmsd"]))
print(f"{len(cand)} candidates with core<=1.8 and P1 intact")

pdbcache = {}
def find(arm, model):
    if (arm, model) in pdbcache:
        return pdbcache[(arm, model)]
    hits = glob.glob(f"{POOL}/{arm}/job_*/ITT_contact/M1439/seed_*/predictions/{model}.pdb")
    pdbcache[(arm, model)] = hits[0] if hits else None
    return pdbcache[(arm, model)]

out = []
for r in cand[:60]:
    p = find(r["_arm"], r["model"])
    if not p:
        continue
    ours = read_pdb(p)
    P, Q, _ = gather(donor, ours, TWO, fit_atoms)
    R, t, rms = kabsch(P, Q)
    placed = {o: {n: R @ v + t for n, v in donor[("B", d)].items() if n != "rn"} for d, o in ADE_MAP.items()}
    s1 = float(np.linalg.norm(ours[("A", 150)]["O3'"] - placed[152]["P"]))
    s1b = float(np.linalg.norm(ours[("A", 149)]["O3'"] - placed[152]["P"]))
    s2 = float(np.linalg.norm(placed[153]["O3'"] - ours[("A", 157)]["P"]))
    other = np.array([v for (c, rr), d in ours.items() if not (c == "A" and 149 <= rr <= 157)
                      for n, v in d.items() if n != "rn"])
    # motif atoms only = base + ribose (no phosphate) -- these are what we will restrain
    keep = lambda n: n not in ("P", "OP1", "OP2", "OP3")
    pl = np.array([v for o in placed for n, v in placed[o].items() if keep(n)])
    dm = np.linalg.norm(pl[:, None, :] - other[None, :, :], axis=2)
    nclash = int((dm < 2.2).sum())
    hb = len(hbonds(placed[153], ours[("A", 83)])) + len(hbonds(placed[153], ours[("A", 180)]))
    out.append((float(r["C_core_rmsd"]), r["_arm"], r["model"], float(rms), s1, s1b, s2, nclash, hb, p))

out.sort(key=lambda x: (x[7], max(0, x[4] - 9.4) + max(0, x[6] - 19.5), x[3]))
print(f"{'core':>5} {'arm':9} {'model':32} {'fit':>5} {'150O3-152P':>10} {'149O3-152P':>10} {'153O3-157P':>10} {'clash':>5} {'hb153':>5}")
for o in out[:20]:
    print(f"{o[0]:5.2f} {o[1]:9} {o[2]:32} {o[3]:5.2f} {o[4]:10.2f} {o[5]:10.2f} {o[6]:10.2f} {o[7]:5d} {o[8]:5d}")
import json
json.dump([dict(core=o[0], arm=o[1], model=o[2], fit=o[3], span151=o[4], span151_from149=o[5],
                span154_156=o[6], nclash=o[7], nhb153=o[8], path=o[9]) for o in out],
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "target", "scaffold_scan.json"), "w"), indent=1)
