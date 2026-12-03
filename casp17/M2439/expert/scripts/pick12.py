#!/usr/bin/env python
"""The final 12, chosen on POST-RELAX coordinates, in the parent's stated priority order.
Every pick is named explicitly so the choice is auditable; the ranking table it came from is
merged.json / SHORTLIST.tsv. One model per pool cell (12 distinct cells)."""
import json, os, shutil

W = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(f"{W}/..")

PICKS = [
    # ---- Tier 1: NATIVE L9 carriers (protein reaches the L9 GAAA tetraloop 277-280 by the
    #      basic patch, leader-excluded). The shipped five are 15.0-21.9 A from L9, 0/5.
    ("itt/wedge_L9_r2",              "M2439_seed_20003_sample_17", "L9-1", "deepest L9 interface in the run: 9 residue pairs <=4.0 A (12 at 5.0), min 2.43 A, by K258+R261"),
    ("itt/wedge_both_r1_noMSA",      "M2439_seed_20014_sample_37", "L9-2", "second-deepest L9: 9/12 pairs, min 2.68 A, K258+R261; protein-MSA-off twin"),
    ("itt/wedge_P9_r1_noMSA",        "M2439_seed_20006_sample_20", "L9-3", "SPANNING mode: patch reaches the P9 stem AND the L9 tip (L9 7/11 pairs + P9 3), i.e. the literature 'wedge tip = L9/P9 loop'"),
    ("contactspec/wedge_L9_r2_noMSA","M2439_seed_20020_sample_19", "L9-4", "contact-specialist checkpoint (breaks the monoculture): L9 7/14 pairs, K258+R261"),
    ("contactspec/wedge_L9_r2",      "M2439_seed_20019_sample_9",  "L9-5", "L9 carrier that ALSO carries a CRIT-A A-minor post-relax (L9 5/11, K258+R261)"),
    # ---- Tier 2: P9 / P6a carriers (patch-mediated)
    ("itt/face_P6a_r2",              "M2439_seed_20011_sample_0",  "F-1",  "broadest interface in the run: 7 of 9 maturase-footprint elements at 4.0 A, three of them (P6,P6a,J6a/6) by the basic patch"),
    ("contactspec/face_P6a_r2_noMSA","M2439_seed_20028_sample_15", "F-2",  "densest P6a contact (5 pairs) by the patch, + J6a/6; contact-specialist checkpoint"),
    ("itt/wedge_both_r1",            "M2439_seed_20013_sample_6",  "F-3",  "densest P9-stem contact (10 pairs) with P6a also patch-mediated"),
    # ---- Tier 3: multi-element facet models
    ("itt/face_P6a_r2_noMSA",        "M2439_seed_20012_sample_2",  "F-4",  "6/9 footprint elements, P6a+J6a/6 patch-mediated; protein-MSA-off twin of F-1's arm"),
    ("fleet_cb_itt/cb_cspec",        "M2439_seed_20102_sample_25", "F-5",  "6/9 elements from the CRIT-B atom-template route (fleet), P6a 4 pairs - fourth independent engine"),
    # ---- Tier 4: CRIT motifs
    ("direct_cb_itt/cb_cspec",       "M2439_seed_20202_sample_33", "B-1",  "best CRIT-B: A152/A153 stack interplanar angle 8.8 deg (relax pulled it from 64.3 deg), centroid 3.98 A, and 6/9 footprint elements"),
    ("contactspec/face_P6a_r2",      "M2439_seed_20027_sample_23", "A-1",  "CRIT-A A-minor into P7 CREATED by relax, with 5/9 footprint elements and P6a patch-mediated"),
]

M = {(e["cell"], e["name"]): e for e in json.load(open(f"{W}/merged.json"))}
sel = []
for cell, name, tag, why in PICKS:
    e = M[(cell, name)]
    assert e["pass"], (cell, name, e["fail"])
    e = dict(e); e["tag"] = tag; e["why"] = why
    sel.append(e)
assert len({e["cell"] for e in sel}) == 12, "cells not distinct"
json.dump(sel, open(f"{W}/picks.json", "w"), indent=1)

d = f"{OUT}/picks"
os.makedirs(d, exist_ok=True)
for i, e in enumerate(sel, 1):
    shutil.copy(e["relaxed"], f"{d}/pick{i:02d}_{e['tag']}_{e['cell'].replace('/', '__')}__{e['name']}.pdb")
print("staged", len(sel), "->", d)
