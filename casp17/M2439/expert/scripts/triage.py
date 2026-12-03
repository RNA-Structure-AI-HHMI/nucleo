#!/usr/bin/env python
"""PRE-RELAX TRIAGE ONLY -> a ~60-model candidate set to relax.

Nothing here is a selection claim. Pre-relax contact density ranks interpenetration
(86% of the raw pool has a protein-RNA heavy pair < 2.2 A), so density is NEVER the
ranking key: breadth (how many literature elements) + who makes the contact (basic patch)
+ DSSR-called motifs are, and interpenetration is only used as a tie-break penalty.

Hard gate applied first (CRIT-C + fold network), then priority buckets.
"""
import json, os
from collections import defaultdict

W = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(f"{W}/joined_prerelax.json"))
PATCH = {258, 261, 265, 48}
FOOT = ["P4", "P5a", "A_rich_bulge", "P6", "P6a", "J6a_6", "P9", "L9", "P5"]


def patched(r, el, t="4"):
    return bool(set(r.get(f"{el}_prot{t}", [])) & PATCH)


# ---------------- hard gate (pre-relax) ----------------
def gate(r):
    if not (r["core_rmsd_shipM1"] <= 2.5):          # CRIT-C core
        return False
    if not r["sc_C_p1_intact"]:                      # CRIT-C P1 + U30.G41 wobble
        return False
    if not r["g_G5"]:                                # CRW SS 51/51
        return False
    if not r["g_G4"]:                                # L2->P8, bulge->P4, J3/4->P6 (register-flexible)
        return False
    if r["nov04"] > 120 or r["maxov"] > 2.9:         # relax-recoverable envelope (pool q90 = 78 / 2.56)
        return False
    return True


G = [r for r in R if gate(r)]
print(f"pool {len(R)} -> pre-relax gate {len(G)}")

# tie-break: breadth, patch-breadth, then LOW interpenetration, then pLDDT
def q(r):
    return (-r["facet4"], -r["facet4_patch"], r["nov04"], -r["g_plddt_rna_core"])


picked, why = {}, defaultdict(list)
percell = defaultdict(int)


def take(cands, quota, tag, keyf=q, cellcap=2):
    n = 0
    for r in sorted(cands, key=keyf):
        if n >= quota:
            break
        f = r["file"]
        if f in picked:
            why[f].append(tag)
            continue
        if percell[r["cell"]] >= cellcap:
            continue
        picked[f] = r
        why[f].append(tag)
        percell[r["cell"]] += 1
        n += 1
    return n


# --- must-include: the 5 post-relax exemplars already published in score_supp/GATE_REPORT.md
EXEMPLARS = [
    ("contactspec/wedge_both_r1_noMSA", "M2439_seed_20030_sample_37"),
    ("itt/wedge_L9_r1_noMSA",           "M2439_seed_20002_sample_22"),
    ("itt/wedge_L9_r2",                 "M2439_seed_20003_sample_27"),
    ("contactspec/wedge_L9_r1",         "M2439_seed_20017_sample_13"),
    ("itt/wedge_both_r1_noMSA",         "M2439_seed_20014_sample_13"),
]
byname = {(r["cell"], r["name"]): r for r in R}
for c, n in EXEMPLARS:
    r = byname[(c, n)]
    picked[r["file"]] = r
    why[r["file"]].append("exemplar")
    percell[r["cell"]] += 1
print("exemplars seeded:", len(picked), "(all gate-pass:",
      all(gate(byname[(c, n)]) for c, n in EXEMPLARS), ")")

# B1  native L9 carrier, basic-patch mediated  (top priority)
b1 = [r for r in G if r["L9_npair4"] > 0 and patched(r, "L9")]
print("B1 pool", len(b1), "->", take(b1, 20, "B1_L9patch", cellcap=3))

# B2  P9-stem carrier, patch-mediated, not already an L9 carrier
b2 = [r for r in G if r["P9_npair4"] > 0 and patched(r, "P9") and r["L9_npair4"] == 0]
print("B2 pool", len(b2), "->", take(b2, 8, "B2_P9patch"))

# B3  P6a carrier, patch-mediated
b3 = [r for r in G if r["P6a_npair4"] > 0 and patched(r, "P6a")]
print("B3 pool", len(b3), "->", take(b3, 8, "B3_P6apatch"))

# B4  facet models: 4+ literature elements at once, >=1 by the basic patch
b4 = [r for r in G if r["facet4"] >= 4 and r["facet4_patch"] >= 1]
print("B4 pool", len(b4), "->", take(b4, 12, "B4_facet"))

# B5  CRIT-A carriers (DSSR A-minor, P9.1 internal loop -> P7)
b5 = [r for r in G if r["sc_A_dssr"]]
print("B5 pool", len(b5), "->", take(b5, 8, "B5_critA", cellcap=4))

# B6  CRIT-B carriers - ranked by INTERPLANAR ANGLE, not centroid distance
b6 = [r for r in G if r["sc_B_pass"]]
print("B6 pool", len(b6), "->",
      take(b6, 8, "B6_critB", keyf=lambda r: (r["sc_B_stack_angle"], r["sc_B_stack_dist"]), cellcap=4))

# B7  best-of-cell breadth spread: one per cell not yet represented (coverage of the factorial)
b7 = [r for r in G if percell[r["cell"]] == 0]
print("B7 pool", len(b7), "->", take(b7, 10, "B7_cellspread", cellcap=1))

out = []
for f, r in picked.items():
    d = {k: r[k] for k in ("file", "cell", "engine", "arm", "name", "core_rmsd_shipM1",
                           "facet4", "facet5", "facet4_patch", "facet4_els", "facet4_patch_els",
                           "L9_npair4", "L9_min_b", "P9_npair4", "P6a_npair4",
                           "iface_npair4", "iface_npair5", "nsevere", "nov04", "maxov",
                           "g_plddt_rna_core", "g_plddt_prot_nolead",
                           "sc_A_dssr", "sc_B_pass", "sc_B_stack_angle", "sc_B_stack_dist")}
    d["tags"] = why[f]
    out.append(d)
out.sort(key=lambda d: (d["cell"], d["name"]))
json.dump(out, open(f"{W}/candidates.json", "w"), indent=1)
print("\nCANDIDATES", len(out))
for d in out:
    print(f"  {d['cell']:38s} {d['name']:26s} facet4={d['facet4']}({d['facet4_patch']}p) "
          f"L9np4={d['L9_npair4']:3d} nov04={d['nov04']:3d} {','.join(d['tags'])}")
