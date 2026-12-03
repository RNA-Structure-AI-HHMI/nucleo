#!/usr/bin/env python
"""FINAL selection, made on POST-RELAX coordinates only.

Gate calibrated on the SHIPPED five (which went through the identical relax recipe), so no
clause is stricter than the bundle it is meant to be comparable with:
   shipped: CRIT-C 5/5 | G3 5/5 | L2->P8 5/5 | bulge->P4 5/5 | J3/4->P6 3/5 | SS 51/51 5/5
   shipped: 0 severe protein-RNA contacts <2.2 A | clashscore 1.03-2.91 | ring scale 0.993-1.009
J3/4->P6 is therefore REPORTED, not gated (the shipped bundle would fail its own gate).
"""
import json, os, sys
from collections import defaultdict

W = os.path.dirname(os.path.abspath(__file__))
ROWS = json.load(open(f"{W}/postrelax.json"))
QC = {r["file"]: r for r in json.load(open(f"{W}/postrelax_qc.json"))}
PATCH = {258, 261, 265}
BRIDGE = {48}
FOOT = ["P4", "P5a", "A_rich_bulge", "P6", "P6a", "J6a_6", "P9", "L9", "P5"]


def flat(r, tag):
    d = r[tag]
    s, i, f = d["scorer"], d["integ"], d["facet"]
    q = QC[os.path.abspath(r["relaxed"])] if tag == "post" else {}
    o = {
        "core_rmsd": f["core_rmsd_shipM1"],
        "p1": bool(s["C_p1_intact"]),
        "p1_strict": bool(s["C_p1_intact_reg"]),
        "G3": i["L9_P5_both"] == 1,
        "L2P8": i["L2_to_P8_loose"] == 1,
        "bulgeP4": i["bulge_to_P4_loose"] == 1,
        "J34P6": i["J34_to_P6_loose"] == 1,
        "ss": i["ss_cww"],
        "A": bool(s["A_dssr"]), "A_calls": s["A_dssr_calls"],
        "B": bool(s["B_pass"]), "B_ang": s["B_stack_angle"], "B_dist": s["B_stack_dist"],
        "B_amini": bool(s["B_amini_p4"]),
        "facet4": f["facet4"], "facet5": f["facet5"], "facet4_els": f["facet4_els"],
        "facet4_patch": f["facet4_patch"], "facet4_patch_els": f["facet4_patch_els"],
        "iface4": f["iface_npair4"], "iface5": f["iface_npair5"],
        "nsevere": f["nsevere"], "nov04": f["nov04"], "maxov": f["maxov"],
    }
    for el in FOOT:
        o[f"{el}_np4"] = f[f"{el}_npair4"]
        o[f"{el}_np5"] = f[f"{el}_npair5"]
        o[f"{el}_min"] = f[f"{el}_min_b"]
        o[f"{el}_prot4"] = f[f"{el}_prot4"]
    o["L9_patch4"] = sorted(set(f["L9_prot4"]) & PATCH)
    o["L9_bridge4"] = sorted(set(f["L9_prot4"]) & BRIDGE)
    o["L9_carrier"] = bool(f["L9_npair4"] > 0 and set(f["L9_prot4"]) & PATCH)
    o["P9_carrier"] = bool(f["P9_npair4"] > 0 and set(f["P9_prot4"]) & PATCH)
    o["P6a_carrier"] = bool(f["P6a_npair4"] > 0 and set(f["P6a_prot4"]) & PATCH)
    if q:
        o.update({"ring_maxdev": q["ring_maxdev"], "ring_scale_max": q["ring_scale_max"],
                  "ring_scale_min": q["ring_scale_min"],
                  "ring_n020": q["ring_n_dev_gt_020"], "ring_n010": q["ring_n_dev_gt_010"],
                  "ifc_nsevere": q["ifc_nolead_nsevere22"], "ifc_nov04": q["ifc_nolead_nov04"],
                  "ifc_maxov": q["ifc_nolead_maxov"], "ifc_mind": q["ifc_nolead_mind"]})
    return o


M = []
for r in ROWS:
    e = {"key": r["key"], "cell": r["cell"], "name": r["name"],
         "relaxed": r["relaxed"], "raw": r["raw"],
         "post": flat(r, "post"), "pre": flat(r, "pre")}
    M.append(e)


def gate(p):
    reasons = []
    if not (p["core_rmsd"] <= 2.5):   reasons.append("core_rmsd")
    if not p["p1"]:                   reasons.append("P1")
    if not p["G3"]:                   reasons.append("G3_L9toP5")
    if not p["L2P8"]:                 reasons.append("L2toP8")
    if not p["bulgeP4"]:              reasons.append("bulgetoP4")
    if p["ss"] != 51:                 reasons.append(f"SS{p['ss']}")
    if p["ifc_nsevere"] != 0:         reasons.append("severe_iface_clash")
    if p["ring_scale_max"] > 1.05:    reasons.append("ring_inflated")
    if p["ring_n020"] > 0:            reasons.append("ring_bond>0.20A")
    return reasons


for e in M:
    e["fail"] = gate(e["post"])
    e["pass"] = not e["fail"]

json.dump(M, open(f"{W}/merged.json", "w"), indent=1)
npass = sum(e["pass"] for e in M)
print(f"relaxed candidates {len(M)}  post-relax gate PASS {npass}")
