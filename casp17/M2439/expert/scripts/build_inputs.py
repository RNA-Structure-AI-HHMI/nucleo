#!/usr/bin/env python
"""Build iter04 generation inputs: a CORE-PINNED token-3D RNA template + per-arm docking contacts.

CRIT-C says the catalytic core must stay as it was in v1 while P5a/P5b, P9.1 and the 5'/3' helix flex.
The token-3D template masks by its coords-mask, so filling ONLY the core rows and blanking the rest
pins the core and leaves the periphery free -- which is exactly what CRIT-C asks, and simultaneously
lets the A-rich bulge (CRIT-B) and the P9.1 loop (CRIT-A) search their registers against a FIXED receptor.

PIN   = 25-101 + 166-288   (P1,P2,P3,J3/4,P4,J4/5,P5 | P5-3',J5/4,P4-3',P6,P6a,J6/7,P7,P8,J8/7,P9,L9)
FREE  = 1-24 + 102-165 + 289-372  (5' helix | P5a/A-rich bulge/P5b | P9.1, J9.1/3'SS, 3' exon)
"""
import csv, json, os, shutil, sys

ROOT = "$NUCLEO_REPO"
CAMP = f"{ROOT}/projects/CAMPAIGN"
OUT = f"{ROOT}/projects/CAMPAIGN/iterations/iter04_expert_r2/work/gen/inputs"
REF = f"{CAMP}/expert_review/models/rank_01.pdb"
SRC_IN = f"{CAMP}/fleet_inputs/M1439_hedge_reg1"
PROT_CIF = f"{CAMP}/templates_src/scaffold_prot_c1.cif"

PIN = set(range(25, 102)) | set(range(166, 289))
RNA_RES = {"A", "U", "G", "C"}

# arm -> contact list. Entries are (res_i, res_j, weight) cross-chain RNA->protein by default,
# or ("A", res_i, "A", res_j, weight) for an explicit intra-RNA pair.
# chain A = RNA (positional, sequences[0]); chain B = protein (sequences[1]).
# Protein anchors are in OUR verified frame: R261 == conventional R239 (numbering checked in CRITERIA.md).
# P9.1b = 300-323 ("P9.1" in CRITERIA.md); P5b = 118-147 ("P6.1" in CRITERIA.md).
#
# MOTIF-REGISTER arms (cp_b*, cp_a*, cp_ab): intra-RNA contacts are used ONLY to choose WHICH nucleotide
# sits in the receptor pocket -- a coarse proximity/register question, which token contacts CAN do
# (three-regime rule, regime 1). The base-edge geometry itself (the A-minor / H-bond) is NOT forced; it is
# left to form naturally and is then selected for with DSSR. This is why it differs from the iter02 failure,
# where we tried to force the motif de novo across a 46 A gap (regime 2/3).
ARMS = {
    # basic patch -> P9.1b, two registers
    "cp_p91a": [(312, 261, 1.0), (308, 258, 0.6), (316, 265, 0.6)],
    "cp_p91b": [(305, 261, 1.0), (301, 258, 0.6), (310, 265, 0.6)],
    # basic patch -> P6.1/P5b
    "cp_p61": [(132, 261, 1.0), (128, 258, 0.6), (137, 265, 0.6)],
    # bridge BOTH domains (P9.1b<->P5b is 43-55 A; protein spans ~69 A, so this is reachable).
    # R124 is 47.8 A from R261 -- matched to the inter-domain gap.
    "cp_bothA": [(312, 261, 1.0), (132, 124, 0.8)],   # R261 on P9.1b
    "cp_bothB": [(132, 261, 1.0), (312, 124, 0.8)],   # R261 on P6.1
    # no docking restraint: max register diversity for CRIT-A / CRIT-B, protein docks where it likes
    "cp_free": [],
    # CRIT-B register: put A153 (not A151/A152) into the G83.C180 minor groove
    "cp_b153": [("A", 153, "A", 83, 0.8), ("A", 153, "A", 180, 0.5), (132, 261, 0.8)],
    # CRIT-A register: hold the P9.1 internal loop against the P7 3' strand
    "cp_a297": [("A", 297, "A", 264, 0.8), ("A", 326, "A", 266, 0.5), (312, 261, 0.8)],
    # both motif registers at once + a docking anchor
    "cp_ab": [("A", 153, "A", 83, 0.8), ("A", 297, "A", 264, 0.8), (312, 261, 0.8)],
}


def core_template(ref_pdb, out_csv):
    """Write a token-3D CSV whose slot-1 coords are filled ONLY at PIN residues."""
    c1, resname = {}, {}
    for l in open(ref_pdb):
        if not l.startswith("ATOM"):
            continue
        rn = l[17:20].strip()
        if rn not in RNA_RES:
            continue
        r = int(l[22:26])
        resname[r] = rn
        if l[12:16].strip() == "C1'":
            c1[r] = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
    n = max(resname)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "resname", "resid", "x_1", "y_1", "z_1", "x_2", "y_2", "z_2"])
        filled = 0
        for r in range(1, n + 1):
            if r in PIN and r in c1:
                x, y, z = c1[r]
                w.writerow([f"q_{r}", resname[r], r, f"{x:.3f}", f"{y:.3f}", f"{z:.3f}", "", "", ""])
                filled += 1
            else:
                w.writerow([f"q_{r}", resname.get(r, "N"), r, "", "", "", "", "", ""])
    return filled, n


def build(arm, contacts, tpl_csv):
    d = f"{OUT}/{arm}"
    os.makedirs(d, exist_ok=True)
    for name, tgt in [("A.a3m", f"{CAMP}/MSA/M1439_A.a3m"),
                      ("A.MSA.fasta", f"{CAMP}/MSA/M1439_A.a3m"),
                      ("B.a3m", f"{CAMP}/fleet_inputs/M1439_expert/B.a3m"),
                      ("B.MSA.fasta", f"{CAMP}/fleet_inputs/M1439_expert/B.a3m")]:
        p = f"{d}/{name}"
        if os.path.islink(p) or os.path.exists(p):
            os.remove(p)
        os.symlink(tgt, p)
    shutil.copy(tpl_csv, f"{d}/A.templates.csv")

    spec = json.load(open(f"{SRC_IN}/bare_input.json"))
    cond = spec[0]["conditioning"]
    cond["template_cif"] = PROT_CIF
    cond["template_chain_mapping"] = {"B": "B"}
    cond["template_residue_offset"] = {"B": 0}
    cond["template_unified_slot"] = False
    pairs = []
    for c in contacts:
        if len(c) == 5:
            ci, ri, cj, rj, w = c
        else:
            ri, rj, w = c
            ci, cj = "A", "B"
        pairs.append({"chain_i": ci, "res_i": ri, "chain_j": cj, "res_j": rj, "weight": w})
    if pairs:
        cond["contact_pairs"] = pairs
    else:
        cond.pop("contact_pairs", None)
    json.dump(spec, open(f"{d}/bare_input.json", "w"), indent=1)
    return d


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tpl = f"{OUT}/core_pin.templates.csv"
    filled, n = core_template(REF, tpl)
    print(f"core-pin template: {filled}/{n} residues pinned ({100*filled/n:.0f}%), "
          f"free = 1-24, 102-165, 289-372")
    for arm, contacts in ARMS.items():
        d = build(arm, contacts, tpl)
        cs = ", ".join(
            f"RNA{c[1]}<->RNA{c[3]}(w{c[4]})" if len(c) == 5 else f"RNA{c[0]}<->prot{c[1]}(w{c[2]})"
            for c in contacts) or "NONE"
        print(f"  {arm:10s} -> {d}   contacts: {cs}")
