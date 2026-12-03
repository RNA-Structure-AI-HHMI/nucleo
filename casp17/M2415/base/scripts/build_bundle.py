#!/usr/bin/env python3
"""Build the 3 M2415 CASP bundles (BASE / AI_HHMI_SRV / AI_HHMI) from the declashed picks.
Relabels prediction chains -> CASP M-target scheme: proteins A-J, RNA U1=0 5'SS=1, ligand HETATM chain '2'.
Keeps RNA 5'-OP3, protein OXT, pLDDT B-factors; ligand resname l01, B=ligand pLDDT. PFRMAT TS / MODEL 1-5.
🚨 ligand chain-ID '2' is a BEST-GUESS (next free slot) — VERIFY vs the official M2415 template before upload."""
import os
PROJ = "projects/CAMPAIGN"
CMAP = {"A": "0", "B": "1", "C": "A", "D": "B", "E": "C", "F": "D", "G": "E",
        "H": "F", "I": "G", "J": "H", "K": "I", "L": "J", "M": "2"}   # pred chain -> CASP chain
LIG_PLDDT = 36.0
AUTHORS = {"base": "<AUTHOR code withheld>", "ai_srv": "<AUTHOR code withheld>", "ai_hhmi": "<AUTHOR code withheld>"}
SERVER_PICKS = {"base": "BASE", "ai_srv": "AHS", "ai_hhmi": "AHS"}

def relabel(ln, serial):
    src = ln[21]; rec = list(ln.rstrip("\n").ljust(80))
    rec[21] = CMAP[src]
    rec[6:11] = list(f"{serial:5d}")
    if src == "M":                     # ligand
        rec[0:6] = list("HETATM")
        rec[17:20] = list("l01")
        rec[60:66] = list(f"{LIG_PLDDT:6.2f}")
    return "".join(rec[:80]).rstrip() + "\n"

def build(key, method_file, out):
    picks = [f"{PROJ}/relaxed_restored/{SERVER_PICKS[key]}_rank{n:02d}.pdb" for n in range(1, 6)]
    method = open(method_file).read().strip()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as o:
        o.write(f"PFRMAT TS\nTARGET M2415\nAUTHOR {AUTHORS[key]}\n")
        o.write("METHOD " + method.replace("\n", "\nMETHOD ") + "\n")
        for mi, pick in enumerate(picks, 1):
            o.write(f"MODEL     {mi}\nPARENT N/A\n")
            serial = 1; lastchain = None
            for ln in open(pick):
                if not ln.startswith(("ATOM", "HETATM")) or ln[21] not in CMAP:
                    continue
                cc = CMAP[ln[21]]
                if lastchain is not None and cc != lastchain:
                    o.write("TER\n")
                o.write(relabel(ln, serial)); serial += 1; lastchain = cc
            o.write("TER\nENDMDL\n")
        o.write("END\n")
    n_models = sum(1 for l in open(out) if l.startswith("MODEL"))
    n_op3 = sum(1 for l in open(out) if l[12:16].strip() == "OP3")
    n_lig = sum(1 for l in open(out) if l.startswith("HETATM"))
    print(f"{out}: {n_models} models, OP3={n_op3} (want {n_models}), ligand HETATM lines={n_lig}")

for key in ("base", "ai_srv", "ai_hhmi"):
    mf = {"base": "method.txt.base", "ai_srv": "method.txt.ai_srv", "ai_hhmi": "method.txt.ai_hhmi"}[key]
    out = f"{PROJ}/submissions/casp_upload/M2415_DASLAB_{ {'base':'BASE','ai_srv':'AI_HHMI_SRV','ai_hhmi':'AI_HHMI'}[key] }.pdb"
    build(key, f"{PROJ}/submissions/{mf}", out)
print("\n3 bundles built. 🚨 ligand chain-ID '2' is a BEST-GUESS — verify vs official M2415 template.")
