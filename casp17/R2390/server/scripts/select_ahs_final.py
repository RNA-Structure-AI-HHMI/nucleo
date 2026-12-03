#!/usr/bin/env python3
"""Final AHS top-5 for R2390: a PK-REGISTER + NMN-POSE hedge.

Background (WORKING_LOG 'PK register validation'): every confident model sequesters the 3'
RBS via a pseudoknot, but in one of two registers:
  - natural (model's own, expReg=0): ~10-15::28-34, HIGHER pLDDT + TM-to-native (the crystal
    8HB8 core) -> the model's best estimate.
  - expert (forced, expReg=1): 7-11::30-34, supported by rMSA covariation + the crystal-analog
    topology + the domain expert -> the mechanism hedge.
Neither dominates, so AHS hedges the register and the (least-determined) NMN binding pose.

AHS (5): 2 natural high-fidelity holo (top TM-to-native, NMN-pose diverse) + 2 expert-register
forced-PK holo (NMN-pose diverse) + 1 extra register/fold-diverse holo. All NMN-pose distinct.
Reads analysis/holo_rbs_pk.json (natural-register RBS-PK + tmnat) and mechanism_score.tsv
(expert-register pk_formed). `valid` not gated (C1' junction false-positive; backbone intact).
"""
import csv, json, re, shutil, subprocess
from pathlib import Path
import numpy as np

PROJ = Path("$NUCLEO_REPO/projects/CAMPAIGN")
NMN_RING = ["N1", "C2", "C3", "C4", "C5", "C6", "C7", "O7", "N7"]


def _coords(pdb):
    rna, lig = {}, []
    for l in open(pdb):
        if not l.startswith(("ATOM", "HETATM")):
            continue
        nm = l[12:16].strip(); res = l[17:20].strip()
        xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        if res == "NMN" and nm in NMN_RING:
            lig.append(xyz)
        elif res in ("A", "C", "G", "U") and nm == "C1'":
            rna[int(l[22:26])] = xyz
    return rna, lig


def nmn_pose_disp(a, b):
    ra, la = _coords(a); rb, lb = _coords(b)
    if not la or not lb:
        return 99.0
    shared = sorted(set(ra) & set(rb))
    if len(shared) < 6:
        return 99.0
    P = np.array([ra[i] for i in shared]); Q = np.array([rb[i] for i in shared])
    Pc, Qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    ca = R @ (np.mean(la, 0) - Pc) + Qc
    return float(np.linalg.norm(ca - np.mean(lb, 0)))


def cell(pdb):
    m = re.search(r'fleet_outputs_([a-z0-9_]+)/R2390/([^/]+)/R2390/seed_(\d+)/.*?(sample_\d+)', pdb)
    return f"{m.group(1)}|{m.group(2)}|{m.group(3)}|{m.group(4)}" if m else pdb


def greedy_pose_diverse(cands, n, picked, pose_thresh=2.0):
    """take up to n cands (sorted best-first) with NMN pose distinct from all picked."""
    taken = []
    for r in cands:
        if len(taken) >= n:
            break
        if any(cell(r["pdb"]) == cell(p["pdb"]) for p in picked + taken):
            continue
        if all(nmn_pose_disp(r["pdb"], p["pdb"]) >= pose_thresh for p in picked + taken):
            taken.append(r)
    return taken


def main():
    natural = json.load(open(PROJ / "analysis" / "holo_rbs_pk.json"))  # expReg + tmnat
    # require a real NMN pocket (nad_hb>=3) so every natural pick docks the ligand
    nat = [r for r in natural if r["expert_reg"] == 0 and int(r["nad_hb"]) >= 3]
    nat.sort(key=lambda r: (-r["tmnat"], -float(r["plddt_rna"])))
    # expert-register: forced specialist pk_formed>=4 holo, by mech
    rows = list(csv.DictReader(open(PROJ / "analysis" / "mechanism_score.tsv"), delimiter="\t"))
    exp = [r for r in rows if int(float(r["pk_formed"])) >= 4 and int(float(r["holo"])) == 1
           and ("spec_pk" in r["pdb"])]
    for r in exp:
        r["plddt_rna"] = float(r["plddt_rna"]); r["nad_hb"] = int(float(r["nad_hb"]))
        r["mech"] = float(r["mech"])
    exp.sort(key=lambda r: (-r["mech"], -r["nad_hb"], -r["plddt_rna"]))

    picks = []
    # 2 natural high-fidelity, pose-diverse
    natpick = greedy_pose_diverse(nat, 2, picks)
    for r in natpick:
        r["role"] = "natural-register (best TM-to-native)"; r["reg"] = "natural"
    picks += natpick
    # 2 expert-register forced-PK, pose-diverse
    exppick = greedy_pose_diverse(exp, 2, picks)
    for r in exppick:
        r["role"] = "expert-register PK (covariation/forced)"; r["reg"] = "expert"
    picks += exppick
    # 1 extra natural, pose-diverse from the rest (register/pose diversity)
    extra = greedy_pose_diverse(nat[2:], 1, picks, pose_thresh=2.5)
    for r in extra:
        r["role"] = "natural-register diversity"; r["reg"] = "natural"
    picks += extra
    picks = picks[:5]
    # order: best natural, expert, natural, expert, extra -> interleave reg for a balanced bundle
    picks.sort(key=lambda r: (r["reg"] != "natural", -r.get("tmnat", 0), -float(r["plddt_rna"])))

    outdir = PROJ / "picks" / "ahs"
    outdir.mkdir(parents=True, exist_ok=True)
    cols = ["rank", "role", "reg", "tmnat", "rbs_pk", "nad_hb", "plddt_rna", "mech", "pdb"]
    with open(outdir.parent / "ahs_picks.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for i, r in enumerate(picks, 1):
            r["rank"] = i
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
            shutil.copy(r["pdb"], outdir / f"rank_{i:02d}_pdb.pdb")
            print(f"  rank{i} [{r['reg']:7s}] tmnat={r.get('tmnat',0):.3f} "
                  f"nad_hb={r['nad_hb']} plddt={float(r['plddt_rna']):.1f} :: {cell(r['pdb'])}")
    print(f"[ahs] {len(picks)} picks -> {outdir}")


if __name__ == "__main__":
    main()
