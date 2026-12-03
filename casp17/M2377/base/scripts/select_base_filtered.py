#!/usr/bin/env python3
"""Quality-gated BASE top-5 selection for M1377.

pLDDT alone let through structurally-bad predictions (a backbone chain break;
asymmetric RNA-arm placement). This selector FILTERS those out first, then takes
top-5 by pLDDT among the survivors.

Gates (per prediction):
  - no backbone CHAIN BREAK: every consecutive in-chain residue pair has an intact
    bond — protein C(i)->N(i+1) and RNA O3'(i)->P(i+1) both < BREAK_MAX (2.5 A;
    real bonds are ~1.3-1.6 A).
  - C2 SYMMETRIC: protein A->B Kabsch fit is a ~180 deg two-fold AND the same
    transform maps aptamer-arm-1 onto arm-2 within SYM_MAX (asymmetric arms score
    80-110 A; symmetric <6 A).

Usage:
  python3 select_base_filtered.py --pool fleet_outputs_base_prod \
      --stage submissions/base_staging --max-per-seed 2
"""
from __future__ import annotations
import argparse, glob, json, os, re, shutil
from pathlib import Path
import numpy as np
import gemmi

PROJ = Path("projects/CAMPAIGN")
BREAK_MAX = 2.5
SYM_MAX = 15.0
ANGLE_LO, ANGLE_HI = 165.0, 195.0
APT1 = (57, 79); APT2 = (194, 216)


def variant_of(p):
    return "tok" if "_tok" in p else ("atom" if "_atom" in p else "?")


def kabsch(P, Q):
    Pc = P - P.mean(0); Qc = Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    t = Q.mean(0) - R @ P.mean(0)
    return R, t


def analyze(pdb):
    """Return dict with break_count, dock_sym_rmsd, angle."""
    m = gemmi.read_structure(pdb)[0]
    prot_ca = {}    # chain -> {res: CA xyz}
    bb = {}         # chain -> {res: {atomname: xyz}}
    rna_c1 = {}     # res -> C1' xyz
    is_prot = {}
    for ch in m:
        t0 = gemmi.find_tabulated_residue(ch[0].name)
        p = bool(t0 and t0.is_amino_acid())
        is_prot[ch.name] = p
        for r in ch:
            d = {a.name: np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r}
            bb.setdefault(ch.name, {})[r.seqid.num] = d
            if p and "CA" in d:
                prot_ca.setdefault(ch.name, {})[r.seqid.num] = d["CA"]
            if not p and "C1'" in d:
                rna_c1[r.seqid.num] = d["C1'"]

    # chain breaks
    breaks = 0
    for ch, resmap in bb.items():
        nums = sorted(resmap)
        for a, b in zip(nums, nums[1:]):
            if b != a + 1:
                continue  # gap in numbering, not a modeled bond
            d_a, d_b = resmap[a], resmap[b]
            if is_prot[ch]:
                if "C" in d_a and "N" in d_b and np.linalg.norm(d_a["C"] - d_b["N"]) > BREAK_MAX:
                    breaks += 1
            else:
                if "O3'" in d_a and "P" in d_b and np.linalg.norm(d_a["O3'"] - d_b["P"]) > BREAK_MAX:
                    breaks += 1

    # symmetry
    chains = sorted(prot_ca)
    dock_sym = float("nan"); angle = float("nan")
    if len(chains) >= 2:
        cA, cB = chains[0], chains[1]
        common = sorted(set(prot_ca[cA]) & set(prot_ca[cB]))
        if common:
            P = np.array([prot_ca[cA][r] for r in common])
            Q = np.array([prot_ca[cB][r] for r in common])
            R, t = kabsch(P, Q)
            angle = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
            k = min(APT1[1] - APT1[0], APT2[1] - APT2[0])
            p1, p2 = [], []
            for j in range(k + 1):
                n1, n2 = APT1[0] + j, APT2[0] + j
                if n1 in rna_c1 and n2 in rna_c1:
                    p1.append(rna_c1[n1]); p2.append(rna_c1[n2])
            if p1:
                p1 = np.array(p1); p2 = np.array(p2)
                mapped = (R @ p1.T).T + t
                dock_sym = float(np.sqrt(((mapped - p2) ** 2).sum(1).mean()))
    return {"breaks": breaks, "dock_sym": dock_sym, "angle": angle}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="fleet_outputs_base_prod")
    ap.add_argument("--stage", default="submissions/base_staging")
    ap.add_argument("--max-per-seed", type=int, default=2)
    a = ap.parse_args()

    preds = sorted(glob.glob(str(PROJ / a.pool / "*/*/*/predictions/*_sample_*.pdb")))
    rows = []
    for p in preds:
        mo = re.search(r"seed_(\d+).*sample_(\d+)\.pdb$", os.path.basename(p))
        seed, samp = (mo.group(1), mo.group(2)) if mo else ("?", "?")
        jf = p.replace("_sample_", "_summary_confidence_sample_").replace(".pdb", ".json")
        try:
            plddt = float(json.load(open(jf))["plddt"])
        except Exception:
            plddt = float("nan")
        g = analyze(p)
        passed = (g["breaks"] == 0 and not np.isnan(g["dock_sym"]) and g["dock_sym"] <= SYM_MAX
                  and ANGLE_LO <= g["angle"] <= ANGLE_HI)
        rows.append({"plddt": plddt, "variant": variant_of(p), "seed": seed, "sample": samp,
                     "breaks": g["breaks"], "dock_sym": g["dock_sym"], "angle": g["angle"],
                     "pass": passed, "path": p})

    survivors = [r for r in rows if r["pass"]]
    survivors.sort(key=lambda r: -r["plddt"])
    n_break = sum(1 for r in rows if r["breaks"] > 0)
    n_asym = sum(1 for r in rows if r["pass"] is False and r["breaks"] == 0)
    print(f"pool={len(rows)}  failed_chain_break={n_break}  failed_asymmetry={n_asym}  "
          f"survivors={len(survivors)}")

    chosen, seed_count = [], {}
    for r in survivors:
        if a.max_per_seed and seed_count.get(r["seed"], 0) >= a.max_per_seed:
            continue
        chosen.append(r); seed_count[r["seed"]] = seed_count.get(r["seed"], 0) + 1
        if len(chosen) == 5:
            break

    print(f"{'rk':3s} {'var':4s} {'seed':5s} {'smp':3s} {'pLDDT':>6s} {'brk':>3s} {'dockSym':>7s} {'angle':>6s}")
    for i, r in enumerate(chosen, 1):
        print(f"{i:<3d} {r['variant']:4s} {r['seed']:5s} {r['sample']:3s} {r['plddt']:6.2f} "
              f"{r['breaks']:3d} {r['dock_sym']:7.2f} {r['angle']:6.1f}")
    if len(chosen) < 5:
        print(f"[WARN] only {len(chosen)} survivors after per-seed cap — relax --max-per-seed")

    stage = PROJ / a.stage
    stage.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(chosen, 1):
        shutil.copy(r["path"], stage / f"rank_{i:02d}_pdb.pdb")
    (stage / "selection_manifest.tsv").write_text(
        "rank\tvariant\tseed\tsample\tplddt\tbreaks\tdock_sym\tangle\tsource\n" +
        "".join(f"{i}\t{r['variant']}\t{r['seed']}\t{r['sample']}\t{r['plddt']:.3f}\t{r['breaks']}\t"
                f"{r['dock_sym']:.3f}\t{r['angle']:.2f}\t{r['path']}\n" for i, r in enumerate(chosen, 1)))
    print(f"staged {len(chosen)} -> {stage}/ (+ selection_manifest.tsv)")


if __name__ == "__main__":
    main()
