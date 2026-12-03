#!/usr/bin/env python3
"""Validation: does our holo prediction reproduce the 10-10 crystal mechanism —
the GTP guanine forming a Watson-Crick G.C pair to a cytosine?

WC G.C H-bonds: G.N1--C.N3, G.N2--C.O2, G.O6--C.N4 (each ~2.8-3.0 A).
For each complex prediction (RNA + GTP) we scan every RNA cytosine and count how
many of the 3 WC H-bonds are satisfied (< 3.4 A). >=2 => a WC G.C pair to that C.
Also reports Hoogsteen-edge (G.N7/O6) closest contact. Flags the 4 shipped holo ranks.
"""
import glob
import re
import numpy as np

PROJ = "$NUCLEO_REPO/projects/CAMPAIGN"
HB = 3.4  # H-bond heavy-atom cutoff

# the 4 shipped holo source PDBs (from clash/{ahs,base}_selected*.json)
SHIPPED = {
    f"{PROJ}/fleet_outputs_ahs/R2365/A1_complex_no_tpl/R2365/seed_404/predictions/R2365_seed_404_sample_0.pdb": "AHS r4 (A1)",
    f"{PROJ}/fleet_outputs_ahs_msaon/R2365/A2_complex_tpl/R2365/seed_404/predictions/R2365_seed_404_sample_0.pdb": "AHS r5 (A2)",
    f"{PROJ}/fleet_outputs_ahs_msaon/R2365/A2_complex_tpl/R2365/seed_404/predictions/R2365_seed_404_sample_2.pdb": "BASE r4 (A2)",
    f"{PROJ}/fleet_outputs_ahs_msaon/R2365/A1_complex_no_tpl/R2365/seed_505/predictions/R2365_seed_505_sample_0.pdb": "BASE r5 (A1)",
}


def atoms(pdb):
    rna = {}   # (resname,resid) -> {atomname: xyz}
    gtp = {}
    for l in open(pdb):
        if not l.startswith(("ATOM", "HETATM")):
            continue
        nm = l[12:16].strip(); res = l[17:20].strip(); rid = l[22:26].strip()
        xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        if res == "GTP":
            gtp[nm] = xyz
        else:
            rna.setdefault((res, rid), {})[nm] = xyz
    return rna, gtp


def d(a, b):
    return float(np.linalg.norm(a - b))


def wc_pair(pdb):
    rna, gtp = atoms(pdb)
    if not all(k in gtp for k in ("N1", "N2", "O6")):
        return None
    best = None  # (n_hbonds, cyt_resid, dists)
    for (res, rid), at in rna.items():
        if res != "C":
            continue
        if not all(k in at for k in ("N3", "O2", "N4")):
            continue
        d1 = d(gtp["N1"], at["N3"])
        d2 = d(gtp["N2"], at["O2"])
        d3 = d(gtp["O6"], at["N4"])
        n = sum(x < HB for x in (d1, d2, d3))
        if best is None or n > best[0] or (n == best[0] and min(d1, d2, d3) < min(best[2])):
            best = (n, rid, (d1, d2, d3))
    # Hoogsteen edge: closest RNA N/O to G.N7 / G.O6
    hoog = 9e9
    for at in rna.values():
        for nm, xyz in at.items():
            if nm[0] in ("N", "O"):
                hoog = min(hoog, d(gtp["N7"], xyz) if "N7" in gtp else 9e9)
    return best, hoog


def main():
    files = sorted(set(
        glob.glob(f"{PROJ}/fleet_outputs_ahs_msaon/R2365/A1_complex_no_tpl/R2365/seed_*/predictions/*_sample_*.pdb") +
        glob.glob(f"{PROJ}/fleet_outputs_ahs_msaon/R2365/A2_complex_tpl/R2365/seed_*/predictions/*_sample_*.pdb") +
        glob.glob(f"{PROJ}/fleet_outputs_ahs/R2365/A1_complex_no_tpl/R2365/seed_*/predictions/*_sample_*.pdb") +
        glob.glob(f"{PROJ}/fleet_outputs_ahs/R2365/A2_complex_tpl/R2365/seed_*/predictions/*_sample_*.pdb")
    ))
    print(f"scanning {len(files)} holo predictions for a GTP-guanine.C Watson-Crick pair "
          f"(>=2 of 3 H-bonds < {HB} A)\n")
    formed = 0; cyt_counts = {}
    print(f"{'prediction':<60} {'WC?':>4} {'cyt':>4} {'G.N1-C.N3/G.N2-C.O2/G.O6-C.N4':>32}")
    for f in files:
        r = wc_pair(f)
        if r is None:
            continue
        best, hoog = r
        n, rid, (d1, d2, d3) = best
        is_wc = n >= 2
        formed += is_wc
        if is_wc:
            cyt_counts[rid] = cyt_counts.get(rid, 0) + 1
        tag = ""
        for sp, lbl in SHIPPED.items():
            if f == sp:
                tag = "  <== " + lbl
        mck = re.search(r'/(A\d_complex[^/]*)/R2365/seed', f)
        ck = (mck.group(1) if mck else "?").replace("_complex", "")
        pool = "ON" if "msaon" in f else "OFF"
        lbl = f.split("/")[-1].replace("R2365_", "").replace(".pdb", "")
        mark = "YES" if is_wc else f"no({n})"
        if is_wc or tag:
            print(f"{pool+'/'+ck+'/'+lbl:<46} {mark:>4} {('C'+rid) if is_wc else '-':>4} "
                  f"{d1:>6.2f}/{d2:>6.2f}/{d3:>6.2f}{tag}")
    print(f"\n=== {formed}/{len(files)} holo predictions form a GTP-guanine.C WC pair ===")
    print(f"  cytosine partners (C resid -> # preds): "
          f"{sorted(cyt_counts.items(), key=lambda x:-x[1])}")


if __name__ == "__main__":
    main()
