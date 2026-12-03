#!/usr/bin/env python3
"""Find DISTINCT receptor base-pairing patterns across all R2351 pools (fleet permutation + diverse + ITT +
MassiveFold), to fill the expert's ask: keep <=2 of the 7 reviewed, add 3 with diverse base-pairing.
Per model: U227 N3-SASA (bulge state), aaRMSD to SWM-R1, breaks, and a canonical receptor-BP SIGNATURE =
the frozenset of formed pairs among the receptor/TLR core (loop 129-132 + receptor 203-208/226-231), which
captures the docking register + platform + bulge state. Clusters by signature; reports distinct classes with a
clean representative + metrics. DSSR-free fingerprint (scales). Usage: bp_cluster.py
"""
import os, glob, sys
from multiprocessing import Pool
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "$NUCLEO_REPO/projects/CAMPAIGN/scripts")
import screen_bulge as S

BASE_ATOMS = {"N1", "N2", "N3", "N4", "N6", "N7", "O2", "O4", "O6"}
# CORE receptor/TLR residues only (no flanks) -> the signature is the receptor architecture
CORE = [129, 130, 131, 132] + [203, 204, 205, 206, 207, 208] + [226, 227, 228, 229, 230, 231]
CUT = 3.3
CORR = "$NUCLEO_REPO/projects/CAMPAIGN"
EXP = "$NUCLEO_REPO/projects/CAMPAIGN"
MFD = "$MASSIVEFOLD_DIR/R2351_rescore/R2351_all_cifs"

def sig(atoms):
    base = {}
    for r, n, x in zip(atoms.res_id, atoms.atom_name, atoms.coord):
        ri = int(r)
        if ri in CORE and n in BASE_ATOMS:
            base.setdefault(ri, []).append(x)
    base = {k: np.array(v) for k, v in base.items() if v}
    res = sorted(base); pairs = []
    for i in range(len(res)):
        for j in range(i + 1, len(res)):
            a, b = res[i], res[j]
            if b - a < 2: continue
            if np.linalg.norm(base[a][:, None] - base[b][None], axis=-1).min() < CUT:
                pairs.append((a, b))
    return frozenset(pairs)

def work(p):
    try:
        a = S.load_all(p); ah = a[a.element != "H"]
        return (p, round(S.n3_sasa(ah, 227), 1), round(S.aa_recep_rmsd(ah), 2), sig(ah))
    except Exception:
        return None

def pool_files():
    fs = []
    fs += [(p, "PERM") for p in glob.glob(f"{CORR}/atom_template/perm_out/*/*/seed_*/predictions/*sample*.pdb")]
    fs += [(p, "DIVERSE") for p in glob.glob(f"{EXP}/fleet_outputs_expert/diverse_msaon/R2351/A*/R2351/seed_*/predictions/*.pdb")]
    fs += [(p, "ITT") for p in glob.glob(f"{CORR}/20260608_R2351_itt/outputs/infer/*/R2351/seed_*/predictions/*sample*.pdb")]
    return fs

def main():
    files = pool_files()
    print(f"fingerprinting {len(files)} fleet models + sampling MassiveFold ...")
    # subsample MF (8040 is huge + mostly one cluster); take a stratified 1500 by file order
    mf = sorted(glob.glob(f"{MFD}/*.cif"))[::5]  # ~1600
    allf = [p for p, _ in files] + mf
    src = {p: s for p, s in files}
    for p in mf: src[p] = "MF"
    with Pool(40) as pool:
        rows = [r for r in pool.map(work, allf, chunksize=8) if r]
    # cluster by signature
    clusters = defaultdict(list)
    for p, n3, rm, s in rows:
        clusters[s].append((p, n3, rm, src[p]))
    order = sorted(clusters.items(), key=lambda kv: -len(kv[1]))
    print(f"\n{len(rows)} models scored; {len(clusters)} distinct receptor-BP signatures.")
    print(f"{'cluster':>7}{'n':>6}{'bulged%':>8}{'srcs':>22}  best-rep (aaRMSD,N3)  signature_size")
    out = open(f"{CORR}/bp_clusters.tsv", "w")
    out.write("cluster\tn\tbulged_frac\tbest_rep\tbest_aaRMSD\tbest_N3\tsrc_counts\tsig_size\tsignature\n")
    for ci, (s, members) in enumerate(order):
        bulged = np.mean([1 if m[1] > 6 else 0 for m in members])
        srcc = Counter(m[3] for m in members)
        clean = sorted(members, key=lambda m: m[2])  # by aaRMSD
        rep = clean[0]
        print(f"{ci:>7}{len(members):>6}{bulged*100:>7.0f}%{str(dict(srcc)):>22}  {os.path.basename(rep[0])[:24]} ({rep[2]:.2f},{rep[1]:.1f})  {len(s)}")
        out.write(f"{ci}\t{len(members)}\t{bulged:.2f}\t{rep[0]}\t{rep[2]}\t{rep[1]}\t{dict(srcc)}\t{len(s)}\t{sorted(s)}\n")
    out.close()
    print(f"\nwrote {CORR}/bp_clusters.tsv")

if __name__ == "__main__":
    main()
