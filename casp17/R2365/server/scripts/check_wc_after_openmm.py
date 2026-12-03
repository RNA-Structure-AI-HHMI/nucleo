#!/usr/bin/env python3
"""Did the GTP-guanine.C Watson-Crick pair survive OpenMM (GTP is stripped before relax)?

For each WC holo rank: Kabsch-superpose the shipped (post-OpenMM, RNA-only) structure
onto its raw prediction using RNA C1' atoms, then re-measure the WC H-bonds between the
RAW GTP (frozen in the raw frame) and the post-OpenMM cytosine WC edge. If the cytosine
stayed positioned, the pair is retained.
"""
import numpy as np

PROJ = "$NUCLEO_REPO/projects/CAMPAIGN"
CASES = [
    ("rank4 (C46)", "C", "46",
     f"{PROJ}/fleet_outputs_ahs/R2365/A1_complex_no_tpl/R2365/seed_606/predictions/R2365_seed_606_sample_4.pdb",
     f"{PROJ}/openmm/ahs_r34iter500/rank_04_pdb.openmm.full.pdb"),
    ("rank5 (C42)", "C", "42",
     f"{PROJ}/fleet_outputs_ahs_msaon/R2365/A2_complex_tpl/R2365/seed_505/predictions/R2365_seed_505_sample_3.pdb",
     f"{PROJ}/openmm/ahs_full/rank_05_pdb.openmm.pdb"),
]


def load(pdb):
    rna_c1 = {}     # resid -> C1' xyz (for superposition)
    res = {}        # (resname,resid) -> {atom: xyz}
    gtp = {}
    for l in open(pdb):
        if not l.startswith(("ATOM", "HETATM")):
            continue
        nm = l[12:16].strip(); rn = l[17:20].strip(); rid = l[22:26].strip()
        xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        if rn == "GTP":
            gtp[nm] = xyz
        else:
            res.setdefault((rn, rid), {})[nm] = xyz
            if nm == "C1'":
                rna_c1[rid] = xyz
    return rna_c1, res, gtp


def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    V, S, Wt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Wt.T @ V.T))
    R = Wt.T @ np.diag([1, 1, d]) @ V.T
    return R, P.mean(0), Q.mean(0)


def main():
    for label, cn, crid, rawp, shipp in CASES:
        rc_raw, res_raw, gtp = load(rawp)
        rc_shp, res_shp, _ = load(shipp)
        common = sorted(set(rc_raw) & set(rc_shp), key=int)
        P = np.array([rc_shp[r] for r in common])   # post-OpenMM
        Q = np.array([rc_raw[r] for r in common])   # raw
        R, Pm, Qm = kabsch(P, Q)
        rmsd = np.sqrt(((((P - Pm) @ R) + Qm - Q) ** 2).sum(1).mean())

        def xform(v):
            return ((v - Pm) @ R) + Qm

        cyt_raw = res_raw.get((cn, crid), {})
        cyt_shp = res_shp.get((cn, crid), {})
        print(f"\n=== {label} ===  RNA C1' superposition RMSD (raw<-post) = {rmsd:.2f} A")
        edges = [("N1", "N3"), ("N2", "O2"), ("O6", "N4")]
        print(f"  H-bond            raw(A)   post-OpenMM(A)")
        for g, c in edges:
            if g in gtp and c in cyt_raw and c in cyt_shp:
                d_raw = np.linalg.norm(gtp[g] - cyt_raw[c])
                d_post = np.linalg.norm(gtp[g] - xform(cyt_shp[c]))
                flag = "OK" if d_post < 3.6 else ("~" if d_post < 4.2 else "LOST")
                print(f"  G.{g:<2}-C{crid}.{c:<2}   {d_raw:7.2f}   {d_post:7.2f}   {flag}")
        # cytosine WC-edge displacement raw->post
        disp = [np.linalg.norm(cyt_raw[a] - xform(cyt_shp[a])) for a in ("N3", "O2", "N4")
                if a in cyt_raw and a in cyt_shp]
        if disp:
            print(f"  C{crid} WC-edge atom displacement (raw->post): "
                  f"mean {np.mean(disp):.2f} A, max {np.max(disp):.2f} A")


if __name__ == "__main__":
    main()
