#!/usr/bin/env python3
"""Full protein-fold QC vs the I-AniI reference (1P8K chain Z, query frame): TM + RMSD (USalign) +
CA-lDDT (direct, 1:1 by resid). High TM should corroborate low RMSD + high LDDT.

Usage: score_protein_full.py <pred1.pdb> [pred2 ...]   (protein chain = B; ref = ref_prot_queryframe.pdb)
"""
import sys, os, subprocess, re, tempfile
import numpy as np

P = "$NUCLEO_REPO/projects/CAMPAIGN"
USALIGN = "$MAMBA_ROOT_PREFIX/envs/nucleo/bin/USalign"
REF = f"{P}/templates_src/ref_prot_queryframe.pdb"

def ca_coords(pdb, chain):
    """{resid: (x,y,z)} for CA atoms of `chain`."""
    d = {}
    with open(pdb) as f:
        for ln in f:
            if ln.startswith("ATOM") and ln[21] == chain and ln[12:16].strip() == "CA":
                d[int(ln[22:26])] = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
    return d

def extract_chain(pdb, chain):
    fd, o = tempfile.mkstemp(suffix=".pdb"); os.close(fd); n = 0
    with open(pdb) as f, open(o, "w") as w:
        for ln in f:
            if ln.startswith(("ATOM", "HETATM")) and ln[21] == chain: w.write(ln); n += 1
        w.write("END\n")
    return o if n else None

def tm_rmsd(pred_chain_pdb):
    r = subprocess.run([USALIGN, pred_chain_pdb, REF], capture_output=True, text=True, timeout=180)
    tm = re.findall(r"TM-score=\s*([0-9.]+)\s*\(normalized by length of Structure_2", r.stdout)
    rmsd = re.findall(r"RMSD=\s*([0-9.]+)", r.stdout)
    return (float(tm[0]) if tm else None, float(rmsd[0]) if rmsd else None)

def ca_lddt(pred, chain="B", R0=15.0, thr=(0.5, 1.0, 2.0, 4.0)):
    """CA-lDDT of pred chain vs REF, matched 1:1 by resid (query numbering)."""
    m = ca_coords(pred, chain); ref = ca_coords(REF, "B")
    common = sorted(set(m) & set(ref))
    if len(common) < 3: return None
    M = np.array([m[i] for i in common]); Rf = np.array([ref[i] for i in common])
    dM = np.linalg.norm(M[:, None] - M[None], axis=-1)
    dR = np.linalg.norm(Rf[:, None] - Rf[None], axis=-1)
    mask = (dR < R0) & ~np.eye(len(common), dtype=bool)
    if mask.sum() == 0: return None
    diff = np.abs(dM - dR)
    return float(np.mean([(diff[mask] < t).mean() for t in thr]))

if __name__ == "__main__":
    print(f"ref = ref_prot_queryframe.pdb (1P8K Z, 254 CA) | pred protein chain B")
    print(f"{'pred':52} {'TM':>6} {'RMSD':>6} {'CA-lDDT':>8}")
    for p in sys.argv[1:]:
        cp = extract_chain(p, "B")
        tm, rmsd = tm_rmsd(cp) if cp else (None, None)
        if cp: os.remove(cp)
        ld = ca_lddt(p, "B")
        tag = "/".join(p.split("/")[-4:-1]) if "pool" in p else os.path.basename(p)
        def fmt(x, f): return (f % x) if x is not None else "  n/a"
        print(f"{tag:52} {fmt(tm,'%6.3f')} {fmt(rmsd,'%6.2f')} {fmt(ld,'%8.3f')}")
