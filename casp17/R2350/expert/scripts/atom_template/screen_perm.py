#!/usr/bin/env python3
"""Screen the 8-cell permutation sweep (atom_template/perm_out) for bulged-U229 + receptor-correct.
Reuses screen_u229_bulge.worker; reports per-cell stats + the bulged-RC candidates. N3-SASA (biotite,
deterministic) is the primary bulge gate; DSSR recall is cross-checked manually on finalists."""
import sys, os, glob, csv, math
sys.path.insert(0, os.path.dirname(__file__))
import screen_u229_bulge as S
from multiprocessing import Pool
from collections import defaultdict

PERM = "$NUCLEO_REPO/projects/CAMPAIGN/atom_template/perm_out"
OUT = os.path.join(S.OUT, "u229_screen_perm.tsv")

def cell_of(p):
    return p.split("/perm_out/")[1].split("/")[0] if "/perm_out/" in p else "?"
def f(x):
    try: return float(x)
    except: return float("nan")

def main():
    pdbs = sorted(glob.glob(os.path.join(PERM, "*", "**", "predictions", "*sample_*.pdb"), recursive=True))
    print(f"perm pool: {len(pdbs)} predictions")
    with Pool(32) as pool:
        rows = pool.map(S.worker, pdbs)
    for r in rows:
        if r[0] != "ERR": r[0] = cell_of(r[-1])
    hdr = ["cell","ckpt","seed","sample","plddt","gpde","ptm","ranking_score",
           "aa_recep_rmsd","u229_paired","u229_partners","u229_n3_sasa","bp_recall","bp_spurious_229","class","pdb"]
    with open(OUT,"w") as fh:
        fh.write("\t".join(hdr)+"\n")
        for r in rows: fh.write("\t".join(str(x) for x in r)+"\n")

    bycell = defaultdict(list)
    for r in rows:
        if r[0] != "ERR": bycell[r[0]].append(r)
    print(f"\n{'cell':24s}{'n':>3} {'medAARM':>8}{'minAARM':>8} {'#N3>=6':>7}{'#bulged-RC':>11}{'medPLDDT':>9}")
    order = sorted(bycell, key=lambda c:(int(c.split('_')[1][3]),int(c.split('_')[2][3]),int(c.split('_')[3][4])))
    for c in order:
        rs = bycell[c]
        aarm = sorted(f(r[8]) for r in rs if not math.isnan(f(r[8])))
        n3hi = [r for r in rs if f(r[11])>=6]
        # bulged-RC: N3>=6 (crystal-cal), receptor-correct aarm<3.5, no spurious WC@229
        brc = [r for r in rs if f(r[11])>=6 and f(r[8])<3.5 and f(r[13])==0]
        pl = sorted(f(r[4]) for r in rs if not math.isnan(f(r[4])))
        med=lambda a: a[len(a)//2] if a else float('nan')
        print(f"  {c:22s}{len(rs):>3} {med(aarm):>8.2f}{aarm[0] if aarm else float('nan'):>8.2f} {len(n3hi):>7}{len(brc):>11}{med(pl):>9.1f}")

    # bulged candidates across all cells (N3>=6, aarm<3.5), best by aarm
    cand = [r for r in rows if r[0]!="ERR" and f(r[11])>=6 and f(r[8])<3.5]
    cand.sort(key=lambda r: f(r[8]))
    print(f"\n=== bulged candidates (N3-SASA>=6, aarm<3.5): {len(cand)} — top 20 by receptor RMSD ===")
    print(f"  {'cell':24s}{'sd/sm':7s}{'aarm':>6}{'n3sasa':>7}{'rec':>4}{'spur':>5}{'plddt':>6}")
    for r in cand[:20]:
        print(f"  {r[0]:22s}{r[2]+'/'+r[3]:7s}{r[8]:>6}{r[11]:>7}{r[12]:>4}{r[13]:>5}{r[4]:>6}")
    print("\nwrote", OUT)

if __name__ == "__main__":
    main()
