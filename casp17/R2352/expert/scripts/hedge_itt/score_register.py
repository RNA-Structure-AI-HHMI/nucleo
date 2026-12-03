#!/usr/bin/env python3
"""For each R2352 prediction, decide which register it adopted: IC3 (current) or 11ntR (the hedge we trained for).
Superpose the model's RECEPTOR onto the common reference frame, then compare the model's LOOP position to both
the IC3-register loop and the 11ntR-register loop (both references live in the same receptor-superposed frame).
Lower loop-RMSD = the register the model adopted. Usage: score_register.py <glob...>"""
import sys, glob, numpy as np
import biotite.structure.io.pdb as pdb
AR="$NUCLEO_REPO/projects/CAMPAIGN/alt_register_hedge"
LOOP=[129,130,131,132]; RECEP=[201,202,204,205,206,207,227,228,229,230,231]
def c1(p):
    a=pdb.PDBFile.read(p).get_structure(model=1); a=a[a.element!='H']
    return {int(r):x for r,n,x in zip(a.res_id,a.atom_name,a.coord) if n=="C1'"}
ic3=c1(f"{AR}/viz_IC3_register.pdb")          # IC3-register loop+receptor (reference frame)
n11=c1(f"{AR}/template_11ntR_register.pdb")   # 11ntR-register loop+receptor (same frame)
REF_R=np.array([ic3[t] for t in RECEP])       # common receptor (reference)
def kab(P,Q):
    Pc=P-P.mean(0);Qc=Q-Q.mean(0);V,_,W=np.linalg.svd(Pc.T@Qc);d=np.sign(np.linalg.det(V@W));U=V@np.diag([1,1,d])@W
    return U,P.mean(0),Q.mean(0)
def loop_rmsd(a,b,keys): return float(np.sqrt(sum(np.sum((a[k]-b[k])**2) for k in keys)/len(keys)))
def main():
    files=[]; 
    for g in sys.argv[1:]: files+=sorted(glob.glob(g))
    print(f"{'dist_IC3':>9}{'dist_11ntR':>11}  register     prediction")
    rows=[]
    for p in files:
        try:
            m=c1(p)
            Pr=np.array([m[t] for t in RECEP]); U,Pm,Qm=kab(Pr,REF_R)
            mloop={t:(m[t]-Pm)@U+Qm for t in LOOP}        # model loop in the reference frame
            d_ic3=loop_rmsd(mloop,ic3,LOOP); d_11=loop_rmsd(mloop,n11,LOOP)
            reg='11ntR' if d_11<d_ic3 else 'IC3'
            rows.append((d_ic3,d_11,reg,p))
        except Exception: pass
    rows.sort(key=lambda r:r[1])   # by closeness to 11ntR
    for d_ic3,d_11,reg,p in rows:
        print(f"{d_ic3:>9.2f}{d_11:>11.2f}  {reg:<10}  {'/'.join(p.split('/')[-3:])}")
    n11r=sum(1 for r in rows if r[2]=='11ntR')
    print(f"\n{n11r}/{len(rows)} predictions adopted the 11ntR register; best 11ntR dist {rows[0][1]:.2f} A" if rows else "no preds")
if __name__=="__main__": main()
