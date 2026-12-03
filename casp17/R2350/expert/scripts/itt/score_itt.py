#!/usr/bin/env python3
"""Score R2350 ITT predictions vs the SWM C7.2 prediction. Goal metrics:
  aa_recep_rmsd : all-atom receptor RMSD over the ROI (loop+receptor) to SWM   [lower=closer to SWM]
  u229_base_rmsd: RMSD of U229's base atoms to the SWM prediction AFTER superposing on the receptor
                  (excluding 229) -- i.e. is the bulged U at the right angle/position   [lower=better]
  n3_sasa       : U229 N3 solvent accessibility (SWM-pred=7.2; >~6 = bulged)
  recall        : DSSR base-pair recall over the 6 SWM-prediction receptor pairs   [/6]
  breaks        : O3'(i)-P(i+1) > 2.5 A backbone breaks
Reuses the R2350 screen (screen_u229_bulge): RMAP, REF_ATOM (SWM prediction), aa_recep_rmsd, n3_sasa, REF_PAIRS.
Usage: score_itt.py <glob...>   (one or more prediction PDBs)
"""
import sys, os, glob, subprocess, tempfile, re, time
import numpy as np
import biotite.structure.io.pdb as pdb
sys.path.insert(0, "$NUCLEO_REPO/projects/CAMPAIGN/scripts")
import screen_u229_bulge as S

REC_FIT=[203,204,205,206,207,208,209,227,228,230,231]  # receptor minus the bulge (229)
BASE=["N1","C2","N3","C4","C5","C6","O2","O4"]
DSSR=os.path.expanduser("x3dna-dssr")

def kabsch_U(P,Q):
    Pc=P-P.mean(0); Qc=Q-Q.mean(0); V,_,W=np.linalg.svd(Pc.T@Qc); d=np.sign(np.linalg.det(V@W))
    U=V@np.diag([1,1,d])@W; return U,P.mean(0),Q.mean(0)

def u229_base_rmsd(atoms):
    idx={(int(r),n):x for r,n,x in zip(atoms.res_id,atoms.atom_name,atoms.coord)}
    P,Q=[],[]
    for t in REC_FIT:
        cr=S.RMAP[t]
        names=set(n for (rr,n) in idx if rr==t) & set(n for (rr,n) in S.REF_ATOM if rr==cr)
        for n in names: P.append(idx[(t,n)]); Q.append(S.REF_ATOM[(cr,n)])
    if len(P)<10: return float("nan")
    U,Pm,Qm=kabsch_U(np.array(P),np.array(Q))
    cr=S.RMAP[229]; Pb,Qb=[],[]
    for n in BASE:
        if (229,n) in idx and (cr,n) in S.REF_ATOM: Pb.append(idx[(229,n)]); Qb.append(S.REF_ATOM[(cr,n)])
    if not Pb: return float("nan")
    Pf=(np.array(Pb)-Pm)@U+Qm
    return float(np.sqrt(((Pf-np.array(Qb))**2).sum(1).mean()))

def dssr_recall(p):
    d=tempfile.mkdtemp(); out=subprocess.run([DSSR,f"-i={p}"],cwd=d,capture_output=True,text=True).stdout
    for f in glob.glob(d+"/dssr-*"):
        try: os.remove(f)
        except OSError: pass
    try: os.rmdir(d)
    except OSError: pass
    pairs=[];inb=False
    for ln in out.splitlines():
        if re.search(r"List of \d+ base pair",ln):inb=True;continue
        if inb:
            m=re.match(r'\s*\d+\s+(\S+)\s+(\S+)\s+',ln)
            if not m:
                if ln.strip()=="" and pairs:break
                continue
            try:
                a=int(re.search(r'(-?\d+)$',m.group(1).split('.')[1]).group(1));b=int(re.search(r'(-?\d+)$',m.group(2).split('.')[1]).group(1));pairs.append(tuple(sorted((a,b))))
            except: pass
    ps=set(pairs); return sum(1 for rp in S.REF_PAIRS if rp in ps), bool([pp for pp in pairs if 229 in pp])

def breaks(atoms):
    o3={int(r):x for r,n,x in zip(atoms.res_id,atoms.atom_name,atoms.coord) if n=="O3'"}
    pp={int(r):x for r,n,x in zip(atoms.res_id,atoms.atom_name,atoms.coord) if n=="P"}
    return sum(1 for r in range(1,389) if r in o3 and (r+1) in pp and np.linalg.norm(o3[r]-pp[r+1])>2.5)

def main():
    files=[]
    for g in sys.argv[1:]: files+=sorted(glob.glob(g))
    rows=[]
    for p in files:
        a=S.load_all(p); ah=a[a.element!="H"]
        aarm=S.aa_recep_rmsd(ah); ubr=u229_base_rmsd(ah); n3=S.n3_sasa(ah,229)
        rec,paired=dssr_recall(p); time.sleep(0.8); brk=breaks(ah)
        rows.append((p,aarm,ubr,n3,rec,paired,brk))
    rows.sort(key=lambda r:(r[1] if r[1]==r[1] else 9e9))
    print(f"{'aaRMSD':>7}{'U229base':>9}{'N3':>6}{'recall':>7}{'U229':>8}{'breaks':>7}  prediction")
    for p,aarm,ubr,n3,rec,paired,brk in rows:
        tag="/".join(p.split("/")[-4:])
        print(f"{aarm:>7.2f}{ubr:>9.2f}{n3:>6.1f}{str(rec)+'/6':>7}{('paired' if paired else 'bulged'):>8}{brk:>7}  {tag}")

if __name__=="__main__":
    main()
