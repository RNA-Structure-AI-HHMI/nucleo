#!/usr/bin/env python3
"""Score the free-(-1A) pool (freeA + freeA_N4in) for the two expert-feedback hedges:
  Hedge B    = extrahelical -1A (solvent-flipped) WITH the drug still docked
  Hedge A+B  = extrahelical -1A + N4-inward triazine flip, drug docked
Per member: -1A extrahelicity (radial from the flanking base-pair axis) + base burial
(validated: extrahelical = radial>6 AND burial<30), triazine flip (closest ring N to -1A),
drug-dock quality (R2 C12->U1 C10/C11, R3 N2->C11 phosphate, lig min-dist to pocket),
ligand-polymer clash, mean pLDDT. Pred frame: A=U1, B=5'SS(-1A=B:3), M=ligand."""
import gemmi, glob, numpy as np, json, sys
ADE=('N9','C8','N7','C5','C6','N6','N1','C2','N3','C4')
POOL="projects/CAMPAIGN/fleet_outputs_grid"
def atoms(path, keep=('A','B','M')):
    """fast text-parse; keep only the pocket chains (U1=A, 5'SS=B, ligand=M)."""
    d={}; bfacs=[]
    for ln in open(path):
        if ln[:6].strip() not in ("ATOM","HETATM") or len(ln)<66: continue
        ch=ln[21]; el=ln[76:78].strip()
        bf=float(ln[60:66]); bfacs.append(bf)
        if ch not in keep or el=='H': continue
        an=ln[12:16].strip(); resn=int(ln[22:26])
        d[(ch,resn,an)]=(np.array([float(ln[30:38]),float(ln[38:46]),float(ln[46:54])]),bf)
    return d, (float(np.mean(bfacs)) if bfacs else 0.0)
def pos(d,c,n,an):
    v=d.get((c,n,an)); return v[0] if v else None
def cen(d,c,n,names):
    p=[v for (cc,nn,a),(v,b) in d.items() if cc==c and nn==n and a in names]; return np.mean(p,0) if p else None
def radial(d):
    a=cen(d,'B',3,ADE); mids=[]
    for c1a,n1,c1b,n2 in (('B',2,'A',11),('B',4,'A',10)):
        p=pos(d,c1a,n1,"C1'"); q=pos(d,c1b,n2,"C1'")
        if p is not None and q is not None: mids.append((p+q)/2)
    if a is None or len(mids)<2: return None
    mids=np.array(mids); ax=mids[1]-mids[0]; ax/=np.linalg.norm(ax)+1e-9; v=a-mids.mean(0)
    return float(np.linalg.norm(v-np.dot(v,ax)*ax))
def burial(d):
    base=[v for (c,n,a),(v,b) in d.items() if c=='B' and n==3 and a in ADE]
    other=[v for (c,n,a),(v,b) in d.items() if not (c=='B' and n==3)]
    return sum(1 for x in base for o in other if np.linalg.norm(x-o)<4.0) if base else None
def flip(d):
    edge=[v for (c,n,a),(v,b) in d.items() if c=='B' and n==3 and a in ('N6','N7','N1')]
    dd={nm:min(np.linalg.norm(pos(d,'M',1,nm)-e) for e in edge) for nm in ('N3','N4','N5')
        if pos(d,'M',1,nm) is not None and edge}
    return (min(dd,key=dd.get), dd) if dd else (None,{})
def dock(d):
    L=[v for (c,n,a),(v,b) in d.items() if c=='M']
    # R2: C12 -> U1 C10/C11 base ; R3: N2 -> C11 phosphate ; lig->pocket min
    def mind(atomj, tgt):
        pj=pos(d,'M',1,atomj); T=[v for (c,n,a),(v,b) in d.items() if (c,n) in tgt]
        return float(min(np.linalg.norm(pj-t) for t in T)) if pj is not None and T else None
    r2=mind('C12',{('A',10),('A',11)}); r3=mind('N2',{('A',11)})  # crude; phosphate check below
    r3p=None
    pj=pos(d,'M',1,'N2'); ph=[pos(d,'A',11,x) for x in ('P','OP1','OP2') if pos(d,'A',11,x) is not None]
    if pj is not None and ph: r3p=float(min(np.linalg.norm(pj-x) for x in ph))
    P=[v for (c,n,a),(v,b) in d.items() if c!='M']
    ligmin=float(min(np.linalg.norm(l-p) for l in L for p in P)) if L and P else None
    clash=sum(1 for l in L for p in P if np.linalg.norm(l-p)<2.0)
    return r2,r3p,ligmin,clash
rows=[]
for cell in ("freeA","freeA_N4in"):
    for p in glob.glob(f"{POOL}/{cell}/M2415/*/predictions/*.pdb"):
        try: d,plddt=atoms(p)
        except Exception: continue
        r=radial(d); b=burial(d)
        if r is None or b is None: continue
        fl,_=flip(d); r2,r3,lm,cl=dock(d)
        extra = (r>6 and b<30)
        rows.append(dict(cell=cell, file=p.split('/')[-3]+'/'+p.split('/')[-1],
                         radial=round(r,1), burial=b, extrahelical=extra, flipN=fl,
                         R2=round(r2,1) if r2 else None, R3=round(r3,1) if r3 else None,
                         ligmin=round(lm,1) if lm else None, clash=cl, plddt=round(plddt,0)))
json.dump(rows, open("projects/CAMPAIGN/iterations/iter02_feedback_hedges/work/pool_scored.json","w"), indent=1)
n=len(rows); nex=sum(r['extrahelical'] for r in rows)
print(f"scored {n} free-(-1A) predictions; {nex} extrahelical (radial>6 & burial<30)")
# docked = drug still in pocket (R2<5 wedge kept, lig not ejected)
def docked(r): return r['R2'] is not None and r['R2']<6 and r['ligmin'] is not None and r['ligmin']<2.5
# Hedge B: extrahelical + docked, rank by pLDDT then low clash
B=[r for r in rows if r['extrahelical'] and docked(r)]
B.sort(key=lambda r:(-r['plddt'], r['clash']))
print(f"\n=== Hedge B candidates (extrahelical + drug docked): {len(B)} ===")
for r in B[:5]: print("  ",r['cell'],r['file'],"radial",r['radial'],"burial",r['burial'],"R2",r['R2'],"R3",r['R3'],"lig",r['ligmin'],"clash",r['clash'],"pLDDT",r['plddt'])
# Hedge A+B: extrahelical + N4-inward + docked
AB=[r for r in B if r['flipN']=='N4']
AB.sort(key=lambda r:(-r['plddt'], r['clash']))
print(f"\n=== Hedge A+B candidates (extrahelical + N4-flip + docked): {len(AB)} ===")
for r in AB[:5]: print("  ",r['cell'],r['file'],"radial",r['radial'],"burial",r['burial'],"flipN",r['flipN'],"R2",r['R2'],"R3",r['R3'],"clash",r['clash'],"pLDDT",r['plddt'])
