#!/usr/bin/env python3
"""Build R2353 (Vc2) alternative-register templates by superposing a WT TLR onto our Vc2 receptor frame.
Backbone-only (sequence-independent). Measures the distinctness matrix (register RMSD vs 3MXH + pairwise)."""
import numpy as np, biotite.structure.io.pdbx as pdbx, biotite.structure.io.pdb as pdb, csv, os
S="$NUCLEO_REPO/projects/CAMPAIGN"
AR=f"{S}/alt_register_hedge_11ntR"
FRAME=f"{S}/review/restored/ITT_1.pdb"   # converged Vc2 (kissing 4/5, TM 0.942) = our receptor frame
LOOP=[134,135,136,137]
BB=["P","OP1","OP2","O5'","O3'","C5'","C4'","C3'","C2'","C1'","O4'","O2'"]
# R2353 -> WT maps (base-verified). insertions (no WT counterpart) simply absent from the dict.
REG={
 '11ntR': dict(cif="$NUCLEO_REPO/projects/CAMPAIGN/manual_templates/cif/9CBU.cif", chain='N',
    m={**{134:150,135:151,136:152,137:153},
       **{206:222,207:223,208:224,209:225,210:226,211:227},          # str1 (212 = insertion)
       **{233:247,234:248,235:250,236:251}}),                        # str2 (232 = insertion)
 'IC3': dict(cif="$NUCLEO_REPO/projects/CAMPAIGN/reference_structures/9K9G.cif", chain=None,
    m={**{134:56,135:57,136:58,137:59},
       **{206:206,207:207,208:208,209:209,210:210,211:211,212:212},  # str1 1:1
       **{232:221,233:222,234:223,235:224,236:225}}),                # str2 1:1
}
def load(path, chain=None):
    a=pdbx.get_structure(pdbx.CIFFile.read(path),model=1) if path.endswith('.cif') else pdb.PDBFile.read(path).get_structure(model=1)
    a=a[a.element!='H']
    if chain: a=a[a.chain_id==chain]
    return a
fr=load(FRAME); FA={(int(r),n):x for r,n,x in zip(fr.res_id,fr.atom_name,fr.coord)}
d=''
seq=list(csv.DictReader(open(f"{S}/20260608_R2353_itt/data/"+os.listdir(f"{S}/20260608_R2353_itt/data")[0]+"/seq.csv")))[0]['sequence']
def build(name, cfg):
    wt=load(cfg['cif'], cfg['chain']); WA={(int(r),n):x for r,n,x in zip(wt.res_id,wt.atom_name,wt.coord)}
    M=cfg['m']; rec=[t for t in M if t not in LOOP]
    P=np.array([WA[(M[t],"C1'")] for t in rec]); Q=np.array([FA[(t,"C1'")] for t in rec])
    Pc=P-P.mean(0);Qc=Q-Q.mean(0);V,_,W=np.linalg.svd(Pc.T@Qc);d=np.sign(np.linalg.det(V@W));U=V@np.diag([1,1,d])@W
    xf=lambda x:(x-P.mean(0))@U+Q.mean(0)
    lines=[];s=1
    for t in sorted(M):
        for n in BB:
            if (M[t],n) in WA:
                x=xf(WA[(M[t],n)]); b=seq[t-1]; an=(' '+n) if len(n)<4 else n
                lines.append(f"ATOM  {s:>5} {an:<4s}{b:>3s} A{t:>4}    {x[0]:>8.3f}{x[1]:>8.3f}{x[2]:>8.3f}  1.00  0.00          {n[0]:>2s}"); s+=1
    open(f"{AR}/template_{name}.pdb",'w').write('\n'.join(lines)+'\nEND\n')
    return {t:xf(WA[(M[t],"C1'")]) for t in M}   # C1' of loop+receptor in frame
c1={}
for name,cfg in REG.items(): c1[name]=build(name,cfg)
# 3MXH reference (the Vc2 register) C1' in the frame: it's the frame's own loop+receptor
RECall=[206,207,208,209,210,211,212,232,233,234,235,236]
c1['Vc2_ref']={t:FA[(t,"C1'")] for t in LOOP+RECall}
def reg_rmsd(a,b):  # superpose receptor C1', measure loop displacement
    rec=[t for t in (set(a)&set(b)) if t not in LOOP]; lp=[t for t in LOOP if t in a and t in b]
    P=np.array([a[t] for t in rec]); Q=np.array([b[t] for t in rec])
    Pc=P-P.mean(0);Qc=Q-Q.mean(0);V,_,W=np.linalg.svd(Pc.T@Qc);d=np.sign(np.linalg.det(V@W));U=V@np.diag([1,1,d])@W
    la=np.array([(a[t]-P.mean(0))@U+Q.mean(0) for t in lp]); lb=np.array([b[t] for t in lp])
    return float(np.sqrt(((la-lb)**2).sum(1).mean()))
keys=['Vc2_ref','11ntR','IC3']
print("register distinctness matrix (loop RMSD after receptor superposition; >=2 A = distinct):")
print('          '+''.join(f'{k[:9]:>10}' for k in keys))
for a in keys: print(f'{a[:9]:10}'+''.join(f'{reg_rmsd(c1[a],c1[b]):>10.2f}' for b in keys))
