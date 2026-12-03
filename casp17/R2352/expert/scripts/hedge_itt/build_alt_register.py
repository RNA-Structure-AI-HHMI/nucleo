#!/usr/bin/env python3
"""Build the 11ntR-register hedge template for R2352 (IC3): the WT Tetrahymena L5b-GAAA / 11ntR docking geometry
(from 9CBU) mapped onto R2352's loop+receptor, superposed on our receptor frame so the difference from the
current IC3 register is visible. Backbone-only (sequence-independent) so the IC3<->11ntR base mismatch doesn't
matter. Outputs the template + viz structures."""
import numpy as np, biotite.structure.io.pdbx as pdbx, biotite.structure.io.pdb as pdb
S="$NUCLEO_REPO/projects/CAMPAIGN"
AR=f"{S}/alt_register_hedge"
WT_CIF="$NUCLEO_REPO/projects/CAMPAIGN/manual_templates/cif/9CBU.cif"
R52_MODEL=f"{S}/submission_top5_initial/model_2_NATIVE.pdb"   # an IC3-register prediction (the current register)
# verified R2352 -> 9CBU(WT) map (loop 1:1; receptor skips R2352 203 = IC3 insertion)
MAP={**{129:150,130:151,131:152,132:153},
     **{201:222,202:223,204:224,205:225,206:226,207:227},      # strand-1 (R2352 203 has no WT counterpart)
     **{227:247,228:248,229:249,230:250,231:251}}              # strand-2
LOOP=[129,130,131,132]; RECEP=[201,202,204,205,206,207,227,228,229,230,231]
BB=["P","OP1","OP2","O5'","O3'","C5'","C4'","C3'","C2'","C1'","O4'","O2'"]   # sequence-independent atoms

def load(path, chain=None):
    if path.endswith('.cif'):
        a=pdbx.get_structure(pdbx.CIFFile.read(path),model=1)
    else:
        a=pdb.PDBFile.read(path).get_structure(model=1)
    a=a[a.element!='H']
    if chain: a=a[a.chain_id==chain]
    return a
wt=load(WT_CIF,'N'); r52=load(R52_MODEL)
def atoms(a): return {(int(r),n):x for r,n,x in zip(a.res_id,a.atom_name,a.coord)}
WA=atoms(wt); RA=atoms(r52)
# Kabsch: superpose WT receptor C1' onto R2352 receptor C1' (base-independent), so WT is in our receptor frame
P=np.array([WA[(MAP[t],"C1'")] for t in RECEP]); Q=np.array([RA[(t,"C1'")] for t in RECEP])
Pc=P-P.mean(0); Qc=Q-Q.mean(0); V,_,W=np.linalg.svd(Pc.T@Qc); d=np.sign(np.linalg.det(V@W)); U=V@np.diag([1,1,d])@W
def xf(x): return (x-P.mean(0))@U+Q.mean(0)
# report the loop displacement (IC3 vs 11ntR register) after receptor superposition
lr_wt=np.array([xf(WA[(MAP[t],"C1'")]) for t in LOOP]); lr_ic3=np.array([RA[(t,"C1'")] for t in LOOP])
print(f"loop C1' displacement IC3-register(ours) vs 11ntR-register(WT) after receptor superposition: "
      f"{np.sqrt(((lr_wt-lr_ic3)**2).sum(1).mean()):.2f} A (per-residue: "+", ".join(f'{np.linalg.norm(a-b):.1f}' for a,b in zip(lr_wt,lr_ic3))+")")
# write the 11ntR-register template (WT backbone, transformed into R2352 frame, R2352 numbering)
def write_pdb(path, residues, atomsrc, getres, getbase):
    lines=[]; serial=1
    for t in residues:
        for n in BB:
            key=getres(t)
            if (key,n) in atomsrc:
                x=xf(atomsrc[(key,n)]) if atomsrc is WA else atomsrc[(key,n)]
                base=getbase(t); an=(" "+n) if len(n)<4 else n
                lines.append(f"ATOM  {serial:>5} {an:<4s}{base:>3s} A{t:>4}    {x[0]:>8.3f}{x[1]:>8.3f}{x[2]:>8.3f}  1.00  0.00          {n[0]:>2s}")
                serial+=1
    open(path,'w').write('\n'.join(lines)+'\nEND\n')
import json
r52seq=json.load(open(f"$NUCLEO_REPO/projects/CAMPAIGN/fleet_inputs/R2352/bare_input.json"))[0]['sequences'][0]['rnaSequence']['sequence']
# template: 11ntR-register backbone at R2352 residues (loop+receptor), R2352 base identity
write_pdb(f"{AR}/template_11ntR_register.pdb", LOOP+RECEP, WA, lambda t:MAP[t], lambda t:r52seq[t-1])
# viz: our IC3-register TLR (from the R2352 model) and the WT 11ntR-register TLR (superposed), same frame
write_pdb(f"{AR}/viz_IC3_register.pdb",   LOOP+RECEP, RA, lambda t:t, lambda t:r52seq[t-1])
print(f"wrote template_11ntR_register.pdb + viz_IC3_register.pdb to {AR}")
