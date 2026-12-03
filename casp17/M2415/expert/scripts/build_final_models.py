#!/usr/bin/env python3
"""FIX the ligand over-insertion: use the OpenMM-relaxed (settled, DECLASHED) ligand instead of
grafting the pre-relax clashy pose back. The relax already relieved the ligand-RNA overlaps
(0-1 clashes vs 12-32 for the grafted pose); the graft undid it. Here we:
  - take the relaxed complex (declashed),
  - RENAME the ligand's OpenMM atom names back to the original (O1/C12/N2...) by atom ORDER
    (OpenMM preserves ligand atom order), and restore the ligand pLDDT B-factors,
  - restore polymer pLDDT B-factors from the pre-relax picks,
  - relabel to biological chains, heavy-atom only, -> review_package/models/.
"""
import os, numpy as np
W="projects/CAMPAIGN/iterations/iter02_feedback_hedges"
RP=f"{W}/review_package"
CMAP={'A':'U','B':'S','C':'K','D':'A','E':'C','F':'1','G':'2','H':'B','I':'3','J':'E','K':'F','L':'G','M':'L'}
BIO={'U':'U1 snRNA','S':"5'SS",'K':'U1-70K','A':'U1-A','C':'U1-C','1':'SmD1','2':'SmD2','B':'SmB','3':'SmD3','E':'SmE','F':'SmF','G':'SmG','L':'ligand l01'}
ORDER=['U','S','K','A','C','1','2','B','3','E','F','G','L']
def parse(path):
    rows=[]
    for ln in open(path):
        if ln[:6].strip() not in ("ATOM","HETATM") or len(ln)<66: continue
        el=(ln[76:78].strip() or ln[12:16].strip()[0])
        rows.append(dict(rec=ln[:6], ch=ln[21], res=int(ln[22:26]), resn=ln[17:20].strip(),
                         an=ln[12:16].strip(), el=el, b=ln[60:66], line=ln.rstrip('\n')))
    return rows
for m in ["m1_primary_engaged","m2_clean_engaged","m3_hedgeA_flip_hbond","m4_hedgeB_extrahelical","m5_hedgeAB_combined","m6_isolated"]:
    relaxed=parse(f"{W}/work/holo/{m}.pdb")
    declashed=parse(f"{W}/work/declashed/{m}.pdb")   # original ligand names + pLDDT (pred frame)
    picks=parse(f"{W}/work/picks/{m}.pdb")            # polymer pLDDT
    poly_b={(r['ch'],r['res'],r['an']):r['b'] for r in picks if r['ch']!='M'}
    # original ligand heavy atoms in ORDER (name + pLDDT B)
    lig_orig=[(r['an'],r['b']) for r in declashed if r['ch']=='M' and r['el']!='H']
    # relaxed ligand heavy atoms in ORDER
    lig_relaxed=[r for r in relaxed if r['ch']=='M' and r['el']!='H']
    assert len(lig_orig)==len(lig_relaxed)==30, f"{m}: lig atom count {len(lig_orig)}/{len(lig_relaxed)}"
    by={}
    # polymer (heavy) with restored pLDDT
    for r in relaxed:
        if r['ch']=='M' or r['el']=='H': continue
        dst=CMAP[r['ch']]
        b=poly_b.get((r['ch'],r['res'],r['an']), r['b'])
        L=r['line']; L=L[:21]+dst+L[22:60]+b+L[66:]
        by.setdefault(dst,[]).append(L)
    # ligand: rename by order + restore pLDDT
    for i,r in enumerate(lig_relaxed):
        name,b=lig_orig[i]
        an=name.ljust(3) if len(name)>=4 else (" "+name).ljust(4) if len(name)<4 else name
        an4=("%-4s"%name) if len(name)==4 else (" %-3s"%name)
        L=r['line']
        L=L[:12]+an4[:4]+L[16:21]+'L'+L[22:60]+b+L[66:]
        by.setdefault('L',[]).append(L)
    hdr=[f"REMARK  M2415 expert iter02 - {m} (HOLO re-dock: anchors R1/R2/R3 + G-2.C11 register restored, clashes relieved)",
         "REMARK  biological chains: "+" ".join(f"{c}={BIO[c]}" for c in ORDER)]
    body=[l for c in ORDER if c in by for l in by[c]+["TER"]]
    open(f"{RP}/models/{m}.pdb","w").write("\n".join(hdr+body+["END"])+"\n")
print("rebuilt 6 models from the relaxed (declashed) complexes")
