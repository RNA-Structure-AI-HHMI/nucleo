"""Literal transplant: align the 8HB8 P1+NMN crystal motif onto the model (on stable anchors),
then REPLACE the model's pocket residues (5,6,15,16,29) + NMN with the exact crystal geometry.
Keeps the model's PK/loops/lower-P1/connectors. A subsequent relax of {5,6,14,15,16,29,30,31}
heals the seam. Usage: python transplant_8hb8_pocket.py MODEL_holo.pdb OUT_holo.pdb"""
import sys, numpy as np
from Bio.PDB import PDBParser
p=PDBParser(QUIET=True); SEQ="GGUGGGUUCUUCCUCGCCACGGUAAAAACAAGGA"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
EXPERT=f"{PROJ}/expert_new_resources_20260629/R2390_P1_NMN_from_8HB8.pdb"
REPLACE={5,6,15,16,29}            # pocket residues to swap to exact crystal geometry
ANCHORS=[2,3,4,17,18,19,20,24,25,26,27,28]  # stable shared residues to align the motif by
def load(f):
    s=p.get_structure("x",f)[0]; d={};nmn={}
    for ch in s:
        for r in ch:
            rn=r.resname.strip()
            if rn in"AUGC": d[r.id[1]]={a.name:a.coord.astype(float) for a in r if not a.name.startswith('H')}
            elif rn=="NMN": nmn={a.name:a.coord.astype(float) for a in r if not a.name.startswith('H')}
    return d,nmn
def kab(src,dst):
    sc,tc=src.mean(0),dst.mean(0);H=(src-sc).T@(dst-tc);U,_,Vt=np.linalg.svd(H)
    dd=np.sign(np.linalg.det(Vt.T@U.T));R=Vt.T@np.diag([1,1,dd])@U.T;return R,tc-R@sc
model,mnmn=load(sys.argv[1]); expert,bnmn=load(EXPERT)
# align expert -> model on anchor C1'+P (stable residues present in both)
src=[];dst=[]
for q in ANCHORS:
    if q in expert and q in model:
        for a in ("C1'","P","C4'"):
            if a in expert[q] and a in model[q]: src.append(expert[q][a]); dst.append(model[q][a])
src=np.array(src);dst=np.array(dst); R,t=kab(src,dst)
rmsd=np.sqrt(((R@src.T).T+t-dst).__pow__(2).sum(1).mean())
print(f"8HB8 motif -> model alignment RMSD on {len(ANCHORS)} anchors: {rmsd:.2f}A")
# build output: model residues, but REPLACE pocket residues + NMN with expert (transformed)
def fmt(rid,rn,a,c,ai,het=False):
    x,y,z=c; el=a[0] if a[0].isalpha() else a[1]
    rec="HETATM" if het else "ATOM  "
    ch="B" if het else "A"
    return f"{rec}{ai:>5} {a:<4} {rn:>3} {ch}{rid:>4}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00          {el:>2}"
out=[];ai=0
for q in sorted(model):
    if q in REPLACE and q in expert:
        for a,c in expert[q].items(): ai+=1; out.append(fmt(q,SEQ[q-1],a,R@c+t,ai))
    else:
        for a,c in model[q].items(): ai+=1; out.append(fmt(q,SEQ[q-1],a,c,ai))
out.append("TER")
# NMN: use the crystal NMN (transformed) for the exact triple+sandwich pose
for a,c in bnmn.items(): ai+=1; out.append(fmt(1,"NMN",a,R@c+t,ai,het=True))
open(sys.argv[2],"w").write("\n".join(out)+"\nEND\n")
# quick check: NMN triple/sandwich + pocket-neighbor seam gaps
m2,n2=load(sys.argv[2])
def md(q,atom=None):
    a=np.array(list(m2[q].values()))
    if atom and atom in n2: return float(np.min(np.linalg.norm(n2[atom][None]-a,axis=1)))
    nx=np.array(list(n2.values())); return float(np.min(np.linalg.norm(a[:,None]-nx[None],axis=2)))
print(f"after transplant: NMN N7-G16={md(16,'N7'):.1f} N7-C29={md(29,'N7'):.1f} sandwich G5={md(5):.1f} G6={md(6):.1f}")
print(f"seam O3'-P: 4->5={np.linalg.norm(m2[4]['O3'+chr(39)]-m2[5]['P']):.1f} 6->7={np.linalg.norm(m2[6]['O3'+chr(39)]-m2[7]['P']):.1f} 14->15={np.linalg.norm(m2[14]['O3'+chr(39)]-m2[15]['P']):.1f} 15->16={np.linalg.norm(m2[15]['O3'+chr(39)]-m2[16]['P']):.1f} 16->17={np.linalg.norm(m2[16]['O3'+chr(39)]-m2[17]['P']):.1f} 28->29={np.linalg.norm(m2[28]['O3'+chr(39)]-m2[29]['P']):.1f} 29->30={np.linalg.norm(m2[29]['O3'+chr(39)]-m2[30]['P']):.1f}")
print(f"wrote {sys.argv[2]}")
