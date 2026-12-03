"""Tip C15 into G6's plane by transplanting the expert 8HB8 crystal C15 (which is perfectly
coplanar WC with G6) after aligning expert-G6 onto our CURRENT G6. G6 stays fixed (pocket/sandwich
untouched); only C15's base atoms move -> true coplanar WC pair at correct H-bond distance.
Glycosidic bond restored to 1.47A along the current C1'->N1 axis. NMN passed through unchanged.
Usage: python coplanar_c15.py IN.pdb OUT.pdb"""
import sys, numpy as np
from Bio.PDB import PDBParser
p=PDBParser(QUIET=True); SEQ="GGUGGGUUCUUCCUCGCCACGGUAAAAACAAGGA"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
inp,out=sys.argv[1],sys.argv[2]
G6RING=['N9','C8','N7','C5','C6','N1','C2','N3','C4']
C15BASE=['N1','C2','O2','N3','C4','N4','C5','C6']
C15RING=['N1','C2','N3','C4','C5','C6']
def load(f):
    s=p.get_structure("x",f)[0]; d={}
    for ch in s:
        for r in ch:
            if r.resname.strip() in "AUGC": d[r.id[1]]={a.name:a.coord.astype(float) for a in r if not a.name.startswith('H')}
    return d
def kab(src,dst):
    sc,tc=src.mean(0),dst.mean(0);H=(src-sc).T@(dst-tc);U,_,Vt=np.linalg.svd(H)
    dd=np.sign(np.linalg.det(Vt.T@U.T));R=Vt.T@np.diag([1,1,dd])@U.T;return R,sc,tc
def nrm(pts):
    pts=np.array(pts);_,_,v=np.linalg.svd(pts-pts.mean(0));return v[2]
expert=load(f"{PROJ}/expert_new_resources_20260629/R2390_P1_NMN_from_8HB8.pdb")
d=load(inp)
# align expert G6 ring -> current G6 ring
src=np.array([expert[6][a] for a in G6RING]); dst=np.array([d[6][a] for a in G6RING])
R,sc,tc=kab(src,dst)
placed={a: R@(expert[15][a]-sc)+tc for a in C15BASE if a in expert[15]}
# restore glycosidic bond: translate placed C15 base so |N1 - currentC1'| = 1.47 along current C1'->N1
C1=d[15]["C1'"]; N1cur=placed['N1']
axis=N1cur-C1; L=np.linalg.norm(axis); axis/=L
shift=axis*(1.47-L)
placed={a:c+shift for a,c in placed.items()}
# buckle check
b=np.degrees(np.arccos(min(1,abs(nrm([placed[a] for a in C15RING])@nrm([d[6][a] for a in G6RING])))))
# WC H-bonds G6(GC): N1-N3, N2-O2, O6-N4
hb=[]
for gi,cj in [('N1','N3'),('N2','O2'),('O6','N4')]:
    if gi in d[6] and cj in placed: hb.append(np.linalg.norm(d[6][gi]-placed[cj]))
print(f"  tipped C15 into G6 plane: buckle {b:.1f}deg | glyc {np.linalg.norm(placed['N1']-C1):.2f}A | WC-Hbonds {' '.join(f'{x:.1f}' for x in hb)}")
# write: replace C15 base atoms, keep everything else + NMN
out_lines=[]
for l in open(inp):
    if l.startswith(("ATOM","HETATM")):
        rn=l[17:20].strip(); an=l[12:16].strip()
        try: rid=int(l[22:26])
        except: out_lines.append(l.rstrip("\n")); continue
        if rn in "AUGC" and rid==15 and an in placed:
            x,y,z=placed[an]; out_lines.append(f"{l[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{l[54:].rstrip(chr(10))}")
        else: out_lines.append(l.rstrip("\n"))
    else: out_lines.append(l.rstrip("\n"))
open(out,"w").write("\n".join(out_lines)+"\n")
print(f"  wrote {out}")
