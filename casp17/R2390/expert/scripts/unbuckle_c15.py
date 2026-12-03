"""Rigidly un-buckle C15's base onto G6's plane by rotating it about its glycosidic N1
(C1' stays fixed -> no backbone/U14 strain, glycosidic bond preserved). Keeps H-bond register.
Usage: python unbuckle_c15.py IN OUT"""
import sys, numpy as np
from Bio.PDB import PDBParser
p=PDBParser(QUIET=True); SEQ="GGUGGGUUCUUCCUCGCCACGGUAAAAACAAGGA"
inp,out=sys.argv[1],sys.argv[2]
s=p.get_structure("x",inp)[0]; d={}; nmnlines=[]
for ch in s:
    for r in ch:
        rn=r.resname.strip()
        if rn in"AUGC": d[r.id[1]]={a.name:a.coord.astype(float) for a in r if not a.name.startswith('H')}
C15BASE=['N1','C2','O2','N3','C4','N4','C5','C6']
G6RING=['N9','C8','N7','C5','C6','N1','C2','N3','C4']; C15RING=['N1','C2','N3','C4','C5','C6']
def nrm(atoms):
    pts=np.array(atoms);_,_,v=np.linalg.svd(pts-pts.mean(0));return v[2]
g6n=nrm([d[6][a] for a in G6RING])
c15n=nrm([d[15][a] for a in C15RING])
# align c15 normal -> g6 normal (pick sign minimizing rotation)
if c15n@g6n<0: g6n=-g6n
axis=np.cross(c15n,g6n);
if np.linalg.norm(axis)<1e-6:
    print("already aligned");
else:
    axis/=np.linalg.norm(axis)
    ang=np.arccos(np.clip(c15n@g6n,-1,1))
    N1=d[15]['N1']  # pivot (glycosidic N) -> C1' bond preserved
    K=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    R=np.eye(3)+np.sin(ang)*K+(1-np.cos(ang))*(K@K)
    for a in C15BASE:
        if a in d[15]: d[15][a]=R@(d[15][a]-N1)+N1
    print(f"rotated C15 base {np.degrees(ang):.0f}deg about N1 to align with G6 plane")
# write RNA (with rotated C15) + original NMN lines
o=[];ai=0
for q in sorted(d):
    for a,c in d[q].items():
        if a.startswith('H'): continue
        ai+=1;x,y,z=c;e=a[0] if a[0].isalpha() else a[1]
        o.append(f"ATOM  {ai:>5} {a:<4} {SEQ[q-1]:>3} A{q:>4}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00          {e:>2}")
o.append("TER")
for l in open(inp):
    if l.startswith(("ATOM","HETATM")) and l[17:20].strip()=="NMN" and not l[12:16].strip().startswith("H"):
        ai+=1; o.append(f"HETATM{ai:>5} {l[12:16]} NMN B{1:>4}    {l[30:54]}  1.00 50.00          {l[76:78] if len(l)>78 else (l[12:14])}".rstrip())
open(out,"w").write("\n".join(o)+"\nEND\n")
print(f"wrote {out}")
