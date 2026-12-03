"""Build an M2377 arm-arrangement CASP bundle.
Usage: build_casp_armarr.py <bundle> <author> <out_suffix> <target> <method_file>
  e.g. build_casp_armarr.py AIHHMI_v1 <registration code withheld> AI_HHMI M2377v1 .../aihhmi_v1.txt
Per-rank topology-guard arbitration (OpenMM coords if still threading-free + arm-unlinked, else raw).
Coords from chosen version; res-1 phosphate/OP3, OXT, pLDDT B-factors from raw. Chains A,B (VEGF) + 0 (RNA).
"""
from __future__ import annotations
import os, sys, collections
import numpy as np
ROOT="$NUCLEO_REPO"
sys.path.insert(0, f"{ROOT}/projects/CAMPAIGN/scripts")
from screen_pool import screen_one
from threadlib import linking_number
TEMPLATE="<official CASP M2377 template skeleton (a local paste-cache file, no longer on disk)>"  # path replaced in this record copy
P=f"{ROOT}/projects/CAMPAIGN"
BUNDLE, AUTHOR, SUFFIX, TARGET, METHODF = sys.argv[1:6]
PH=f"{P}/strategy_armarr/{BUNDLE}"
RELAX={n:f"{PH}/openmm/rank_{n:02d}_raw.openmm.pdb" for n in range(1,6)}
RAW={n:f"{PH}/staging/rank_{n:02d}_raw.pdb" for n in range(1,6)}
OUT=f"{P}/submissions/{'v1' if TARGET.endswith('v1') else 'v2'}/{TARGET}_DASLAB_{SUFFIX}.pdb"
SUBCHAINS=[("A","A","A"),("B","B","A"),("0","C","0")]

def parse_model(pdb):
    d={}
    for ln in open(pdb):
        if not ln.startswith(("ATOM","HETATM")): continue
        d[(ln[21],int(ln[22:26]),ln[12:16].strip())]=(float(ln[30:38]),float(ln[38:46]),float(ln[46:54]),
                                                       float(ln[60:66]) if ln[60:66].strip() else 0.0)
    return d
def clean_relaxed(pdb):
    if not os.path.exists(pdb) or os.path.getsize(pdb)==0: return False
    out=screen_one(pdb); res=out[1] if isinstance(out,tuple) else out
    if res['A'].get('threads') or res['B'].get('threads'): return False
    d={}
    for ln in open(pdb):
        if ln.startswith("ATOM") and ln[12:16].strip()=="C1'" and ln[21]=='C': d[int(ln[22:26])]=np.array([float(ln[30:38]),float(ln[38:46]),float(ln[46:54])])
    t1=np.array([d[r] for r in range(57,80) if r in d]); t2=np.array([d[r] for r in range(194,217) if r in d])
    try: lk=abs(linking_number(np.vstack([t1,t1[0:1]]),np.vstack([t2,t2[0:1]])))
    except Exception: lk=0
    return lk<1
def template_specs():
    raw={"A":[],"0":[]}; rn2name={}
    for ln in open(TEMPLATE):
        if not ln.startswith("ATOM"): continue
        ch=ln[21]; rn=int(ln[22:26]); an=ln[12:16].strip(); raw[ch].append((rn,an)); rn2name[(ch,rn)]=ln[17:20].strip()
    specs={}
    for ch,atoms in raw.items():
        seq=[]; is_rna=(ch=="0")
        for rn,an in atoms:
            if is_rna and rn==1 and an=="P": seq.append((1,"OP3"))
            seq.append((rn,an))
        if not is_rna: seq.append((seq[-1][0],"OXT"))
        specs[ch]=seq
    return specs,rn2name
def atom_line(serial,name,resname,chain,resseq,x,y,z,b):
    nm=name if len(name)>=4 else " "+name.ljust(3); elem=name.lstrip("0123456789")[0]
    return ("ATOM  "+f"{serial:>5d}"+" "+nm+" "+f"{resname:>3s}"+" "+chain+f"{resseq:>4d}"+"    "
            +f"{x:8.3f}{y:8.3f}{z:8.3f}"+f"{1.00:6.2f}{b:6.2f}"+" "*10+f"{elem:>2s}")
def ter_line(serial,resname,chain,resseq):
    return "TER   "+f"{serial:>5d}"+"      "+f"{resname:>3s}"+" "+chain+f"{resseq:>4d}"
def main():
    specs,rn2name=template_specs()
    method=[l.rstrip() for l in open(METHODF) if l.strip()]
    out=["PFRMAT TS",f"TARGET {TARGET}",f"AUTHOR {AUTHOR}"]+[f"METHOD {m}" for m in method]
    used={}
    for rk in range(1,6):
        src = RELAX[rk] if clean_relaxed(RELAX[rk]) else RAW[rk]; used[rk]="openmm" if src==RELAX[rk] else "raw"
        relax=parse_model(src); raw=parse_model(RAW[rk]); out+=[f"MODEL {rk}","PARENT N/A"]; serial=0
        for sub_ch,mdl_ch,tpl_ch in SUBCHAINS:
            last=None
            for rn,an in specs[tpl_ch]:
                s=relax.get((mdl_ch,rn,an)) or raw.get((mdl_ch,rn,an))
                if s is None: continue
                x,y,z,_=s; b=raw.get((mdl_ch,rn,an),(0,0,0,0))[3]; serial+=1
                resname=rn2name[(tpl_ch,rn)]; out.append(atom_line(serial,an,resname,sub_ch,rn,x,y,z,b)); last=(resname,rn)
            serial+=1; out.append(ter_line(serial,last[0],sub_ch,last[1]))
        out.append("ENDMDL")
    os.makedirs(os.path.dirname(OUT),exist_ok=True); open(OUT,"w").write("\n".join(out)+"\nEND\n")
    txt=open(OUT).read(); c=collections.Counter(); inm=False
    for ln in open(OUT):
        if ln.startswith("MODEL 1"): inm=True
        elif ln.startswith("ENDMDL") and inm: break
        elif inm and ln.startswith("ATOM"): c[ln[21]]+=1
    print(f"  {os.path.basename(OUT)}: A={c['A']} B={c['B']} 0={c['0']} OP3={txt.count(' OP3 ')} OXT={txt.count(' OXT ')} TER={txt.count(chr(10)+'TER ')} versions={used}")
if __name__=="__main__": main()
