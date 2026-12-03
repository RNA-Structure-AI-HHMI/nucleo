#!/usr/bin/env python3
"""Robust final scoring of the relaxed bulged-U229 finalists for bundle selection.
DSSR run sequentially with retry (the parallel/batch path intermittently truncates -> spurious 0).
Metrics: all-atom receptor RMSD to SWM crystal, U229 N3-SASA, DSSR recall (max of 3), U229 state,
receptor-region heavy-atom clashes."""
import sys, json, subprocess, tempfile, os, glob, re, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import screen_u229_bulge as S

REF = [(129,132),(130,228),(132,230),(203,228),(204,206),(207,227)]
TLR = set([129,130,131,132,203,204,205,206,207,208,209,227,228,229,230,231])

def dssr_once(p):
    d = tempfile.mkdtemp()
    out = subprocess.run([os.path.expanduser("x3dna-dssr"), f"-i={p}"], cwd=d, capture_output=True, text=True).stdout
    for fn in glob.glob(d+"/dssr-*"):
        try: os.remove(fn)
        except OSError: pass
    try: os.rmdir(d)
    except OSError: pass
    pairs=[]; inb=False
    for ln in out.splitlines():
        if re.search(r"List of \d+ base pair", ln): inb=True; continue
        if inb:
            m=re.match(r'\s*\d+\s+(\S+)\s+(\S+)\s+', ln)
            if not m:
                if ln.strip()=="" and pairs: break
                continue
            try:
                a=int(re.search(r'(-?\d+)$', m.group(1).split('.')[1]).group(1))
                b=int(re.search(r'(-?\d+)$', m.group(2).split('.')[1]).group(1))
                pairs.append(tuple(sorted((a,b))))
            except Exception: pass
    return pairs

def dssr_robust(p, tries=3):
    best=[]
    for _ in range(tries):
        pr=dssr_once(p)
        if len(pr)>len(best): best=pr
        if len(best)>=150: break  # well-folded; no need to retry
        time.sleep(0.2)
    ps=set(best)
    recall=sum(1 for rp in REF if rp in ps)
    u229=[pp for pp in best if 229 in pp]
    return recall, u229, len(best)

def recep_clashes(path):
    import biotite.structure.io.pdb as pdb
    a=pdb.PDBFile.read(path).get_structure(model=1)
    a=a[np.isin([r[-1] for r in a.res_name],["A","U","G","C"])]
    a=a[a.element!="H"]
    xyz=a.coord; rid=a.res_id
    # only consider atoms within / near TLR to bound cost
    sel=np.isin(rid, list(TLR))
    si=np.where(sel)[0]
    n=0
    for i in si:
        d=np.linalg.norm(xyz - xyz[i], axis=1)
        for j in np.where((d<2.0)&(d>0.1))[0]:
            if abs(int(rid[i])-int(rid[j]))>=2 and i<j and (rid[i] in TLR or rid[j] in TLR):
                n+=1
    return n

def main():
    man=json.load(open("atom_template/bulged_relax/manifest.json"))
    print(f"{'rank':6}{'source':20}{'aarm_all':>9}{'n3':>6}{'recall':>8}{'U229':>9}{'recepClash':>11}")
    out=[]
    for rk in sorted(man):
        rlx=f"atom_template/bulged_relax/restored/{rk}.pdb"
        xr=S.worker(rlx)
        rec,u229,tot=dssr_robust(rlx)
        cl=recep_clashes(rlx)
        m=man[rk]
        src=f"{m['cell'].replace('R2350_','')}/{m['seed']}.{m['sample']}"
        state = "bulged" if (not u229 and float(xr[11])>=6) else ("paired" if u229 else "unpr/buried")
        print(f"{rk:6}{src:20}{xr[8]:>9}{xr[11]:>6}{str(rec)+'/6':>8}{state:>9}{cl:>11}")
        out.append({"rank":rk,"src":src,"aarm_allatom":xr[8],"n3_sasa":xr[11],"recall":rec,"u229":state,"recep_clash":cl})
    json.dump(out, open("atom_template/bulged_relax/scored.json","w"), indent=1)
    print("\nwrote atom_template/bulged_relax/scored.json")

if __name__=="__main__":
    main()
