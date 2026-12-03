"""Assign every clean+engaged UNCROSSED pool model to an arm-arrangement cluster via TM-8BTZ.
native-PXT (high TM-8BTZ) vs deviated (low) = the genuine RNA-fold axis that survives the A<->B
protein chain swap (RNA-TM ~0.4 between clusters). Writes pool_tm8btz.tsv."""
import csv, subprocess, sys, re, os
ROOT="$NUCLEO_REPO"; SRC8=f"{ROOT}/projects/CAMPAIGN"
EXP=f"{ROOT}/projects/CAMPAIGN"; P=f"{ROOT}/projects/CAMPAIGN"
os.environ.setdefault("USALIGN", f"{ROOT}/.local/share/mamba/envs/nucleo/bin/USalign")
def tm8(p):
    r=subprocess.run([sys.executable,f"{SRC8}/scripts/lddt_vs_8btz.py",p],capture_output=True,text=True,cwd=ROOT)
    for l in r.stdout.splitlines():
        if "LDDT" in l: continue
        m=re.findall(r"[\d.]+",l)
        if len(m)>=2: return float(m[-2])
    return float('nan')
ms=list(csv.DictReader(open(f"{EXP}/strategy_posehedge/results/master_scores.tsv"),delimiter="\t"))
def f(r,k):
    try: return float(r[k])
    except: return None
pool=[r for r in ms if r['breaks']=='0' and f(r,'dock_sym') is not None and f(r,'dock_sym')<=15
      and 165<=f(r,'angle')<=195 and f(r,'E_biv') is not None and f(r,'E_biv')>=5 and f(r,'plddt') is not None]
rows=[]
for r in pool:
    t=tm8(r['path'])
    cl="native" if t>=0.60 else ("deviated" if t<=0.45 else "mid")
    rows.append({'source':r['source'],'seed':r['seed'],'sample':r['sample'],'plddt':r['plddt'],
                 'gpde':r['gpde'],'E_biv':r['E_biv'],'tm8btz':round(t,3),'cluster':cl,'path':r['path']})
cols=['source','seed','sample','plddt','gpde','E_biv','tm8btz','cluster','path']
with open(f"{P}/results/pool_tm8btz.tsv","w") as o:
    o.write("\t".join(cols)+"\n")
    for r in rows: o.write("\t".join(str(r[c]) for c in cols)+"\n")
from collections import Counter
c=Counter(r['cluster'] for r in rows)
print(f"engaged uncrossed pool {len(rows)} -> clusters: native(TM>=.60)={c['native']} mid={c['mid']} deviated(TM<=.45)={c['deviated']}")
