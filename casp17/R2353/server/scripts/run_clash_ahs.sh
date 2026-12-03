#!/bin/bash
set -euo pipefail
source $PHENIX_HOME/phenix_env.sh
PHENIX_BIN_DIR=$(dirname "$(which phenix.clashscore)")
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
export PATH="$PATH:$PHENIX_BIN_DIR"; cd "$NUCLEO_REPO"
echo "Job $LSB_JOBID $(hostname) $(date)"
python3 - <<'PY'
import json,subprocess,tempfile
from pathlib import Path
P=Path("$NUCLEO_REPO/projects/CAMPAIGN")
def cs(pdb):
    if not pdb.exists(): return None
    with tempfile.TemporaryDirectory() as t:
        r=subprocess.run(["phenix.clashscore",str(pdb),"json=True"],cwd=t,capture_output=True,text=True,timeout=300)
    s=r.stdout.find("{")
    if s<0: return None
    d=0
    for i in range(s,len(r.stdout)):
        d+={"{":1,"}":-1}.get(r.stdout[i],0)
        if d==0: e=i+1; break
    sr=json.loads(r.stdout[s:e]).get("summary_results",{}); inner=next(iter(sr.values()),{})
    return inner.get("clashscore")
rows=[]; ship=[]
for rk in ["01","02","03","04","05"]:
    raw=P/f"openmm/ahs/rna_only_inputs/rank_{rk}_pdb.pdb"
    omm=P/f"openmm/ahs_full/rank_{rk}_pdb.openmm.pdb"
    cr,co=cs(raw),cs(omm)
    if co is None: pick,pth,note="raw",raw,"openmm-NaN-fallback"
    elif cr is None: pick,pth,note="openmm",omm,"raw-missing"
    else: pick="openmm" if co<=cr else "raw"; pth=omm if pick=="openmm" else raw; note="" if pick=="openmm" else "RAW-FALLBACK(lower-clash)"
    rows.append(("ahs",rk,cr,co,pick,note)); ship.append(("ahs",rk,str(pth)))
    print(f"  ahs rank_{rk}: raw={cr} openmm={co} -> {pick} {note}")
# append to existing (base) tsvs
with open(P/"clash/phenix_arbitration.tsv","a") as f:
    for r in rows: f.write("\t".join("" if x is None else str(x) for x in r)+"\n")
with open(P/"clash/shipped_paths.tsv","a") as f:
    for r in ship: f.write("\t".join(r)+"\n")
print("-> appended ahs rows")
PY
echo "DONE $(date)"
