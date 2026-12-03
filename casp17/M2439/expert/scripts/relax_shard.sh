#!/bin/bash
# OpenMM relax for the M2439 gen2 SHORTLIST candidates.
# IDENTICAL recipe to the shipped five: relax_complex.py, K_BB=10, max_iter=3000,
# then restore_pdb_atoms_and_bfactors.py to put pLDDT back into the B-factor column.
# env: LIST, OUTDIR, SHARD, NSHARD
set -u
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo_openmm
cd "$NUCLEO_REPO"; export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
P=projects/CAMPAIGN
export K_BB=10
export OPENMM_CPU_THREADS=${OPENMM_CPU_THREADS:-24}
mkdir -p "$OUTDIR"
i=0
while read -r f; do
  i=$((i+1))
  [ $(( (i-1) % NSHARD )) -eq "$SHARD" ] || continue
  key=$(python3 -c "
import sys,os
p=sys.argv[1].rstrip('/')
parts=p.split('/pool/')[1].split('/')
print('__'.join(parts[:2])+'__'+os.path.basename(p)[:-4])" "$f")
  out="$OUTDIR/${key}.pdb"
  [ -s "$out" ] && { echo "SKIP $key"; continue; }
  tmp=$(mktemp --suffix=.pdb)
  if python3 $P/scripts/relax_complex.py "$f" "$tmp" 3000 > /dev/null 2>&1; then
    if python3 $P/scripts/restore_pdb_atoms_and_bfactors.py --refined "$tmp" --original "$f" --out "$out" 2>/dev/null; then
      echo "OK $key"
    else
      echo "RESTORE_FAIL $key"
    fi
  else
    echo "FAIL $key"
  fi
  rm -f "$tmp"
done < "$LIST"
echo "SHARD $SHARD DONE $(date)"
