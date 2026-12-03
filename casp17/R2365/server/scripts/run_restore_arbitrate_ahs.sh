#!/bin/bash
set -euo pipefail
source $PHENIX_HOME/phenix_env.sh
PHENIX_BIN_DIR=$(dirname "$(which phenix.clashscore)")
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo
export PATH="$PATH:$PHENIX_BIN_DIR"
cd "$NUCLEO_REPO"; export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
echo "Job: $LSB_JOBID Host: $(hostname) Date: $(date)"
echo "=== restore 5'-PO3 + pLDDT for AHS top-5 ==="
mkdir -p $PROJ/openmm/ahs_full
for r in 01 02 03 04 05; do
  python3 $PROJ/scripts/restore_pdb_atoms_and_bfactors.py \
    --refined  $PROJ/openmm/ahs/rank_${r}_pdb.openmm.pdb \
    --original $PROJ/openmm/ahs/rna_only_inputs/rank_${r}_pdb.pdb \
    --out      $PROJ/openmm/ahs_full/rank_${r}_pdb.openmm.pdb
done
echo "=== per-rank clash arbitration (base + ahs) ==="
python3 $PROJ/scripts/clash_arbitrate.py
echo "DONE $(date)"
