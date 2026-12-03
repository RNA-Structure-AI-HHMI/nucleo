#!/bin/bash
set -e
: site_modules cuda/12.8; : site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd "$NUCLEO_REPO"; export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
echo "Job: $LSB_JOBID Host: $(hostname) Date: $(date)"
mkdir -p $PROJ/openmm/base_r3iter500/in
cp $PROJ/openmm/base/rna_only_inputs/rank_03_pdb.pdb $PROJ/openmm/base_r3iter500/in/
echo "=== rank 3 OpenMM iter=500 (stalled-rank rescue) ==="
python3 $PROJ/scripts/run_openmm_variant.py \
  --input-dir $PROJ/openmm/base_r3iter500/in --input-glob 'rank_*_pdb.pdb' \
  --out-dir $PROJ/openmm/base_r3iter500 --variant openmm_only --model-family v1 --openmm-iter 500
python3 $PROJ/scripts/restore_pdb_atoms_and_bfactors.py \
  --refined $PROJ/openmm/base_r3iter500/rank_03_pdb.openmm.pdb \
  --original $PROJ/openmm/base/rna_only_inputs/rank_03_pdb.pdb \
  --out $PROJ/openmm/base_r3iter500/rank_03_pdb.openmm.full.pdb
echo "DONE $(date)"
