#!/bin/bash
set -e
: site_modules cuda/12.8; : site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd "$NUCLEO_REPO"; export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
echo "Job: $LSB_JOBID Host: $(hostname) Date: $(date)"
python3 $PROJ/scripts/run_openmm_variant.py \
  --input-dir $PROJ/openmm/ahs_r34iter500/in --input-glob 'rank_*_pdb.pdb' \
  --out-dir $PROJ/openmm/ahs_r34iter500 --variant openmm_only --model-family v1 --openmm-iter 500
for r in 03 04; do
  python3 $PROJ/scripts/restore_pdb_atoms_and_bfactors.py \
    --refined $PROJ/openmm/ahs_r34iter500/rank_${r}_pdb.openmm.pdb \
    --original $PROJ/openmm/ahs/rna_only_inputs/rank_${r}_pdb.pdb \
    --out $PROJ/openmm/ahs_r34iter500/rank_${r}_pdb.openmm.full.pdb
done
echo "DONE $(date)"
