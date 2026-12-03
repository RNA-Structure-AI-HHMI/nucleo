#!/bin/bash
# OpenMM amber14-all unrestrained minimization (max_iter=100, v1) on the
# BASE + AHS top-5 RNA-only inputs for R2390 (389 nt). Outputs rank_NN_pdb.openmm.pdb.
set -e
: site_modules cuda/12.8
: site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo
cd "$NUCLEO_REPO"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
echo "Job: $LSB_JOBID  Host: $(hostname)  Date: $(date)"
echo "GPU: $(nvidia-smi -L 2>/dev/null | head -1)"
for srv in base ahs; do
  echo "===== OpenMM $srv ====="
  python3 $PROJ/scripts/run_openmm_variant.py \
    --input-dir $PROJ/openmm/$srv/rna_only_inputs \
    --input-glob 'rank_*_pdb.pdb' \
    --out-dir $PROJ/openmm/$srv \
    --variant openmm_only \
    --model-family v1
done
echo "DONE $(date)"
