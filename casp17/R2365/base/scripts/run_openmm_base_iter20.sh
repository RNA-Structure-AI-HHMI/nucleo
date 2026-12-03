#!/bin/bash
set -e
: site_modules cuda/12.8; : site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd "$NUCLEO_REPO"; export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
echo "Job: $LSB_JOBID Host: $(hostname) Date: $(date)"
echo "=== BASE OpenMM iter=20 (mirrors AHS; supersedes earlier iter=100 run) ==="
python3 $PROJ/scripts/run_openmm_variant.py \
  --input-dir $PROJ/openmm/base/rna_only_inputs --input-glob 'rank_*_pdb.pdb' \
  --out-dir $PROJ/openmm/base --variant openmm_only --model-family v1 --openmm-iter 20
echo "DONE $(date)"
