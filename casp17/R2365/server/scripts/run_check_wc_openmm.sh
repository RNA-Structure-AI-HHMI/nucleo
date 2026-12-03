#!/bin/bash
set -euo pipefail
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd "$NUCLEO_REPO"; export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
echo "Job: $LSB_JOBID Host: $(hostname) Date: $(date)"
python3 $PROJ/scripts/check_wc_after_openmm.py
echo "DONE $(date)"
