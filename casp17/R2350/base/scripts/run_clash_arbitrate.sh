#!/bin/bash
set -euo pipefail
source $PHENIX_HOME/phenix_env.sh
PHENIX_BIN_DIR=$(dirname "$(which phenix.clashscore)")
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo
export PATH="$PATH:$PHENIX_BIN_DIR"
cd "$NUCLEO_REPO"
echo "Job: $LSB_JOBID  Host: $(hostname)  Date: $(date)"
python3 projects/CAMPAIGN/scripts/clash_arbitrate.py
echo "DONE $(date)"
