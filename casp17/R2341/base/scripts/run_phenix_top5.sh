#!/bin/bash
set -euo pipefail
PROJ=$NUCLEO_REPO/projects/CAMPAIGN
source $PHENIX_HOME/phenix_env.sh
PHENIX_BIN_DIR=$(dirname "$(which phenix.clashscore)")
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo
export PATH="$PATH:$PHENIX_BIN_DIR"
cd "$PROJ"
which phenix.clashscore
python3 scripts/run_phenix_top5.py
