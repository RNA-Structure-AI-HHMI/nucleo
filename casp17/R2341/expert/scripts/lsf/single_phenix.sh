#!/bin/bash
# One Phenix-clashscore shard. CPU-only (no GPU). Env via bsub -env: SHARD, NSHARDS.
# Phenix env is sourced BEFORE conda, then the phenix bin dir is re-appended to PATH
# so the conda env does not shadow phenix.clashscore (pattern from the prior campaign's
# run_phenix_top5.sh). The python script itself is pure-stdlib.
set -euo pipefail
source $PHENIX_HOME/phenix_env.sh
PHENIX_BIN_DIR=$(dirname "$(which phenix.clashscore)")
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo
export PATH="$PATH:$PHENIX_BIN_DIR"

cd "$NUCLEO_REPO"
which phenix.clashscore
python3 projects/CAMPAIGN/clash/run_phenix_shard.py
