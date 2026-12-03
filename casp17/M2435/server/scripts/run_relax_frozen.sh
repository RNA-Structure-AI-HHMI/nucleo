#!/bin/bash
set -euo pipefail
P=$NUCLEO_REPO/projects/CAMPAIGN
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
: site_modules cuda/12.8 gcc/12.3 2>/dev/null || true
SET=$1; CH=$2; K=$3; SCOPE=$4; TAG=$5
cd $P
python3 scripts/relax_picks_frozen.py --picks ${SET}_chunks/$CH --out ${SET}_${TAG}/$CH \
  --k-kcal $K --scope "$SCOPE" --max-iter 100
