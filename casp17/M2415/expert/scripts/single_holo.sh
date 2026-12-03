#!/bin/bash
set -e
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo_openmm
: site_modules cuda/12.8 gcc/12.3 2>/dev/null || true
cd $NUCLEO_REPO
echo "IN=$IN OUT=$OUT MKEY=$MKEY host=$(hostname)"
python3 projects/CAMPAIGN/iterations/iter02_feedback_hedges/scripts/holo_restrain_relax.py "$IN" "$OUT" "$MKEY" 3000
echo "DONE $(date)"
