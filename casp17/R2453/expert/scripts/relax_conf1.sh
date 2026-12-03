#!/bin/bash
#BSUB -n 4
#BSUB -W 0:55
#
# Hoogsteen-restrained OpenMM relax of the v9 slot-2 replacement.
#
# Run as a cluster job rather than inline: the inline attempts kept getting queued behind a
# long pool scan or killed by pattern-matching pkill, and a batch job is independent of this
# session entirely.
#
# Iteration count is SWEPT, not assumed. It is not monotonic -- on an earlier model 25 iters
# was worse than 10 and 100 produced NaN, while 50 was clean. The scorer picks per model.

set -euo pipefail
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo

WORK=$NUCLEO_REPO
PROJ="$WORK/projects/CAMPAIGN"
cd "$PROJ"
export PYTHONPATH="$WORK:${PYTHONPATH:-}"
export NUCLEO_DATA_ROOT

echo "=== restrained relax of itt/conf1/conf1_raw.cif  $(date) ==="
sha256sum itt/conf1/conf1_raw.cif

python scripts/relax_restrained.py \
  --picks itt/conf1/conf1_raw.cif \
  --out itt/conf1/restr \
  --iters 10,25,50,100,250,500

echo "exit=$?  $(date)"
ls -la itt/conf1/restr/*/ 2>/dev/null | head -20
