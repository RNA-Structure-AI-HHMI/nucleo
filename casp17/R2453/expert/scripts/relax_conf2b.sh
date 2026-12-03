#!/bin/bash
#BSUB -n 4
#BSUB -W 0:55
#
# Hoogsteen-restrained OpenMM relax of the three constructed conformation-2b candidates.
# Iteration count is SWEPT, not assumed -- it is not monotonic.
set -euo pipefail
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo
WORK=$NUCLEO_REPO
PROJ="$WORK/projects/CAMPAIGN"
cd "$PROJ"
export PYTHONPATH="$WORK:${PYTHONPATH:-}"
export NUCLEO_DATA_ROOT
echo "=== restrained relax of the conf2b candidates  $(date) ==="
sha256sum itt/conf2b/cand0.pdb itt/conf2b/cand2.pdb itt/conf2b/cand6.pdb
python scripts/relax_restrained.py \
  --picks itt/conf2b/cand0.pdb itt/conf2b/cand2.pdb itt/conf2b/cand6.pdb \
  --out itt/conf2b/restr \
  --iters 10,25,50,100,250
echo "exit=$?  $(date)"
