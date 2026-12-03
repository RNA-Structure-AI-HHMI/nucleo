#!/bin/bash
# Full-complex OpenMM relax of one M2415 declashed pick on a GPU. env: IN, OUT, ITER.
set -e
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo_openmm
: site_modules cuda/12.8 gcc/12.3 2>/dev/null || true
cd $NUCLEO_REPO
PROJ=projects/CAMPAIGN
echo "IN=$IN OUT=$OUT ITER=${ITER:-3000} host=$(hostname) gpu=$(nvidia-smi -L 2>/dev/null | head -1)"
python3 $PROJ/scripts/relax_complex.py "$IN" "$OUT" "${ITER:-3000}"
echo "DONE $(date)"
