#!/bin/bash
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd "$NUCLEO_REPO"; export PYTHONPATH="${PYTHONPATH}:$(pwd)"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
SCRIPT="$PROJ/scripts/relax_holo_nad_bb.py"
DIR="$PROJ/20260619_R2387_itt/holo_relax_combv3"

for rank in 01 02 03 04 05; do
    in_pdb="$DIR/rank_${rank}_in.pdb"
    out_pdb="$DIR/rank_${rank}_holo.pdb"
    echo "Relaxing rank ${rank}: $in_pdb -> $out_pdb"
    python3 "$SCRIPT" "$in_pdb" "$out_pdb" && echo "  DONE rank ${rank}" || echo "  FAILED rank ${rank}"
done
echo "ALL DONE $(date)"
