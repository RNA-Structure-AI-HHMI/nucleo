#!/bin/bash
# AS-BUILT production sweep for the BASE pool (50 preds).
# Frozen calibrated_20260424 A2_complex_tpl (the only frozen ckpt that follows a
# protein 3D template) x {tok, atom} template variant x 5 seeds x N_sample 5.
# The atom variant is FILTERED OUT at selection (frozen ckpts ignore atom templates);
# both are run so the matrix is on record. Each cell = single_base_matrix.sh.
# Queue fallback: h200 -> h100 -> a100 -> l4.
#   bash projects/CAMPAIGN/lsf/submit_base_prod.sh
set -e
cd "$NUCLEO_REPO"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
QUEUE="${QUEUE:-gpu_a100}"; WALL="${WALL:-6:00}"
OUTROOT="${OUTROOT:-fleet_outputs_base_prod}"
SEEDS="${SEEDS:-101,202,303,404,505}"
mkdir -p "$PROJ/lsf/logs" "$PROJ/$OUTROOT"

git -C "$NUCLEO_REPO" rev-parse --short HEAD > "$PROJ/$OUTROOT/GITSTATE.txt"
{ echo "branch: $(git -C "$NUCLEO_REPO" rev-parse --abbrev-ref HEAD)";
  echo "--- uncommitted ---"; git -C "$NUCLEO_REPO" status --short; } >> "$PROJ/$OUTROOT/GITSTATE.txt"

for TPLMODE in tok atom; do
  export CKPT=A2_complex_tpl TPLMODE SEEDS OUTROOT
  bsub -q "$QUEUE" -n 4 -gpu "num=1" -W "$WALL" -J "M1377_base_${TPLMODE}" \
    -o "$PROJ/lsf/logs/base_${TPLMODE}.%J.out" \
    -e "$PROJ/lsf/logs/base_${TPLMODE}.%J.err" \
    -env all < "$PROJ/lsf/single_base_matrix.sh"
  sleep 4
done
echo "Submitted 2 BASE cells -> $OUTROOT. Watch: bjobs -w | grep M1377_base"
