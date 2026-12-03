#!/bin/bash
# Launch the 4 conditioned alternative-pose generation arms (pose-hedge redesign).
# Each: 8 seeds x 5 samples = 40 preds, MSA off, HBD token-tpl + RBD atom-tpl PINNED,
# only the interface contacts vary. ~3-6 min/cell on gpu_a100.
set -e
P=$NUCLEO_REPO/projects/CAMPAIGN
RUN=$P/lsf/run_predict.sh
LOG=$P/lsf/logs
mkdir -p "$LOG" "$P/strategy_posehedge/results"
export SEEDS=6001,6002,6003,6004,6005,6006,6007,6008
# provenance
( cd "$NUCLEO_REPO" && echo "HEAD $(git rev-parse HEAD) branch $(git rev-parse --abbrev-ref HEAD)"; \
  git status --porcelain | head ) > "$P/strategy_posehedge/results/gitstate.txt"

for arm in epitope_d epitope_b shifted_reg contact_free; do
  export INPUT=$P/strategy_posehedge/fleet_inputs/M1377_${arm}/bare_input.json
  export OUTDIR=$P/strategy_posehedge/fleet_outputs/${arm}
  export USEMSA=False TPL3D=True NSAMPLE=5
  bsub -J "ph_${arm}" -o "$LOG/ph_${arm}.%J.out" -e "$LOG/ph_${arm}.%J.err" \
       -q gpu_a100 -gpu "num=1" -n 4 -W 2:00 \
       -env "all" bash "$RUN"
  echo "submitted ph_${arm}  INPUT=$INPUT"
  sleep 2
done
