#!/bin/bash
# AS-BUILT production sweep for the AHS / AI_HHMI pool (150 preds, 0 chain breaks).
# Reconstructed driver for the 4 inference cells that produced the shipped picks.
# Each cell = single_ahs_prod.sh with env MODE/MSAON/SEEDS/OUTROOT.
#   mode (a) HBD-free  : 10 seeds  x {msa0,msa1} x N_sample 5 = 100 preds
#   mode (b) HBD-guided:  5 seeds  x {msa0,msa1} x N_sample 5 =  50 preds
# SEEDS has commas -> EXPORT it and rely on `-env all` forwarding (never put a
#    comma value inside `-env "all,VAR=.."`; commas delimit vars there).
# Queue fallback: h200 -> h100 -> a100 -> l4.
#   bash projects/CAMPAIGN/lsf/submit_ahs_prod.sh
#   QUEUE=gpu_h100 bash .../submit_ahs_prod.sh
set -e
cd "$NUCLEO_REPO"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
QUEUE="${QUEUE:-gpu_a100}"; WALL="${WALL:-6:00}"
OUTROOT="${OUTROOT:-fleet_outputs_ahs_prod}"
SEEDS_A="${SEEDS_A:-101,202,303,404,505,606,707,808,909,1010}"   # mode (a): 10 seeds
SEEDS_B="${SEEDS_B:-101,202,303,404,505}"                        # mode (b):  5 seeds
mkdir -p "$PROJ/lsf/logs" "$PROJ/$OUTROOT"

# pin the code state that produced this pool (the convention the cells didn't emit)
git -C "$NUCLEO_REPO" rev-parse --short HEAD > "$PROJ/$OUTROOT/GITSTATE.txt"
{ echo "branch: $(git -C "$NUCLEO_REPO" rev-parse --abbrev-ref HEAD)";
  echo "--- uncommitted ---"; git -C "$NUCLEO_REPO" status --short; } >> "$PROJ/$OUTROOT/GITSTATE.txt"

submit () {  # MODE MSAON SEEDS
  local MODE="$1" MSAON="$2" SEEDS="$3"
  export MODE MSAON SEEDS OUTROOT
  bsub -q "$QUEUE" -n 4 -gpu "num=1" -W "$WALL" -J "M1377_ahs_${MODE}_msa${MSAON}" \
    -o "$PROJ/lsf/logs/ahs_${MODE}_msa${MSAON}.%J.out" \
    -e "$PROJ/lsf/logs/ahs_${MODE}_msa${MSAON}.%J.err" \
    -env all < "$PROJ/lsf/single_ahs_prod.sh"
  sleep 4
}

submit a 0 "$SEEDS_A"
submit a 1 "$SEEDS_A"
submit b 0 "$SEEDS_B"
submit b 1 "$SEEDS_B"
echo "Submitted 4 AHS cells -> $OUTROOT. Watch: bjobs -w | grep M1377_ahs"
