#!/bin/bash
# Launch R2365 ITT overfits for all 5 sites (seq-only, lr 3e-4, 20 steps). Fast (~60nt).
set -e
WORK="$NUCLEO_REPO"; cd "$WORK"
P="$WORK/projects/CAMPAIGN/itt"; SINGLE="$P/lsf/train.sh"; LOG="$P/lsf/logs"; mkdir -p "$LOG"
QUEUE="${QUEUE:-gpu_a100}"
export STEPS=20 EVERY=5 LR=3e-4
for SITE in 42 46 43 19 17; do
  export SITE
  bsub -q "$QUEUE" -n 8 -gpu "num=1" -W 2:00 \
    -J "ittR2365_C${SITE}" -o "$LOG/train_C${SITE}.%J.out" -e "$LOG/train_C${SITE}.%J.err" \
    -env "all" < "$SINGLE"
  echo "submitted train C${SITE} (q=$QUEUE)"; sleep 2
done
echo "submitted 5 ITT train jobs"
