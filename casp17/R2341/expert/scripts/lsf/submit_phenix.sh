#!/bin/bash
# Fan out the Phenix clashscore over both R2341 prediction pools as NSHARDS CPU jobs.
# Embarrassingly parallel: ~290 structures / NSHARDS each (~8 s/structure).
# CPU jobs are auto-routed by runtime on the cluster LSF (no -q needed); -W 0:30 keeps
# us in the short queue. Run from anywhere.
set -euo pipefail
cd "$NUCLEO_REPO"

NSHARDS="${NSHARDS:-10}"
WALL="${WALL:-0:30}"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
LSF_LOGS="$PROJ/lsf/logs/phenix_clash"
mkdir -p "$LSF_LOGS"

for S in $(seq 0 $((NSHARDS - 1))); do
  bsub \
    -J "R2341_phenix_${S}of${NSHARDS}" \
    -n 2 -W "$WALL" \
    -o "$LSF_LOGS/phenix.${S}of${NSHARDS}.%J.out" \
    -e "$LSF_LOGS/phenix.${S}of${NSHARDS}.%J.err" \
    -env "all,SHARD=$S,NSHARDS=$NSHARDS" \
    < "$PROJ/lsf/phenix_clash/single_phenix.sh"
  sleep 1   # small stagger so LSF spreads jobs across hosts
done

echo "submitted $NSHARDS phenix shard jobs (NSHARDS=$NSHARDS, WALL=$WALL)."
echo "merge when done: python3 $PROJ/clash/merge_phenix.py"
