#!/bin/bash
# Generic M2435 fleet-arm runner.
#   run_arm.sh <ARM_DIR_NAME> <SEEDS_csv> <SPEC_yaml> <N_SAMPLE> <TAG>
# Output -> pool/<ARM>__<TAG>/
set -euo pipefail
P=$NUCLEO_REPO/projects/CAMPAIGN
R=$NUCLEO_REPO
ARM=$1; SEEDS=$2; SPEC=$3; NS=$4; TAG=$5

eval "$(mamba shell hook --shell bash)"
mamba activate nucleo
: site_modules cuda/12.8 gcc/12.3 2>/dev/null || true

OUT=$P/pool/${ARM}__${TAG}
mkdir -p "$OUT"

# Provenance: HEAD + branch + uncommitted diff, recorded at LAUNCH time.
{
  echo "arm=$ARM seeds=$SEEDS spec=$SPEC n_sample=$NS tag=$TAG"
  echo "date=$(date -Is)  host=$(hostname)  job=${LSB_JOBID:-none}"
  echo "HEAD=$(git -C $R rev-parse HEAD)  branch=$(git -C $R rev-parse --abbrev-ref HEAD)"
  echo "--- uncommitted diff ---"
  git -C $R diff
} > "$OUT/gitstate.txt" 2>&1

cd $R
INPUT_MSA_DIR=$P/fleet_inputs/$ARM \
INPUT_TEMPLATES_DIR=$P/fleet_inputs/$ARM \
OUTPUT_DIR=$OUT \
python3 fleet_predict.py \
  --input_json $P/fleet_inputs/$ARM/bare_input.json \
  --fleet_spec $P/fleet_specs/$SPEC \
  --n_sample "$NS" --seeds "$SEEDS" \
  --top_n 5 --max_per_ckpt 1 --rank_by plddt --postprocess none

echo "=== CIF COUNT ==="
find "$OUT" -name '*.cif' -not -path '*_inputs*' | wc -l
