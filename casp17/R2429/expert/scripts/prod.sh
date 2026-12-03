#!/bin/bash
# R2429 (PIE-V1) fleet launch. One arm per invocation so arms can be staggered across GPUs.
# Usage: prod.sh <ARM_DIR> <SEEDS_csv> <SPEC_relpath> <N_SAMPLE> <TAG>
#   ARM_DIR      subdir of fleet_inputs/ holding bare_input.json (+ A.a3m / A.templates.csv)
#   SPEC_relpath fleet spec, relative to $REPO (e.g. fleet_specs/calibrated_20260424_re0512_msa_both.yaml)
set -euo pipefail
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo

REPO=$NUCLEO_REPO
PROJ=$NUCLEO_REPO/projects/CAMPAIGN
ARM=${1:?arm dir under fleet_inputs/}
SEEDS=${2:?seeds csv}
SPEC=${3:?fleet spec relative to repo root}
NS=${4:-15}
TAG=${5:?tag}

cd $REPO
export INPUT_MSA_DIR=$PROJ/fleet_inputs/$ARM
export INPUT_TEMPLATES_DIR=$PROJ/fleet_inputs/$ARM
export OUTPUT_DIR=$PROJ/pool/${ARM}_${TAG}
mkdir -p $PROJ/pool

# provenance (repo convention: every per-job script writes its gitstate at launch time)
{ echo "arm=$ARM seeds=$SEEDS spec=$SPEC n_sample=$NS tag=$TAG"
  echo "date: $(date -Iseconds)"
  echo "HEAD: $(git -C $REPO rev-parse HEAD)"
  echo "branch: $(git -C $REPO rev-parse --abbrev-ref HEAD)"
  echo "--- uncommitted ---"; git -C $REPO status --porcelain | head -40
  echo "--- inputs ---"; ls -la $PROJ/fleet_inputs/$ARM
} > $PROJ/pool/${ARM}_${TAG}.gitstate.txt

python3 fleet_predict.py \
  --input_json $PROJ/fleet_inputs/$ARM/bare_input.json \
  --fleet_spec $REPO/$SPEC \
  --n_sample $NS --seeds $SEEDS --top_n 5 --max_per_ckpt 1 \
  --rank_by plddt --postprocess none

N=$(find $OUTPUT_DIR -name '*.cif' 2>/dev/null | grep -v fleet_top | wc -l)
echo "=== $ARM/$TAG done: $N CIFs -> $OUTPUT_DIR ==="
