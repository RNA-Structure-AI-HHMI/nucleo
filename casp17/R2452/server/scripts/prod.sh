#!/bin/bash
# R2452 (drz-Mtgn-1, 51 nt minimal HDV-like ribozyme, monomer) fleet launch.
# One arm per invocation so arms stagger across GPUs.
# Usage: prod.sh <ARMDIR> <SEEDS_csv> <SPEC_abs_or_repo_rel> <N_SAMPLE> <TAG>
set -euo pipefail
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo

REPO=$NUCLEO_REPO
PROJ=$REPO/projects/CAMPAIGN
ARMDIR=${1:?fleet_inputs subdir (R2452 | R2452_ext)}
SEEDS=${2:?seeds csv}
SPEC=${3:?fleet spec (abs path, or relative to repo root)}
NS=${4:-15}
TAG=${5:?tag}

case "$SPEC" in /*) SPEC_ABS="$SPEC";; *) SPEC_ABS="$REPO/$SPEC";; esac

cd $REPO
export INPUT_MSA_DIR=$PROJ/fleet_inputs/$ARMDIR
export INPUT_TEMPLATES_DIR=$PROJ/fleet_inputs/$ARMDIR
export OUTPUT_DIR=$PROJ/pool/$TAG
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $PROJ/pool

{ echo "arm=$ARMDIR seeds=$SEEDS spec=$SPEC_ABS n_sample=$NS tag=$TAG"
  echo "date: $(date -Iseconds)"
  echo "HEAD: $(git -C $REPO rev-parse HEAD)"
  echo "branch: $(git -C $REPO rev-parse --abbrev-ref HEAD)"
  echo "--- uncommitted ---"; git -C $REPO status --porcelain | head -40
  echo "--- inputs ---"; ls -lL $PROJ/fleet_inputs/$ARMDIR
  echo "--- template target ---"; readlink -f $PROJ/fleet_inputs/$ARMDIR/A.templates.csv
  echo "--- input json ---"; cat $PROJ/fleet_inputs/$ARMDIR/bare_input.json
} > $PROJ/pool/${TAG}.gitstate.txt

python3 fleet_predict.py \
  --input_json $PROJ/fleet_inputs/$ARMDIR/bare_input.json \
  --fleet_spec $SPEC_ABS \
  --n_sample $NS --seeds $SEEDS --top_n 5 --max_per_ckpt 1 \
  --rank_by plddt --postprocess none

N=$(find $OUTPUT_DIR -name '*.cif' 2>/dev/null | grep -v fleet_top | wc -l)
NCELL=$(python3 -c "import yaml,sys;print(len(yaml.safe_load(open('$SPEC_ABS'))['checkpoints']))")
NSEED=$(echo $SEEDS | tr ',' '\n' | wc -l)
echo "=== $TAG done: $N CIFs (expected $((NCELL*NS*NSEED)) = ${NCELL}cell x ${NS}samp x ${NSEED}seed) -> $OUTPUT_DIR ==="
