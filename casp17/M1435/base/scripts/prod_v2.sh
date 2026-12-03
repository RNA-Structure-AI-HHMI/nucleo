#!/bin/bash
set -euo pipefail
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
REPO=$NUCLEO_REPO; PROJ=$REPO/projects/CAMPAIGN
ARM=${1:?arm}; SEED=${2:?seed}; SPEC=${3:?spec}; NS=${4:-15}
cd $REPO
export INPUT_MSA_DIR=$PROJ/fleet_inputs_v2/$ARM
export INPUT_TEMPLATES_DIR=$PROJ/fleet_inputs_v2/$ARM
export OUTPUT_DIR=$PROJ/pool_v2/${ARM}_s${SEED}
mkdir -p $PROJ/pool_v2
{ echo "HEAD: $(git rev-parse HEAD)"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "spec: $SPEC arm: $ARM seed: $SEED";
  git status --porcelain; git diff --stat nucleo/data/infer_data_pipeline_rna.py; } > $PROJ/pool_v2/${ARM}_s${SEED}.gitstate.txt
python3 fleet_predict.py --input_json $PROJ/fleet_inputs_v2/$ARM/bare_input.json \
  --fleet_spec $PROJ/$SPEC --n_sample $NS --seeds $SEED --top_n 5 --max_per_ckpt 1 --rank_by plddt --postprocess none
echo "=== CIFs: $(find $OUTPUT_DIR -name '*.cif' | grep -v fleet_top | wc -l) ==="
