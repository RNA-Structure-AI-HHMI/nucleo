#!/bin/bash
set -euo pipefail
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
REPO=$NUCLEO_REPO; PROJ=$REPO/projects/CAMPAIGN
ARM=${1:?arm}; SEEDS=${2:?seeds csv}; SPEC=${3:?spec}; NS=${4:-20}; TAG=${5:?tag}
cd $REPO
export INPUT_MSA_DIR=$PROJ/fleet_inputs_v2/$ARM
export INPUT_TEMPLATES_DIR=$PROJ/fleet_inputs_v2/$ARM
export OUTPUT_DIR=$PROJ/pool_v2/${ARM}_${TAG}
mkdir -p $PROJ/pool_v2
{ echo "arm=$ARM seeds=$SEEDS spec=$SPEC ns=$NS"; git -C $REPO rev-parse HEAD; } > $PROJ/pool_v2/${ARM}_${TAG}.gitstate.txt
python3 fleet_predict.py --input_json $PROJ/fleet_inputs_v2/$ARM/bare_input.json \
  --fleet_spec $PROJ/$SPEC --n_sample $NS --seeds $SEEDS --top_n 5 --max_per_ckpt 1 --rank_by plddt --postprocess none
echo "=== CIFs: $(find $OUTPUT_DIR -name '*.cif' | grep -v fleet_top | wc -l) ==="
