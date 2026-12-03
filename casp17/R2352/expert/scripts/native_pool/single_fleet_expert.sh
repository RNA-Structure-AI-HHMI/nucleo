#!/bin/bash
# Generic expert-fleet cell for R2350-R2353 TLR conditioning.
# Env (required): TARGET, FLEET_SPEC, FLEET_TAG
# Env (optional): INPUT_MSA_DIR (a3m dir; ignored if spec use_msa:false),
#                 INPUT_TEMPLATES_DIR (A.templates.csv dir), OUTPUT_DIR,
#                 N_SAMPLE=5 SEEDS=101,202,303 TOP_N=5 MAX_PER_CKPT=1 RANK_BY=plddt
set -e
: site_modules cuda/12.8
: site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo

WORK_DIR="$NUCLEO_REPO"; cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_FORCE_TORCH_TRIMUL_N=4096
export NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1
export NUCLEO_MODEL_DTYPE=bf16
export NUCLEO_BLOCK_LOG_EVERY=8

PROJ="$WORK_DIR/projects/CAMPAIGN"
TARGET="${TARGET:?set TARGET}"
FLEET_SPEC="${FLEET_SPEC:?set FLEET_SPEC}"
FLEET_TAG="${FLEET_TAG:?set FLEET_TAG}"
N_SAMPLE="${N_SAMPLE:-5}"; SEEDS="${SEEDS:-101,202,303}"
TOP_N="${TOP_N:-5}"; MAX_PER_CKPT="${MAX_PER_CKPT:-1}"; RANK_BY="${RANK_BY:-plddt}"
TIMEOUT="${TIMEOUT:-32400}"

export INPUT_MSA_DIR="${INPUT_MSA_DIR:-$PROJ/fleet_inputs/$TARGET}"
export INPUT_TEMPLATES_DIR="${INPUT_TEMPLATES_DIR:-$PROJ/fleet_inputs/$TARGET}"
export OUTPUT_DIR="${OUTPUT_DIR:-$PROJ/fleet_outputs_expert/$FLEET_TAG/$TARGET}"
[ "${CLEAN_OUTPUT:-1}" = "1" ] && [ -d "$OUTPUT_DIR" ] && rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

echo "Job $LSB_JOBID on $(hostname) [$LSB_QUEUE] $(date)"
echo "TARGET=$TARGET  FLEET_SPEC=$(basename $FLEET_SPEC)  FLEET_TAG=$FLEET_TAG"
echo "INPUT_MSA_DIR=$INPUT_MSA_DIR"
echo "INPUT_TEMPLATES_DIR=$INPUT_TEMPLATES_DIR  (A.templates.csv: $(ls $INPUT_TEMPLATES_DIR/A.templates.csv 2>/dev/null||echo none))"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "GPU: $(nvidia-smi -L 2>/dev/null | head -1)"
echo "------------------------------------------------------------"

python3 "$WORK_DIR/fleet_predict.py" \
    --input_json "$PROJ/fleet_inputs/$TARGET/bare_input.json" \
    --fleet_spec "$FLEET_SPEC" \
    --n_sample "$N_SAMPLE" --seeds "$SEEDS" \
    --top_n "$TOP_N" --rank_by "$RANK_BY" --max_per_ckpt "$MAX_PER_CKPT" \
    --timeout_per_ckpt_seconds "$TIMEOUT" \
    --postprocess none

echo "DONE $(date)"
