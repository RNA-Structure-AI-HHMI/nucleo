#!/bin/bash
# fleet_predict.py for R2365 — BASE server config.
#
# Fleet 0424 rMSA-ON (R2365 is the homolog-rich Tetrahymena group I intron).
#   - fleet_spec: calibrated_20260424.yaml (BASE) or calibrated_20260424_msa_both.yaml (AI_*) via FLEET_SPEC env
#   - fleet_inputs/R2365/ contains bare_input.json + A.a3m (input MSA) + A.templates.csv (JohnTBM)
#   - Template-aware ckpts (A2/A4) consume A.templates.csv
#
# Optional env:
#   N_SAMPLE=5, SEEDS=101,202,303, TOP_N=5, MAX_PER_CKPT=1,
#   RANK_BY=plddt, TIMEOUT=21600, CLEAN_OUTPUT=1

set -e
: site_modules cuda/12.8
: site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo

WORK_DIR="$NUCLEO_REPO"
cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export NUCLEO_DATA_ROOT

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_FORCE_TORCH_TRIMUL_N=4096
export NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1
export NUCLEO_MODEL_DTYPE=bf16
export NUCLEO_BLOCK_LOG_EVERY=4

PROJ="$WORK_DIR/projects/CAMPAIGN"
TARGET="R2365"
FLEET_SPEC="${FLEET_SPEC:-$PROJ/fleet_specs/calibrated_20260424.yaml}"
FLEET_TAG="${FLEET_TAG:-0424}"

N_SAMPLE="${N_SAMPLE:-5}"
SEEDS="${SEEDS:-404,505,606}"
TOP_N="${TOP_N:-5}"
MAX_PER_CKPT="${MAX_PER_CKPT:-1}"
RANK_BY="${RANK_BY:-plddt}"
TIMEOUT="${TIMEOUT:-21600}"

INPUT_JSON="${INPUT_JSON:-$PROJ/fleet_inputs/$TARGET/bare_input.json}"
export INPUT_MSA_DIR="${INPUT_MSA_DIR:-$PROJ/fleet_inputs/$TARGET}"
export INPUT_TEMPLATES_DIR="${INPUT_TEMPLATES_DIR:-$PROJ/fleet_inputs/$TARGET}"
export OUTPUT_DIR="${OUTPUT_DIR:-$PROJ/fleet_outputs_${FLEET_TAG}/$TARGET}"

if [ "${CLEAN_OUTPUT:-1}" = "1" ] && [ -d "$OUTPUT_DIR" ]; then
    echo "Clearing stale OUTPUT_DIR: $OUTPUT_DIR"
    rm -rf "$OUTPUT_DIR"
fi
mkdir -p "$OUTPUT_DIR"

echo "Job:           $LSB_JOBID"
echo "Host:          $(hostname)"
echo "Queue:         $LSB_QUEUE"
echo "Date:          $(date)"
echo "TARGET:        $TARGET"
echo "FLEET_SPEC:    $FLEET_SPEC"
echo "FLEET_TAG:     $FLEET_TAG"
echo "N_SAMPLE=$N_SAMPLE  SEEDS=$SEEDS  TOP_N=$TOP_N  MAX_PER_CKPT=$MAX_PER_CKPT  RANK_BY=$RANK_BY"
echo "INPUT_MSA_DIR: $INPUT_MSA_DIR (expected: A.a3m present → rMSA-on path)"
echo "INPUT_TEMPLATES_DIR: $INPUT_TEMPLATES_DIR (reads A.templates.csv from this dir)"
echo "OUTPUT_DIR:    $OUTPUT_DIR"
echo "GPU:           $(nvidia-smi -L 2>/dev/null | head -1)"
echo "-----------------------------------------------------------"

echo "INPUT_JSON:    $INPUT_JSON"
python3 "$WORK_DIR/fleet_predict.py" \
    --input_json "$INPUT_JSON" \
    --fleet_spec "$FLEET_SPEC" \
    --n_sample "$N_SAMPLE" \
    --seeds "$SEEDS" \
    --top_n "$TOP_N" \
    --rank_by "$RANK_BY" \
    --max_per_ckpt "$MAX_PER_CKPT" \
    --timeout_per_ckpt_seconds "$TIMEOUT" \
    --postprocess none

echo "DONE $(date)"
