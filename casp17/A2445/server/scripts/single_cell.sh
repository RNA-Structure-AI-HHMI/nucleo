#!/bin/bash
# fleet_predict.py for ONE A2445 ensemble cell. CELL env selects the per-cell spec.
# Writes ALL predictions to $OUTPUT_DIR (pool/<cell>); we harvest every CIF later (ignore top_n).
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
export NUCLEO_BLOCK_LOG_EVERY=8

PROJ="$WORK_DIR/projects/CAMPAIGN"
TARGET=A2445
CELL="${CELL:?set CELL to a per-cell spec basename}"
FLEET_SPEC="$PROJ/fleet_specs_a2445/${CELL}.yaml"

N_SAMPLE="${N_SAMPLE:-20}"
SEEDS="${SEEDS:-101,202,303}"
TOP_N="${TOP_N:-5}"
RANK_BY="${RANK_BY:-plddt}"
MAX_PER_CKPT="${MAX_PER_CKPT:-1}"
TIMEOUT="${TIMEOUT:-21600}"

# overridable via env (default = the standard inputs/pool); used by experiment variants
export INPUT_MSA_DIR="${TPL_DIR_OVERRIDE:-$PROJ/fleet_inputs/$TARGET}"
export INPUT_TEMPLATES_DIR="${TPL_DIR_OVERRIDE:-$PROJ/fleet_inputs/$TARGET}"
export OUTPUT_DIR="${POOL_ROOT:-$PROJ/pool}/$CELL"

if [ -d "$OUTPUT_DIR" ]; then rm -rf "$OUTPUT_DIR"; fi
mkdir -p "$OUTPUT_DIR"

# provenance
{ echo "HEAD $(git rev-parse HEAD)"; echo "branch $(git rev-parse --abbrev-ref HEAD)";
  echo "date $(date)"; echo "--- git diff --stat ---"; git diff --stat; } \
  > "$PROJ/pool/${CELL}.gitstate.txt" 2>/dev/null || true

echo "Job:$LSB_JOBID Host:$(hostname) Queue:$LSB_QUEUE CELL:$CELL"
echo "SPEC:$FLEET_SPEC  N_SAMPLE=$N_SAMPLE SEEDS=$SEEDS"
echo "GPU: $(nvidia-smi -L 2>/dev/null | head -1)"
echo "----------------------------------------------------------------"

python3 "$WORK_DIR/fleet_predict.py" \
    --input_json "$PROJ/fleet_inputs/$TARGET/bare_input.json" \
    --fleet_spec "$FLEET_SPEC" \
    --n_sample "$N_SAMPLE" \
    --seeds "$SEEDS" \
    --top_n "$TOP_N" \
    --rank_by "$RANK_BY" \
    --max_per_ckpt "$MAX_PER_CKPT" \
    --timeout_per_ckpt_seconds "$TIMEOUT" \
    --postprocess none

echo "DONE $CELL $(date)"
