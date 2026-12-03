#!/bin/bash
# Generic fleet_predict.py cell for R2387. Parametrized by env so submit_all.sh can
# launch BASE / AHS-2tpl / AHS-1tpl / specialist variants from one script.
#
# Required env (bsub -env):
#   FLEET_SPEC      path to a fleet spec yaml
#   INPUT_JSON      path to the predict_rna input JSON (holo for 0424; conditioning for specialist)
#   OUTPUT_DIR      where fleet_predict writes
# Optional:
#   INPUT_MSA_DIR        (default fleet_inputs/R2387)  — must hold A.a3m
#   INPUT_TEMPLATES_DIR  (default fleet_inputs/R2387)  — holds A.templates.csv (template ckpts)
#   N_SAMPLE=5  SEEDS=101,202,303  TOP_N=5  MAX_PER_CKPT=1  RANK_BY=plddt  TIMEOUT=21600
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
WORK_DIR="$NUCLEO_REPO"; cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_FORCE_TORCH_TRIMUL_N=4096
export NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1
export NUCLEO_MODEL_DTYPE=bf16

PROJ="$WORK_DIR/projects/CAMPAIGN"; TARGET="R2387"
for v in FLEET_SPEC INPUT_JSON OUTPUT_DIR; do
  if [ -z "${!v}" ]; then echo "ERROR: $v must be set" >&2; exit 2; fi
done
export INPUT_MSA_DIR="${INPUT_MSA_DIR:-$PROJ/fleet_inputs/$TARGET}"
export INPUT_TEMPLATES_DIR="${INPUT_TEMPLATES_DIR:-$PROJ/fleet_inputs/$TARGET}"
export OUTPUT_DIR
N_SAMPLE="${N_SAMPLE:-5}"; SEEDS="${SEEDS:-101,202,303}"; TOP_N="${TOP_N:-5}"
MAX_PER_CKPT="${MAX_PER_CKPT:-1}"; RANK_BY="${RANK_BY:-plddt}"; TIMEOUT="${TIMEOUT:-21600}"
[ "${CLEAN_OUTPUT:-1}" = "1" ] && [ -d "$OUTPUT_DIR" ] && mv "$OUTPUT_DIR" "${OUTPUT_DIR}.stale.$$" 2>/dev/null || true
mkdir -p "$OUTPUT_DIR"

# provenance
GITSTATE="$OUTPUT_DIR/gitstate.txt"
{ echo "HEAD $(git -C "$WORK_DIR" rev-parse HEAD 2>/dev/null)"; echo "branch $(git -C "$WORK_DIR" branch --show-current 2>/dev/null)"; echo "date $(date)"; } > "$GITSTATE" 2>/dev/null || true

echo "Job $LSB_JOBID on $(hostname) [$LSB_QUEUE]  $(date)"
echo "FLEET_SPEC=$FLEET_SPEC"; echo "INPUT_JSON=$INPUT_JSON"
echo "MSA_DIR=$INPUT_MSA_DIR  TPL_DIR=$INPUT_TEMPLATES_DIR  OUT=$OUTPUT_DIR"
echo "N_SAMPLE=$N_SAMPLE SEEDS=$SEEDS TOP_N=$TOP_N MAX_PER_CKPT=$MAX_PER_CKPT RANK_BY=$RANK_BY"
nvidia-smi -L 2>/dev/null | head -1
echo "------------------------------------------------------------"
python3 "$WORK_DIR/fleet_predict.py" \
    --input_json "$INPUT_JSON" --fleet_spec "$FLEET_SPEC" \
    --n_sample "$N_SAMPLE" --seeds "$SEEDS" --top_n "$TOP_N" --rank_by "$RANK_BY" \
    --max_per_ckpt "$MAX_PER_CKPT" --timeout_per_ckpt_seconds "$TIMEOUT" \
    --postprocess none
echo "DONE $(date)"
