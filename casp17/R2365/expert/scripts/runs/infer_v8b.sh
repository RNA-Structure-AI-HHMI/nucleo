#!/bin/bash
# v8b: run ALL configs for one cytosine (template + engulf contacts) on the base ITT_contact
# ckpt. Env: SITE (req), SEEDS, NSAMPLE.
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
WORK_DIR="$NUCLEO_REPO"; cd "$WORK_DIR"; export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export NUCLEO_DATA_ROOT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_FORCE_TORCH_TRIMUL_N=4096 NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1 NUCLEO_MODEL_DTYPE=bf16
SITE="${SITE:?}"; SEEDS="${SEEDS:-404,505,606}"; NSAMPLE="${NSAMPLE:-5}"
PROJ="$WORK_DIR/projects/CAMPAIGN"; P="$PROJ/itt/v8"
export INPUT_MSA_DIR="$PROJ/fleet_inputs/msa_on" INPUT_TEMPLATES_DIR="$PROJ/fleet_inputs/msa_off"
echo "Job $LSB_JOBID v8b C${SITE} on $(hostname) $(date)"
for j in $PROJ/fleet_inputs/v8b/C${SITE}_*.json; do
  tag=$(basename "$j" .json)
  export OUTPUT_DIR="$P/infer_outputs_v8b/${tag}/R2365"
  [ -d "$OUTPUT_DIR" ] && rm -rf "$OUTPUT_DIR"; mkdir -p "$OUTPUT_DIR"
  echo "--- config $tag ---"
  python3 "$WORK_DIR/fleet_predict.py" --input_json "$j" \
    --fleet_spec "$P/fleet_specs/v8b_base.yaml" --n_sample "$NSAMPLE" --seeds "$SEEDS" \
    --top_n 5 --rank_by plddt --max_per_ckpt 5 --timeout_per_ckpt_seconds 14400 --postprocess none \
    || echo "  (config $tag failed, continuing)"
done
echo "DONE C${SITE} $(date)"
