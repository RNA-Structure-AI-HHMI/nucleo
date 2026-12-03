#!/bin/bash
# Generation-side conditioning cell for the automate-workflow project.
# Required env (bsub -env): FLEET_SPEC, INPUT_JSON, OUTPUT_DIR
# Optional: N_SAMPLE=5 SEEDS=101,202,303 TOP_N=5 MAX_PER_CKPT=1 RANK_BY=plddt
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
WORK_DIR="$NUCLEO_REPO"; cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_MODEL_DTYPE=bf16
for v in FLEET_SPEC INPUT_JSON OUTPUT_DIR; do
  if [ -z "${!v}" ]; then echo "ERROR: $v must be set" >&2; exit 2; fi
done
export OUTPUT_DIR
# MSA/template dirs not needed (contact-only spec is use_msa/use_template false); set harmless defaults
export INPUT_MSA_DIR="${INPUT_MSA_DIR:-$WORK_DIR/$OUTPUT_DIR}"
export INPUT_TEMPLATES_DIR="${INPUT_TEMPLATES_DIR:-$WORK_DIR/$OUTPUT_DIR}"
N_SAMPLE="${N_SAMPLE:-5}"; SEEDS="${SEEDS:-101,202,303}"; TOP_N="${TOP_N:-5}"
MAX_PER_CKPT="${MAX_PER_CKPT:-1}"; RANK_BY="${RANK_BY:-plddt}"
mkdir -p "$OUTPUT_DIR"
echo "Job $LSB_JOBID on $(hostname) [$LSB_QUEUE]  $(date)"
echo "FLEET_SPEC=$FLEET_SPEC  INPUT_JSON=$INPUT_JSON  OUT=$OUTPUT_DIR  N_SAMPLE=$N_SAMPLE SEEDS=$SEEDS"
nvidia-smi -L 2>/dev/null | head -1
python3 fleet_predict.py --input_json "$INPUT_JSON" --fleet_spec "$FLEET_SPEC" \
  --n_sample "$N_SAMPLE" --seeds "$SEEDS" --top_n "$TOP_N" --max_per_ckpt "$MAX_PER_CKPT" \
  --rank_by "$RANK_BY" --postprocess none
echo "EXIT=$? $(date)"
