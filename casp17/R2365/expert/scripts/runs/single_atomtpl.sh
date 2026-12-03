#!/bin/bash
#BSUB -n 8
#BSUB -q gpu_a100
#BSUB -gpu "num=1"
#BSUB -W 4:00
#
# One cell of the R2365 atom-template pocket pool: ITT_contact with an atom-level GTP.C
# template (fleet_specs/atomtpl_msaon.yaml; use_atom_template:true -> enable_atom_template).
# Required env (bsub -env): C (cytosine), TPL (GC|CG). Optional: SEEDS, N_SAMPLE, POOL_DIR.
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

: "${C:?must set C via bsub -env}"
: "${TPL:?must set TPL via bsub -env (GC|CG)}"
PROJ="$WORK_DIR/projects/CAMPAIGN"; TARGET="R2365"
FLEET_SPEC="$PROJ/fleet_specs/atomtpl_msaon.yaml"
N_SAMPLE="${N_SAMPLE:-5}"; SEEDS="${SEEDS:-404,505,606}"
INPUT_JSON="$PROJ/fleet_inputs/atomtpl_${VARIANT:-}C${C}_${TPL}.json"
export INPUT_MSA_DIR="$PROJ/fleet_inputs/msa_on"
export INPUT_TEMPLATES_DIR="$PROJ/fleet_inputs/msa_off"
export OUTPUT_DIR="$PROJ/${POOL_DIR:-atomtpl_outputs}/R2365_C${C}_${TPL}/$TARGET"
[ "${CLEAN_OUTPUT:-1}" = "1" ] && [ -d "$OUTPUT_DIR" ] && rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

echo "Job $LSB_JOBID  Host $(hostname)  C${C} ${TPL}  $(date)"
echo "INPUT_JSON: $INPUT_JSON"
python3 "$WORK_DIR/fleet_predict.py" \
    --input_json "$INPUT_JSON" --fleet_spec "$FLEET_SPEC" \
    --n_sample "$N_SAMPLE" --seeds "$SEEDS" --top_n 5 --rank_by plddt \
    --max_per_ckpt 1 --timeout_per_ckpt_seconds 14400 --postprocess none
echo "DONE $(date)"
