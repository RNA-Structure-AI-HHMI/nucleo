#!/bin/bash
# Run predict_rna.py for R2341 with the new 4-PDB RRE-SLII template set.
# Raw predictions only (--ranking.top_n 0, no postprocess) so the 60 new
# samples can be unioned with the 150 from fleet_outputs_0424_msa_both/ for
# a combined ranking later.
#
# Required env (via bsub -env):
#   CKPT_NAME   — A2_complex_tpl | A4_rnaonly_tpl
#   MSA_MODE    — on | off
#
# Optional:
#   SEEDS=101,202,303
#   N_SAMPLE=5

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

if [ -z "${CKPT_NAME:-}" ]; then echo "ERROR: CKPT_NAME must be set" >&2; exit 2; fi
if [ -z "${MSA_MODE:-}" ]; then echo "ERROR: MSA_MODE must be set (on|off)" >&2; exit 2; fi

case "$MSA_MODE" in
  on)  USE_MSA=True;  INPUT_BASENAME=input_4fresh_tpl_msaon.json  ;;
  off) USE_MSA=False; INPUT_BASENAME=input_4fresh_tpl_msaoff.json ;;
  *)   echo "ERROR: MSA_MODE must be 'on' or 'off' (got $MSA_MODE)" >&2; exit 2 ;;
esac

SEEDS="${SEEDS:-101,202,303}"
N_SAMPLE="${N_SAMPLE:-5}"

PROJ="$WORK_DIR/projects/CAMPAIGN"
INPUT_JSON="$PROJ/fleet_inputs/R2341/$INPUT_BASENAME"
DUMP_DIR="$PROJ/output_4fresh_tpl/${CKPT_NAME}_msa${MSA_MODE}"
CKPT_DIR="$WORK_DIR/release_data/checkpoints/calibrated_20260424"

if [ ! -f "$INPUT_JSON" ]; then echo "ERROR: $INPUT_JSON missing" >&2; exit 2; fi
if [ ! -f "$CKPT_DIR/${CKPT_NAME}.pt" ]; then echo "ERROR: $CKPT_DIR/${CKPT_NAME}.pt missing" >&2; exit 2; fi
mkdir -p "$DUMP_DIR"

echo "Job:        $LSB_JOBID"
echo "Host:       $(hostname)"
echo "Queue:      $LSB_QUEUE"
echo "Date:       $(date)"
echo "CKPT_NAME:  $CKPT_NAME"
echo "MSA_MODE:   $MSA_MODE  (--use_msa $USE_MSA)"
echo "INPUT_JSON: $INPUT_JSON"
echo "DUMP_DIR:   $DUMP_DIR"
echo "SEEDS:      $SEEDS"
echo "N_SAMPLE:   $N_SAMPLE"
echo "GPU:        $(nvidia-smi -L 2>/dev/null | head -1)"
echo "------------------------------------------------------"

python3 ./runner/predict_rna.py \
    --input_json_path "$INPUT_JSON" \
    --dump_dir "$DUMP_DIR" \
    --load_checkpoint_dir "$CKPT_DIR" \
    --model_name "$CKPT_NAME" \
    --seeds "$SEEDS" \
    --sample_diffusion.N_sample "$N_SAMPLE" \
    --inference_dropout True \
    --use_msa "$USE_MSA" \
    --data.template.enable_3D True \
    --data.template.enable_contact False \
    --data.template.enable_2D False \
    --data.template.enable_1D False \
    --data.template.enable_atom_template False \
    --use_wandb False \
    --num_workers 0 \
    --load_strict False \
    --triangle_attention torch \
    --triangle_multiplicative torch \
    --ranking.top_n 0 \
    --postprocess.recipe none

echo "DONE $(date)"
