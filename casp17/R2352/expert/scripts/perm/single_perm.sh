#!/bin/bash
# One conditioning-permutation cell for the v341_3cond p@0.95 atom-template ckpt (R2352).
# Env: CELL INPUT_JSON USE_MSA ENABLE_3D DUMP_DIR SEEDS N_SAMPLE CKPT_DIR MODEL_NAME
set -e
: site_modules cuda/12.8
: site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo
WORK_DIR="$NUCLEO_REPO"; cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Job $LSB_JOBID on $(hostname) [$LSB_QUEUE] $(date)"
echo "CELL=$CELL USE_MSA=$USE_MSA ENABLE_3D=$ENABLE_3D"
echo "INPUT_JSON=$INPUT_JSON"
echo "GPU: $(nvidia-smi -L 2>/dev/null | head -1)"

python3 runner/predict_rna.py \
    --input_json "$INPUT_JSON" \
    --load_checkpoint_dir "$CKPT_DIR" \
    --model_name "$MODEL_NAME" \
    --load_strict False \
    --dump_dir "$DUMP_DIR" \
    --seeds "$SEEDS" \
    --sample_diffusion.N_step 200 \
    --sample_diffusion.N_sample "$N_SAMPLE" \
    --max_atom_templates 3 \
    --use_msa "$USE_MSA" \
    --use_wandb False \
    --data.template.enable_3D "$ENABLE_3D" \
    --data.template.enable_contact False \
    --data.template.enable_2D False \
    --data.template.enable_1D False \
    --data.template.enable_atom_template True \
    --data.template.atom_template_inject_mode both \
    --inference_dropout True \
    --num_workers 4

echo "DONE $? $(date)"
