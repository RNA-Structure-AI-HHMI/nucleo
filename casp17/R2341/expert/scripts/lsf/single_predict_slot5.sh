#!/bin/bash
# Slot-5 forced-4-SL contact-conditioned prediction for R2341.
# New ckpt (chemmap_v2 ligand-conditioning, per_modality embedder) + 4-SL contact map.
# Env: USE_MSA (True|False), TAG (msaoff|msaon), INPUT_JSON (optional override).
set -e
: site_modules cuda/12.8
: site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo
cd "$NUCLEO_REPO"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_MODEL_DTYPE=bf16

EXP="$NUCLEO_REPO/projects/CAMPAIGN"
USE_MSA="${USE_MSA:-False}"
TAG="${TAG:-msaoff}"
INPUT_JSON="${INPUT_JSON:-$EXP/fleet_inputs/input_contacts_4SL.json}"
CKPT_DIR="$EXP/slot5_ckpt"
DUMP="$EXP/slot5_outputs/$TAG"
mkdir -p "$DUMP"

echo "Job $LSB_JOBID  host $(hostname)  $(date)"
echo "USE_MSA=$USE_MSA  TAG=$TAG  INPUT_JSON=$INPUT_JSON"
echo "GPU: $(nvidia-smi -L 2>/dev/null | head -1)"
echo "------------------------------------------------------"

python3 ./runner/predict_rna.py \
    --input_json_path "$INPUT_JSON" \
    --dump_dir "$DUMP" \
    --load_checkpoint_dir "$CKPT_DIR" \
    --model_name protenix_base_default_v1.0.0 \
    --model.template_embedder.version per_modality \
    --seeds 101,202,303 \
    --sample_diffusion.N_sample 5 \
    --inference_dropout True \
    --use_msa "$USE_MSA" \
    --data.template.enable_3D False \
    --data.template.enable_contact True \
    --data.template.enable_2D False \
    --data.template.enable_1D False \
    --data.template.enable_atom_template False \
    --use_wandb False \
    --num_workers 0 \
    --load_strict False \
    --triangle_attention torch \
    --triangle_multiplicative torch \
    --ranking.top_n 5 \
    --ranking.rank_by plddt \
    --ranking.random_seed 101

echo "DONE $(date)"
