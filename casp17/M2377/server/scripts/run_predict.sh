#!/bin/bash
# Generic Nucleo predict_rna cell for the M1377 expert work (re-selection expansion
# AND two-stage stages). Env:
#   INPUT   abs path to bare_input.json (with conditioning block)
#   OUTDIR  abs output dir
#   SEEDS   comma list (export + -env all; never embed commas in -env "all,..")
#   USEMSA  True|False (default False)
#   TPL3D   True|False  enable_3D / HBD token-template (default True = mode b)
#   NSAMPLE N_sample (default 5)
#   MODEL   checkpoint name (default = ITT ckpt)
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd "$NUCLEO_REPO"; export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_MODEL_DTYPE=bf16
INPUT="${INPUT:?}"; OUTDIR="${OUTDIR:?}"; SEEDS="${SEEDS:?}"
USEMSA="${USEMSA:-False}"; TPL3D="${TPL3D:-True}"; NSAMPLE="${NSAMPLE:-5}"
CKPTDIR="release_data/checkpoints"
MODEL="${MODEL:-RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999}"
mkdir -p "$OUTDIR"
echo "Job $LSB_JOBID on $(hostname) INPUT=$INPUT enable_3D=$TPL3D use_msa=$USEMSA SEEDS=$SEEDS N=$NSAMPLE $(date)"
python3 runner/predict_rna.py \
  --input_json_path "$INPUT" \
  --dump_dir "$OUTDIR" \
  --load_checkpoint_dir "$CKPTDIR" --model_name "$MODEL" \
  --seeds $SEEDS --sample_diffusion.N_sample $NSAMPLE \
  --inference_dropout False --use_msa $USEMSA \
  --data.template.enable_atom_template True --max_atom_templates 3 \
  --data.template.atom_template_inject_mode both \
  --data.template.enable_contact True \
  --data.template.enable_3D $TPL3D \
  --data.template.enable_2D False --data.template.enable_1D False \
  --use_wandb False --num_workers 0 --load_strict False --ranking.top_n 0 \
  --postprocess.recipe none
echo "DONE $(date)"
