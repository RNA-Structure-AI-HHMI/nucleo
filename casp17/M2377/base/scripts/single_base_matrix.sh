#!/bin/bash
# BASE protein-template matrix cell. Env: CKPT (A1_complex_no_tpl|A2_complex_tpl), TPLMODE (tok|atom).
# Frozen complex ckpt + protein template (no MSA, no RNA template, no contacts), full assembly.
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd "$NUCLEO_REPO"; export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_MODEL_DTYPE=bf16
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
CKPT="${CKPT:?A1_complex_no_tpl|A2_complex_tpl}"; TPLMODE="${TPLMODE:?tok|atom}"
SEEDS="${SEEDS:-101}"; OUTROOT="${OUTROOT:-fleet_outputs_base_matrix}"
CKPTDIR="release_data/checkpoints/calibrated_20260424"
INPUT="$PROJ/fleet_inputs/M1377_base_${TPLMODE}/bare_input.json"
OUTDIR="$PROJ/$OUTROOT/${CKPT}_${TPLMODE}"
if [ "$TPLMODE" = "tok" ]; then
  TPL_OPTS="--data.template.enable_3D True --data.template.enable_atom_template False"
else
  TPL_OPTS="--data.template.enable_atom_template True --max_atom_templates 3 --data.template.atom_template_inject_mode both --data.template.enable_3D False"
fi
echo "Job $LSB_JOBID on $(hostname) CKPT=$CKPT TPLMODE=$TPLMODE $(date)"
python3 runner/predict_rna.py \
  --input_json_path "$INPUT" \
  --dump_dir "$OUTDIR" \
  --load_checkpoint_dir "$CKPTDIR" --model_name "$CKPT" \
  --seeds $SEEDS --sample_diffusion.N_sample 5 \
  --inference_dropout False --use_msa False \
  $TPL_OPTS \
  --data.template.enable_contact False --data.template.enable_2D False --data.template.enable_1D False \
  --use_wandb False --num_workers 0 --load_strict False --ranking.top_n 0 \
  --postprocess.recipe none
echo "DONE $(date)"
