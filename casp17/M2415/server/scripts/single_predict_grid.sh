#!/bin/bash
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd "$NUCLEO_REPO"; export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_MODEL_DTYPE=bf16
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
MODEL="RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999"
CELL="${CELL:?set CELL}"; SEED="${SEED:?set SEED}"
# enable_3D is correct-by-construction from CELL: scaffold cells ON, off cells OFF (never trust an external flag)
EN3D=True; [[ "$CELL" == off* ]] && EN3D=False
echo "Job $LSB_JOBID CELL=$CELL EN3D=$EN3D SEED=$SEED $(date)"
python3 runner/predict_rna.py \
  --input_json_path "$PROJ/fleet_inputs/M2415_grid_$CELL/bare_input.json" \
  --dump_dir "$PROJ/fleet_outputs_grid/$CELL" \
  --load_checkpoint_dir "release_data/checkpoints" --model_name "$MODEL" \
  --seeds $SEED --sample_diffusion.N_sample ${NSAMPLE:-10} \
  --inference_dropout False --use_msa ${USEMSA:-False} \
  --data.template.enable_atom_template True --max_atom_templates 3 \
  --data.template.atom_template_inject_mode both \
  --data.template.enable_contact True \
  --data.template.enable_3D $EN3D \
  --data.template.enable_2D False --data.template.enable_1D False \
  --use_wandb False --num_workers 0 --load_strict False --ranking.top_n 0 \
  --postprocess.recipe none
echo "DONE $(date)"
