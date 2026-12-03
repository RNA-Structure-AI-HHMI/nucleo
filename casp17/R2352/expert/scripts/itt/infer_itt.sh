#!/bin/bash
# Sample an ITT checkpoint trajectory for R2352. Env:
#   TAG (req), CKPTDIR (req), JSON (req), ATOM_IN (0/1 atom-tpl input), OUTSUF (req),
#   INFER_STEPS ("9 14 19"), NSAMPLE (3), SEEDS ("101,202").
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd $NUCLEO_REPO
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TAG="${TAG:?}"; CKPTDIR="${CKPTDIR:?}"; JSON="${JSON:?}"; ATOM_IN="${ATOM_IN:-0}"; OUTSUF="${OUTSUF:?}"
INFER_STEPS="${INFER_STEPS:-9 14 19}"; NSAMPLE="${NSAMPLE:-3}"; SEEDS="${SEEDS:-101,202}"
P=projects/CAMPAIGN/20260608_R2352_itt
echo "Job $LSB_JOBID on $(hostname) — infer R2352 TAG=$TAG atom_in=$ATOM_IN from $CKPTDIR — $(date)"

ATOM_OPTS="--data.template.enable_atom_template False"
if [ "$ATOM_IN" = "1" ]; then
  ATOM_OPTS="--data.template.enable_atom_template True --max_atom_templates 3 --data.template.atom_template_inject_mode both"
fi

for step in $INFER_STEPS; do
  if [ -f $CKPTDIR/$step.pt ]; then
    echo "=== ${TAG}_${OUTSUF}_step$step ==="
    python3 runner/predict_rna.py \
      --input_json_path $JSON \
      --dump_dir $P/outputs/infer/${TAG}_${OUTSUF}_step$step \
      --load_checkpoint_dir $CKPTDIR --model_name $step \
      --seeds $SEEDS --sample_diffusion.N_sample $NSAMPLE \
      --inference_dropout False --use_msa False \
      --data.template.enable_3D False --data.template.enable_contact False \
      --data.template.enable_2D False --data.template.enable_1D False \
      $ATOM_OPTS \
      --use_wandb False --num_workers 0 --load_strict False --ranking.top_n 0 \
      --postprocess.recipe none
  else echo "  (no $step.pt)"; fi
done
echo "INFER DONE — $(date)"
