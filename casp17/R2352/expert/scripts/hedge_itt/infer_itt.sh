#!/bin/bash
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd $NUCLEO_REPO
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"; export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TAG="${TAG:?}"; CKPTDIR="${CKPTDIR:?}"; STEPS="${INFER_STEPS:-9 14 19 39}"; NSAMPLE="${NSAMPLE:-4}"; SEEDS="${SEEDS:-101,202}"
P=projects/CAMPAIGN/alt_register_hedge/itt
JSON=$P/data/R2352_11ntR/infer.json
for step in $STEPS; do
  if [ -f $CKPTDIR/$step.pt ]; then
    echo "=== ${TAG}_step$step ==="
    python3 runner/predict_rna.py --input_json_path $JSON \
      --dump_dir $P/outputs/infer/${TAG}_step$step \
      --load_checkpoint_dir $CKPTDIR --model_name $step \
      --seeds $SEEDS --sample_diffusion.N_sample $NSAMPLE \
      --inference_dropout False --use_msa False \
      --data.template.enable_3D False --data.template.enable_contact False \
      --data.template.enable_2D False --data.template.enable_1D False --data.template.enable_atom_template False \
      --use_wandb False --num_workers 0 --load_strict False --ranking.top_n 0 --postprocess.recipe none
  fi
done
echo "INFER DONE — $(date)"
