#!/bin/bash
# R2365 ITT trainer (regime b: overfit a clean v5 pocket conformation, seq-only).
# Env: SITE (req, e.g. 42), LR (3e-4), STEPS (20), EVERY (5).
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd $NUCLEO_REPO
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SITE="${SITE:?set SITE}"; LR="${LR:-3e-4}"; STEPS="${STEPS:-20}"; EVERY="${EVERY:-5}"
CKPT="release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt"
P=projects/CAMPAIGN/itt
TAG="C${SITE}"; OUT=$P/outputs/$TAG
echo "Job $LSB_JOBID on $(hostname) — R2365 ITT TAG=$TAG lr=$LR steps=$STEPS — $(date)"

python3 ./runner/train_rna.py \
  --model_name protenix_base_default_v1.0.0 \
  --load_checkpoint_path "$CKPT" \
  --load_params_only true --load_strict false \
  --lr_scheduler constant --lr $LR --warmup_steps 1 \
  --max_steps $STEPS --iters_to_accumulate 1 --checkpoint_interval $EVERY \
  --loss.weight.alpha_diffusion 4.0 --loss.weight.smooth_lddt 0.0 \
  --loss.weight.alpha_distogram 0.0 --loss.weight.alpha_confidence 0.0 \
  --data.train_sets itt_motif \
  --data.train_sampler.train_sample_weights 100.0 \
  --data.itt_motif.base_info.sequences_csv_fpath $P/data/$TAG/seq.csv \
  --data.itt_motif.base_info.coords_csv_fpath $P/data/$TAG/coords_motif.csv \
  --data.test_sets rna_test_openknot \
  --eval_interval 100000 --eval_first false --save_eval_structures false \
  --log_interval 1 --train_crop_size 1024 --train_max_n_token 2048 \
  --data.num_dl_workers 0 --ema_decay -1.0 \
  --data.msa.enable_rna_msa false \
  --data.template.enable_3D false --data.template.enable_2D false \
  --data.template.enable_atom_template false \
  --data.chemical_mapping.enable_1D false --data.chemical_mapping.enable_2D false \
  --use_wandb false --project Nucleo_itt --run_name itt_R2365_$TAG --base_dir $OUT
echo "TRAIN DONE — $(date):"; ls -la $OUT/itt_R2365_$TAG/checkpoints/ 2>/dev/null
