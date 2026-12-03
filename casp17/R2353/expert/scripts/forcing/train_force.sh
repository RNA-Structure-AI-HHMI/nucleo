#!/bin/bash
# R2353 ITT trainer (corrected 9K9G IC3 motif supervision). Env:
#   CKPT_PATH (req, full .pt), ATOM_TPL (0/1; 1 = feed motif atoms as atom-tpl INPUT via leak),
#   LR (3e-4), STEPS (20), EVERY (5), TAG (req, output subdir).
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd $NUCLEO_REPO
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CKPT_PATH="${CKPT_PATH:?set CKPT_PATH}"; ATOM_TPL="${ATOM_TPL:-0}"
LR="${LR:-3e-4}"; STEPS="${STEPS:-20}"; EVERY="${EVERY:-5}"; TAG="${TAG:?set TAG}"
P=projects/CAMPAIGN/20260608_R2353_itt
OUT=$P/outputs/$TAG
echo "Job $LSB_JOBID on $(hostname) — ITT R2353 TAG=$TAG ckpt=$(basename $CKPT_PATH) atom_tpl=$ATOM_TPL lr=$LR steps=$STEPS — $(date)"

# atom-template-input flags (Candidate C): leak the resolved motif atoms as atom-tpl input
ATOM_OPTS="--data.template.enable_atom_template false"
if [ "$ATOM_TPL" = "1" ]; then
  ATOM_OPTS="--data.template.enable_atom_template true \
    --data.template.leak_atom_template_probability 1.0 \
    --data.template.atom_template_reveal_all true \
    --data.template.atom_template_inject_mode both \
    --data.template.atom_template_noise_std 0.0 \
    --max_atom_templates 3"
fi

python3 ./runner/train_rna.py \
  --model_name protenix_base_default_v1.0.0 \
  --load_checkpoint_path "$CKPT_PATH" \
  --load_params_only true --load_strict false \
  --lr_scheduler constant --lr $LR --warmup_steps 1 \
  --max_steps $STEPS --iters_to_accumulate 1 --checkpoint_interval $EVERY \
  --loss.weight.alpha_diffusion 4.0 --loss.weight.smooth_lddt 0.0 \
  --loss.weight.alpha_distogram 0.0 --loss.weight.alpha_confidence 0.0 \
  --data.train_sets itt_motif \
  --data.train_sampler.train_sample_weights 100.0 \
  --data.itt_motif.base_info.sequences_csv_fpath $P/data/${DATADIR}/seq.csv \
  --data.itt_motif.base_info.coords_csv_fpath $P/data/${DATADIR}/coords_motif.csv \
  --data.test_sets rna_test_openknot \
  --eval_interval 100000 --eval_first false --save_eval_structures false \
  --log_interval 1 --train_crop_size 1024 --train_max_n_token 2048 \
  --data.num_dl_workers 0 --ema_decay -1.0 \
  --data.msa.enable_rna_msa false \
  --data.template.enable_3D false --data.template.enable_2D false \
  --data.chemical_mapping.enable_1D false --data.chemical_mapping.enable_2D false \
  $ATOM_OPTS \
  --use_wandb false --project Nucleo_itt --run_name itt_$TAG --base_dir $OUT
echo "TRAIN DONE — $(date) — ckpts:"; ls -la $OUT/itt_$TAG/checkpoints/ 2>/dev/null
