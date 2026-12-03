#!/bin/bash
#BSUB -n 12
#BSUB -gpu "num=1"
#BSUB -W 4:00
#
# ITT v01 for R2453: install a CAPPED G16 on an INTACT 3'-outer tetrad.
#
# Recipe copied from R2390's fullatom_scaffold_v16 (alt_register_hedge_pk/.../submit_train.sh):
# constant lr 3e-4, diffusion loss only, rna_overfit_motif with sample weight 100, all
# conditioning OFF during training (it is the WEIGHT edit that does the work), ema off.
#
# Supervision (itt/v01/, sha-stamped in manifest.json): 5 residues -- the 3'-outer tetrad
# G3/G10/G15/G22 plus the capping G16. The other 17 residues are omitted from
# coords_motif.csv, so coordinate_mask = 0 and the model infills them from its prior.
#
# Why this target rather than an extracted one: every G16-capped model we generated carries a
# distorted ring (base tilt 20-24 deg, radius 4.55 A vs a native 4.96). Supervising one would
# teach the distortion. This target was CONSTRUCTED instead -- shipped rank 3's intact ring
# (24/24 Hoogsteen, 7.1 deg tilt, 4.96 A radius) with the capped G16 pose spliced in and slid
# 1.0 A inward, giving lateral 2.95 A (7QA2 native: 2.61) at no clash above 0.32 A.
#
# checkpoint_interval 5 over 60 steps -> 12 checkpoints, so the right amount of ITT is
# chosen by measurement rather than guessed. R2390 used the same 60/5.
# TAG is timestamped: a crashed prior run leaves an EMPTY checkpoints dir, and
# `ls itt_*/checkpoints | head -1` will happily pick it (this bit R2390).

set -euo pipefail
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo

WORK=$NUCLEO_REPO
cd "$WORK"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
# own data root: the shared ccd_cache pickle needs a newer RDKit than env `nucleo` had
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BASE_CKPT="$WORK/release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt"
P=projects/CAMPAIGN/itt/v01b
TAG="R2453_itt_v01b_$(date +%Y%m%d_%H%M%S)"
OUT=$P/outputs/$TAG
LR=3e-4; STEPS=60; EVERY=5

echo "=== ITT v01  TAG=$TAG  lr=$LR steps=$STEPS ckpt_every=$EVERY  $(date) ==="
sha256sum $P/coords_motif.csv

python3 ./runner/train_rna.py \
  --model_name protenix_base_default_v1.0.0 \
  --load_checkpoint_path "$BASE_CKPT" \
  --load_params_only true --load_strict false \
  --lr_scheduler constant --lr $LR --warmup_steps 1 \
  --max_steps $STEPS --iters_to_accumulate 1 --checkpoint_interval $EVERY \
  --loss.weight.alpha_diffusion 4.0 --loss.weight.smooth_lddt 0.0 \
  --loss.weight.alpha_distogram 0.0 --loss.weight.alpha_confidence 0.0 \
  --data.train_sets rna_overfit_motif \
  --data.train_sampler.train_sample_weights 100.0 \
  --data.rna_overfit_motif.base_info.sequences_csv_fpath $P/seq.csv \
  --data.rna_overfit_motif.base_info.coords_csv_fpath $P/coords_motif.csv \
  --data.test_sets "[]" \
  --eval_interval 100000 --eval_first false --save_eval_structures false \
  --log_interval 1 --train_crop_size 1024 --train_max_n_token 2048 \
  --data.num_dl_workers 0 --ema_decay -1.0 \
  --data.msa.enable_rna_msa false \
  --data.template.enable_3D false --data.template.enable_2D false \
  --data.template.enable_atom_template false \
  --data.chemical_mapping.enable_1D false --data.chemical_mapping.enable_2D false \
  --use_wandb false --project RNAnix_itt --run_name itt_$TAG --base_dir $OUT

echo "TRAIN DONE $(date)"
ls -la $OUT/itt_$TAG/checkpoints/ 2>/dev/null
echo "TAG=$TAG" > $P/last_tag.txt
