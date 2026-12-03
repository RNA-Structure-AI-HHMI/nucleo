#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#BSUB -n 8
#BSUB -gpu "num=1"
#BSUB -W 1:00
#BSUB -q gpu_a100
#BSUB -J nucleo_itt
#BSUB -P <your_project>
#BSUB -o output/itt/itt_%J.out
#BSUB -e output/itt/itt_%J.err
# =====================================================================================================================
# INFERENCE-TIME TRAINING (ITT): overfit one checkpoint for ~20 steps on one motif-only example.
#
# Inputs come from scripts/conditioning/build_itt_motif.py: MOTIF_DIR holds seq.csv + coords_motif.csv (and, with its
# --atom-template, conditioning.json). The base checkpoint:
#   the atom template and contacts specialist: BASE_CKPT=release_data/checkpoints/specialists/atom_template_contacts.pt
#                                ATOM_TPL=1 (the motif atom template is fed in training and must be fed at prediction)
#   a fleet member: release_data/checkpoints/casp_fleet/<member>.pt, sequence only (ATOM_TPL=0)
#
# Use (from the repo root, NUCLEO_DATA_ROOT set; set #BSUB -P and -q for your cluster):
#   PRINT_OPTIONS=1 BASE_CKPT=... MOTIF_DIR=... OUT_DIR=... bash tutorial/launchers/itt_train.sh   # the options only
#   mkdir -p output/itt
#   BASE_CKPT=... MOTIF_DIR=... OUT_DIR=... bsub < tutorial/launchers/itt_train.sh
# Then predict from checkpoints 9, 14 and 19 with runner/predict_rna.py (--load_checkpoint_dir <ckpt dir>
# --model_name <step>, the base's sidecar copied next to them, --seeds comma-separated).
#
# GOTCHAS
# - train_rna.py takes only the architecture keys from the base checkpoint and inherits the repo's training
#   defaults, so every recipe value below is needed. Do not drop one.
# - The itt_motif dataset has no template featurizer: the leak_atom_template_* flags do nothing there. The atom
#   template reaches the model only through conditioning_json_fpath (ATOM_TPL=1); check the log for
#   "[Nucleo ITT conditioning] ... atom_template atoms=N".
# - No test sets: train_rna.py evaluates at the last step, which on a real test set costs ~12 min for nothing here.
# - Never pass --inference_dropout when predicting from the ITT checkpoints.
# =====================================================================================================================

# ----------------------------------------------------- CONFIG -------------------------------------------------------
WORK_DIR=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
BASE_CKPT=${BASE_CKPT:?set BASE_CKPT=<path to the base .pt>}
MOTIF_DIR=${MOTIF_DIR:?set MOTIF_DIR=<dir with seq.csv and coords_motif.csv>}
OUT_DIR=${OUT_DIR:?set OUT_DIR=<output dir>}
RUN_NAME=${RUN_NAME:-itt}
ATOM_TPL=${ATOM_TPL:-0}           # 1 = feed MOTIF_DIR/conditioning.json (atom template) during training
STEPS=${STEPS:-20}
EVERY=${EVERY:-5}                 # checkpoints at steps 4, 9, 14, 19
LR=${LR:-3e-4}
: "${NUCLEO_DATA_ROOT:?set NUCLEO_DATA_ROOT to the data root (docs/datasets.md, section 1)}"
for f in "$BASE_CKPT" "$MOTIF_DIR/seq.csv" "$MOTIF_DIR/coords_motif.csv"; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done

cond_opts=""
if [ "$ATOM_TPL" = "1" ]; then
  [ -f "$MOTIF_DIR/conditioning.json" ] || { echo "ATOM_TPL=1 needs $MOTIF_DIR/conditioning.json (build_itt_motif.py --atom-template)"; exit 1; }
  cond_opts="--data.itt_motif.base_info.conditioning_json_fpath $MOTIF_DIR/conditioning.json \
--data.template.atom_template_inject_mode both --max_atom_templates 3"
fi

opts="--model_name protenix_base_default_v1.0.0 \
--load_checkpoint_path $BASE_CKPT --load_params_only true --load_strict false \
--data.train_sets itt_motif --data.train_sampler.train_sample_weights 100.0 \
--data.itt_motif.base_info.sequences_csv_fpath $MOTIF_DIR/seq.csv \
--data.itt_motif.base_info.coords_csv_fpath $MOTIF_DIR/coords_motif.csv \
--lr_scheduler constant --lr $LR --warmup_steps 1 --max_steps $STEPS --checkpoint_interval $EVERY \
--iters_to_accumulate 1 --diffusion_batch_size 48 --ema_decay -1 \
--loss.weight.alpha_diffusion 4.0 --loss.weight.alpha_bond 0.0 --loss.weight.alpha_pae 0.0 \
--loss.weight.alpha_distogram 0.0 --loss.weight.alpha_confidence 0.0 --loss.weight.smooth_lddt 0.0 \
--loss.weight.chemical_mapping_1D 0.0 --loss.weight.chemical_mapping_2D 0.0 \
--data.msa.enable_rna_msa false --data.template.enable_3D false --data.template.enable_2D false \
--data.chemical_mapping.enable_1D false --data.chemical_mapping.enable_2D false \
--data.test_sets [] --eval_interval 100000 --eval_first false --fixed_val_loss.enable false \
--save_eval_structures false --log_interval 1 --train_crop_size 1024 --train_max_n_token 2048 \
--data.num_dl_workers 0 --use_wandb false --project Nucleo_itt --run_name $RUN_NAME --base_dir $OUT_DIR \
$cond_opts"
if [ -n "${PRINT_OPTIONS:-}" ]; then echo "$opts"; exit 0; fi

source "$WORK_DIR/tutorial/launchers/nucleo_env.sh"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[itt] job ${LSB_JOBID:-local} on $(hostname): base=$BASE_CKPT motif=$MOTIF_DIR atom_tpl=$ATOM_TPL steps=$STEPS lr=$LR"
python3 ./runner/train_rna.py $opts; rc=$?
echo "[itt] checkpoints:"; find "$OUT_DIR" -name '*.pt' | sort
echo "[itt] finished with exit code $rc at $(date)"
exit $rc   # LSF records the trainer's exit, so a failed ITT run shows as Exited
