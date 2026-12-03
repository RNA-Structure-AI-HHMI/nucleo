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

#BSUB -n 96
#BSUB -gpu "num=8"
#BSUB -W 72:00
#BSUB -q gpu_h200
#BSUB -J nucleo_confidence
#BSUB -P <your_project>
#BSUB -o output/lsf_confidence_%J.out
#BSUB -e output/lsf_confidence_%J.err
# =====================================================================================================================
# CONFIDENCE STAGE: train the confidence heads on the frozen trunk of a chosen training step (docs/training.md,
# section 9). Nucleo post-CASP is step 2,999 (raw head) of this stage on the network's step-14,499 EMA file.
# The recipe: confidence losses only (weight 1), every other loss 0, trunk frozen, the jointly trained head kept;
# train_pdb only, entries inside the 0.1-4.0 A confidence gate; 8 GPUs x 1 crop of 768 (batch 8); fresh Adam, lr 1.8e-3,
# warmup 1,000, x0.95 every 25k steps; EMA 0.999; raw and EMA evals (15 samples, fixed seeds) and checkpoints every
# 1,000 steps, up to 8,000 steps.
#
#   PARENT=<run>/checkpoints/<step>_ema_0.999.pt EXP=<YYYYMMDD>_<name> RUN_NAME=<name> bsub < <copy>
#   PRINT_OPTIONS=1 PARENT=... EXP=... RUN_NAME=... bash <copy>      prints the option string
#   SMOKE=1 ...                                                       200 steps, no evals, one checkpoint
# Copy this file to lsf/<YYYYMMDD>_<name>/ and set #BSUB -P and -q for your cluster. Submit from the repo root after
# mkdir -p output (the #BSUB -o / -e logs go there).
#
# GOTCHAS
# - PARENT is the EMA file, on BOTH load paths: the head must train on the trunk it ships with.
# - Select the step by calibration, not the last step (docs/training.md, section 9).
# - PARENT_SHA=<sha256> stops the job when the parent file differs.
# =====================================================================================================================

# ----------------------------------------------------- CONFIG -------------------------------------------------------
WORK_DIR=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
EXP=${EXP:?set EXP=<YYYYMMDD>_<experiment name>}
RUN_NAME=${RUN_NAME:?set RUN_NAME=<run name, e.g. confidence_b8>}
PARENT=${PARENT:?set PARENT=<run>/checkpoints/<step>_ema_0.999.pt (the EMA file of the chosen step)}
PARENT_SHA=${PARENT_SHA:-}
PROJECT=${PROJECT:-Nucleo_${EXP#*_}}
USE_WANDB=${USE_WANDB:-true}
load_checkpoint_path="$PARENT"
load_ema_checkpoint_path="$PARENT"

if [ -n "${SMOKE:-}" ]; then
  # no evals in a smoke: eval_first off and the interval past max_steps
  run_name="${RUN_NAME}_smoke"; max_steps=200; eval_interval=1000000; checkpoint_interval=200; eval_first=false
else
  run_name="$RUN_NAME"; max_steps=8000; eval_interval=1000; checkpoint_interval=1000; eval_first=true
fi
base_dir="$WORK_DIR/output/${EXP}/${run_name}/"

# ----- data: train_pdb only (its configs_data.py paths), the agreement floor opened as at inference, entries inside
# the confidence gate -----
data_opts="\
--data.train_sets train_pdb \
--data.train_sampler.train_sample_weights 100 \
--data.train_pdb.base_info.template_gt_floor.lddt30_min 0.0 \
--data.train_pdb.base_info.template_gt_floor.tm_min 0.0 \
--data.train_pdb.base_info.resolution_filter.min 0.1 \
--data.train_pdb.base_info.resolution_filter.max 4.0"

cm_data_opts="\
--data.template.leak_atom_template_probability 0.0 \
--data.template.leak_gt_probability 0.0 \
--data.template.leak_contact_probability 0.1 \
--data.template.contact_regimes.dense 0.25 \
--data.template.contact_regimes.sparse 0.35 \
--data.template.contact_regimes.region 0.2 \
--data.template.contact_regimes.ss 0.2"

# ----- architecture: the training recipe's (Nucleo post-CASP's), strict load -----
arch_opts="\
--model.contact_map_module.enable true \
--model.template_embedder.empty_returns_zero true \
--model.template_embedder.explicit_dropout_1D 0.5 \
--model.template_embedder.explicit_dropout_2D 0.5"

cond_opts="\
--data.msa.enable true \
--data.msa.enable_rna_msa true \
--data.template.enable_3D true \
--data.template.enable_1D true \
--data.template.enable_2D true \
--data.chemical_mapping.enable_1D true \
--data.chemical_mapping.enable_2D true"

# ----- confidence only, trunk frozen -----
loss_opts="\
--train_confidence_only true \
--confidence_trunk_dropout_prob 0.5 \
--loss.weight.alpha_confidence 1.0 \
--loss.weight.alpha_pae 1.0 \
--loss.weight.alpha_diffusion 0.0 \
--loss.weight.alpha_distogram 0.0 \
--loss.weight.alpha_bond 0.0 \
--loss.weight.smooth_lddt 0.0 \
--loss.weight.chemical_mapping_1D 0.0 \
--loss.weight.chemical_mapping_2D 0.0"

options="--model_name protenix_base_default_v1.0.0 \
--run_name $run_name \
--project $PROJECT \
--base_dir $base_dir \
--seed 42 \
--dtype bf16 \
--data.num_dl_workers 16 \
$data_opts \
$cm_data_opts \
$arch_opts \
$cond_opts \
$loss_opts \
--metrics.per_entity_metrics true \
--metrics.clash.chunk_size 1024 \
--eval_first $eval_first \
--eval_ema_only false \
--eval_fixed_seed true \
--sample_diffusion.N_sample 15 \
--use_wandb $USE_WANDB \
--diffusion_batch_size 32 \
--log_interval 100 \
--eval_interval $eval_interval \
--checkpoint_interval $checkpoint_interval \
--ema_decay 0.999 \
--train_crop_size 768 \
--test_max_n_token 1024 \
--max_steps $max_steps \
--warmup_steps 1000 \
--lr 0.0018 \
--lr_scheduler af3 \
--decay_every_n_steps 25000 \
--load_checkpoint_path $load_checkpoint_path \
--load_ema_checkpoint_path $load_ema_checkpoint_path \
--load_params_only true \
--load_strict true"

if [ -n "${PRINT_OPTIONS:-}" ]; then
  echo "$options"
  exit 0
fi

# ----------------------------------------------------- RUN ----------------------------------------------------------
: "${NUCLEO_DATA_ROOT:?set NUCLEO_DATA_ROOT to the data root (docs/datasets.md, section 1)}"
source "$WORK_DIR/tutorial/launchers/nucleo_env.sh"   # nucleo on H100 / H200, nucleo_bw on RTX PRO 6000 / B300

cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH:-}:$WORK_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Job ID: ${LSB_JOBID:-none}  Host: $(hostname)  Date: $(date)  run: $run_name  max_steps: $max_steps"

[ -s "$PARENT" ] || { echo "MISSING: $PARENT"; exit 1; }
if [ -n "$PARENT_SHA" ]; then
  [ "$(sha256sum "$PARENT" | cut -d' ' -f1)" = "$PARENT_SHA" ] || { echo "parent checksum mismatch: $PARENT"; exit 1; }
fi

echo "=== preflight ==="
PYTHONHASHSEED=0 python scripts/preflight_cells.py $options || { echo "PREFLIGHT FAILED"; exit 1; }

mkdir -p "$base_dir" "$WORK_DIR/output/${EXP}/results"
GITSTATE="$WORK_DIR/output/${EXP}/results/${run_name}_${LSB_JOBID:-none}.gitstate.txt"
{
  echo "head_sha:    $(git -C "$WORK_DIR" rev-parse HEAD 2>/dev/null)"
  echo "branch:      $(git -C "$WORK_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null)"
  echo "launched_at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "parent:      $PARENT"
  echo "options:     $options"
  echo "## status";       git -C "$WORK_DIR" status --porcelain 2>/dev/null
  echo "## diff (HEAD)";  git -C "$WORK_DIR" diff HEAD 2>/dev/null
} > "$GITSTATE"

torchrun --nproc_per_node=8 ./runner/train_rna.py $options
EXIT_CODE=$?
echo "Finished with exit code: $EXIT_CODE  at $(date)"
exit $EXIT_CODE
