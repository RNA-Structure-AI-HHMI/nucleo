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
#BSUB -W 168:00
#BSUB -q gpu_h200
#BSUB -J nucleo_train
#BSUB -P <your_project>
#BSUB -o output/lsf_train_%J.out
#BSUB -e output/lsf_train_%J.err
# =====================================================================================================================
# TRAIN FROM THE PROTENIX WEIGHTS: the network stage of Nucleo post-CASP (docs/training.md, section 4). One node x 8
# H200 / H100 GPUs x accumulation 4 = 32 structures per optimizer step, up to 30,000 steps; on 2 nodes use
# tutorial/launchers/multinode_torchrun.sh with ACCUM=2. The chosen step then gets a confidence stage on its frozen
# trunk (tutorial/launchers/confidence_stage.sh, docs/training.md section 9).
# The recipe: Protenix v1.0.0 base init (training cutoff 30 June 2025) with a fresh template embedder; the six-cell
# mixture (PDB entries 70, ZWD families 8, Rfam families 9, OpenKnot Round 9 8, OpenKnotBench 5, Ribonanza-2 20); the
# confidence heads trained jointly at a low weight (alpha_pae 1); crop 512; lr 1.8e-3, warmup 1k, x0.95 every 10k steps;
# EMA 0.999; eval + checkpoint every 500 steps.
# The data paths are the configs/configs_data.py defaults under $NUCLEO_DATA_ROOT (docs/datasets.md, section 1).
#
# Copy this file to lsf/<YYYYMMDD>_<name>/, set #BSUB -P and -q for your cluster, edit the CONFIG block, then:
#   1. PRINT_OPTIONS=1 EXP=... RUN_NAME=... bash <copy>                        # read the option string
#   2. LAUNCHER=<copy> EXP=... RUN_NAME=... bsub < tutorial/launchers/smoke_test.sh   # 1 GPU, about 2.5 h
#   3. EXP=... RUN_NAME=... bsub < <copy>                                       # the real run
# Submit from the repo root after mkdir -p output (the #BSUB -o / -e logs go there).
# The job runs scripts/preflight_cells.py on its own option string first and stops if it fails.
#
# GOTCHAS
# - --model_name selects the ARCHITECTURE, not the weights file. Keep protenix_base_default_v1.0.0 here.
# - configs_data.py defaults turn MSA, templates and chemical mapping ON. Every conditioning flag below is explicit so
#   the run does what this file says, whatever the defaults become.
# - diffusion_batch_size (32) is the number of noise samples per structure, not the batch size. The batch is
#   GPUs x iters_to_accumulate structures per optimizer step: 32 here (8 x 4).
# - EMA updates once per OPTIMIZER step, so its window in structures changes when the batch (GPUs x ACCUM) changes.
#   To match a batch-8 run at batch 32 use 0.999^4 (0.996); moving between 1 node x ACCUM 4 and 2 nodes x ACCUM 2
#   changes nothing.
# - Validation: eval_external, plus eval_internal where its data are present under $NUCLEO_DATA_ROOT (the
#   configs_data.py default). Checkpoint choice: docs/training.md, section 8.
# - alpha_pae 1 here: the PAE head trains jointly; confidence losses apply only to PDB samples at 0.1-4 A.
# =====================================================================================================================

# ----------------------------------------------------- CONFIG -------------------------------------------------------
WORK_DIR=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
EXP=${EXP:?set EXP=<YYYYMMDD>_<experiment name>}
RUN_NAME=${RUN_NAME:?set RUN_NAME=<run name, e.g. crop512_b32>}
PROJECT=${PROJECT:-Nucleo_${EXP#*_}}                 # wandb project: Nucleo_<experiment>
CHEM=${CHEM:-1}                                       # 1 = chemical mapping input + head; 0 = off
USE_WANDB=${USE_WANDB:-true}
base_dir="$WORK_DIR/output/$EXP/$RUN_NAME/"

# init: Protenix v1 base (data cutoff 30 June 2025), weights only -> fresh Adam, step 0, warmup
model_name="protenix_base_default_v1.0.0"
init_ckpt="$WORK_DIR/release_data/checkpoints/protenix_base_20250630_v1.0.0.pt"

# optimisation (B = 32 structures per optimizer step)
lr=0.0018                 # AF3 LR; x 0.95 every decay_every_n_steps
decay_every_n_steps=10000     # x0.95 every 10k steps (320k structures)
warmup_steps=1000
ema_decay=0.999
accum=${ACCUM:-4}         # 1 node x 8 GPUs x 4 = 32 structures per optimizer step (2 nodes x 8 x 2: ACCUM=2); step, LR, EMA and intervals count optimizer steps, so they do not change with ACCUM
train_crop_size=512
test_max_n_token=1024     # eval cap; larger targets are skipped
eval_interval=500             # every 16k structures; aligned with checkpoints so every evaluated step is saved
checkpoint_interval=500
max_steps=30000           # the paper's first stage ran up to 30,000 steps; the released checkpoint is step 14,499

# ----------------------------------------------------- DATA ---------------------------------------------------------
# The training mixture. Weights map 1:1 to train_sets, in the same order; every cell reads its configs_data.py paths.
data_opts="\
--data.train_sets train_pdb,distill_zwd,distill_rfam,distill_openknot_r9,distill_openknotbench,distill_ribonanza2 \
--data.train_sampler.train_sample_weights 70,8,9,8,5,20"

# Contacts: the ContactMapModule learns from GT contacts shown in 10% of draws (default leak), in four regimes.
# Atom templates stay off.
contact_opts="\
--data.template.leak_atom_template_probability 0.0 \
--data.template.contact_regimes.dense 0.25 \
--data.template.contact_regimes.sparse 0.35 \
--data.template.contact_regimes.region 0.2 \
--data.template.contact_regimes.ss 0.2"

# Architecture. Every later eval of these checkpoints must pass the SAME --model.* flags (eval_checkpoint.sh ARCH_OPTS).
# load_strict false: modules absent from the init checkpoint (ContactMapModule, chemmap input / head) start from their
# own zero-init instead of failing the load.
# eval_ema_only false: every in-training eval scores the raw AND the EMA weights (about 2x eval time).
arch_opts="\
--model.contact_map_module.enable true \
--model.template_embedder.empty_returns_zero true \
--load_strict false \
--skip_load_keywords template_embedder. \
--eval_ema_only ${EVAL_EMA_ONLY:-false} \
--iters_to_accumulate $accum"

if [ "$CHEM" = 1 ]; then
cond_opts="\
--data.msa.enable true --data.msa.enable_rna_msa true \
--data.template.enable_3D true --data.template.enable_1D true --data.template.enable_2D true \
--data.chemical_mapping.enable_1D true --data.chemical_mapping.enable_2D true \
--model.template_embedder.explicit_dropout_1D 0.5 --model.template_embedder.explicit_dropout_2D 0.5 \
--loss.weight.chemical_mapping_1D 0.5 --loss.weight.chemical_mapping_2D 0.1"
else
cond_opts="\
--data.msa.enable true --data.msa.enable_rna_msa true --data.template.enable_3D true \
--data.chemical_mapping.enable_1D false --data.chemical_mapping.enable_2D false \
--loss.weight.chemical_mapping_1D 0.0 --loss.weight.chemical_mapping_2D 0.0"
fi

loss_opts="--loss.weight.alpha_bond 1.0 --loss.weight.smooth_lddt 0.0 --loss.weight.alpha_pae 1.0"   # PAE trained jointly

# RESUME_CKPT=<run dir>/checkpoints/<step>.pt continues a run with full state (weights, EMA, Adam, scheduler, step):
# template weights are then loaded too, and the step-0 eval is skipped unless EVAL_FIRST=true.
if [ -n "${RESUME_CKPT:-}" ]; then
  load_opts="--load_checkpoint_path $RESUME_CKPT --load_ema_checkpoint_path ${RESUME_CKPT%.pt}_ema_${ema_decay}.pt --load_params_only false"
  arch_opts=${arch_opts/--skip_load_keywords template_embedder. /}
  eval_first=${EVAL_FIRST:-false}   # EVAL_FIRST=true re-evaluates the resumed weights first (a resume check)
else
  load_opts="--load_checkpoint_path $init_ckpt --load_ema_checkpoint_path $init_ckpt --load_params_only true"
  eval_first=true
fi

options="--model_name $model_name --run_name $RUN_NAME --project $PROJECT --base_dir $base_dir \
$load_opts \
$data_opts $contact_opts $arch_opts $cond_opts $loss_opts \
--metrics.per_entity_metrics true --metrics.clash.chunk_size 1024 \
--seed 42 --dtype bf16 --use_wandb $USE_WANDB --eval_first $eval_first --data.num_dl_workers 8 \
--diffusion_batch_size 32 --log_interval 100 --eval_interval $eval_interval --checkpoint_interval $checkpoint_interval \
--ema_decay $ema_decay --train_crop_size $train_crop_size --test_max_n_token $test_max_n_token \
--max_steps $max_steps --warmup_steps $warmup_steps --lr $lr --decay_every_n_steps $decay_every_n_steps"

if [ -n "${PRINT_OPTIONS:-}" ]; then echo "$options"; exit 0; fi

# ----------------------------------------------------- RUN ----------------------------------------------------------
: "${NUCLEO_DATA_ROOT:?set NUCLEO_DATA_ROOT to the data root (docs/datasets.md, section 1)}"
source "$WORK_DIR/tutorial/launchers/nucleo_env.sh"   # nucleo, or nucleo_bw on B300 / RTX PRO 6000
cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH:-}:$WORK_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "Job ${LSB_JOBID:-local} on $(hostname) at $(date); GPUs ${CUDA_VISIBLE_DEVICES:-}"

PYTHONHASHSEED=0 python scripts/preflight_cells.py $options || { echo "PREFLIGHT FAILED: not launching"; exit 1; }

# provenance: HEAD sha + branch + uncommitted diff, next to the run (docs/training.md, section 12)
mkdir -p "$base_dir" "$WORK_DIR/output/$EXP/results"
{ echo "head_sha: $(git rev-parse HEAD)"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"
  echo "launched: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "options: $options"
  git status --porcelain; git diff HEAD; } > "$WORK_DIR/output/$EXP/results/${RUN_NAME}_${LSB_JOBID:-local}.gitstate.txt"

torchrun --nproc_per_node=8 ./runner/train_rna.py $options
rc=$?
echo "Finished with exit code $rc at $(date)"
exit $rc   # LSF records the trainer's exit, so a crashed run shows as Exited
