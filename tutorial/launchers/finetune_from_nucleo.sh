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
#BSUB -J nucleo_finetune
#BSUB -P <your_project>
#BSUB -o output/lsf_finetune_%J.out
#BSUB -e output/lsf_finetune_%J.err
# =====================================================================================================================
# FINE-TUNE A NUCLEO CHECKPOINT: continue a trained network on new data or with a new module (docs/training.md,
# section 5). Data, contact, chemmap, loss and schedule flags follow train_from_protenix.sh; this file only changes what
# differs when you start from a Nucleo checkpoint. Copy it to lsf/<YYYYMMDD>_<name>/, set #BSUB -P and -q, edit CONFIG,
# then the same three steps: PRINT_OPTIONS=1 ... bash <copy>; smoke_test.sh with LAUNCHER=<copy>; bsub < <copy>.
# Submit from the repo root after mkdir -p output (the #BSUB -o / -e logs go there).
# Like a run from the Protenix weights, the fine-tuned step then needs a confidence stage on its frozen trunk
# (confidence_stage.sh): this recipe trains the confidence heads at alpha_confidence 1e-4.
#
# THE PARENT
#   PARENT_CKPT=<file>                   one weights file, e.g. release_data/checkpoints/nucleo_post_casp.pt: warm start
#                                        (the file on both load paths; release files carry no optimizer state)
#   PARENT_CKPT_DIR=<dir> PARENT_STEP=<n> a checkpoint of your own training run (<n>.pt + <n>_ema_0.999.pt), with MODE:
#     resume : weights + EMA + step + LR schedule + Adam moments continue from the parent. Use it to add data or a
#              module to a run that is still improving. load_optimizer_by_name keeps every parent parameter's Adam
#              state and starts only NEW modules fresh. The step counter continues, so max_steps is absolute.
#     warm   : weights only; fresh Adam, step 0, warmup. Use it when the recipe changes a lot (new LR, new loss).
#
# GOTCHAS
# - The parent's --model.* flags must be repeated exactly (PARENT_ARCH_OPTS). A training checkpoint carries no config,
#   so a missing flag does not error: the module is absent or built differently and the run trains a different model.
#   A release file carries its config, and an architecture flag that contradicts it is refused.
# - Adding a module: --load_strict false lets the load skip the new module's weights; it starts at zero-init. If a
#   never-trained INPUT projection would perturb step 0, zero it in a derived copy of the parent first
#   (docs/training.md, section 5).
# - resume: the loaded scheduler overrides --lr / --warmup_steps / --decay_every_n_steps. Pass the parent's values anyway
#   so the saved config tells the truth.
# - EMA file: pair <step>.pt with <step>_ema_<decay>.pt of the SAME decay you train with (0.999 here).
# =====================================================================================================================

# ----------------------------------------------------- CONFIG -------------------------------------------------------
WORK_DIR=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
EXP=${EXP:?set EXP=<YYYYMMDD>_<experiment name>}
RUN_NAME=${RUN_NAME:?set RUN_NAME=<run name>}
PARENT_CKPT=${PARENT_CKPT:-}
if [ -n "$PARENT_CKPT" ]; then
  MODE=warm
  parent_ckpt=$PARENT_CKPT; parent_ema=$PARENT_CKPT
else
  PARENT_CKPT_DIR=${PARENT_CKPT_DIR:?set PARENT_CKPT=<weights file> or PARENT_CKPT_DIR=<output/<exp>/<run>/<run>_<date>/checkpoints>}
  PARENT_STEP=${PARENT_STEP:?set PARENT_STEP=<step, e.g. 14499>}
  MODE=${MODE:-resume}                                # resume | warm
  parent_ckpt=$PARENT_CKPT_DIR/$PARENT_STEP.pt; parent_ema=$PARENT_CKPT_DIR/${PARENT_STEP}_ema_0.999.pt
fi
PROJECT=${PROJECT:-Nucleo_${EXP#*_}}
CHEM=${CHEM:-1}                                       # 1 = chemical mapping input + head; 0 = off
USE_WANDB=${USE_WANDB:-true}
accum=${ACCUM:-4}         # 1 node x 8 GPUs x 4 = 32 structures per optimizer step, as the recipe (2 nodes: ACCUM=2)
base_dir="$WORK_DIR/output/$EXP/$RUN_NAME/"
# The parent's architecture flags; the default is Nucleo post-CASP's (the training recipe's).
PARENT_ARCH_OPTS=${PARENT_ARCH_OPTS:-"--model.contact_map_module.enable true --model.template_embedder.empty_returns_zero true"}

case $MODE in
  resume) load_opts="--load_params_only false --load_optimizer_by_name true"; warmup_steps=1 ;;
  warm)   load_opts="--load_params_only true"; warmup_steps=1000 ;;
  *) echo "MODE must be resume or warm"; exit 1 ;;
esac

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


options="--model_name protenix_base_default_v1.0.0 --run_name $RUN_NAME --project $PROJECT --base_dir $base_dir \
--load_checkpoint_path $parent_ckpt \
--load_ema_checkpoint_path $parent_ema $load_opts --load_strict false \
$PARENT_ARCH_OPTS $data_opts $contact_opts $cond_opts \
--loss.weight.alpha_bond 1.0 --loss.weight.smooth_lddt 0.0 --loss.weight.alpha_pae 1.0 \
--metrics.per_entity_metrics true --metrics.clash.chunk_size 1024 \
--seed 42 --dtype bf16 --use_wandb $USE_WANDB --eval_first true --eval_ema_only false --data.num_dl_workers 8 \
--diffusion_batch_size 32 --log_interval 100 --eval_interval 500 --checkpoint_interval 500 \
--ema_decay 0.999 --iters_to_accumulate $accum --train_crop_size 512 --test_max_n_token 1024 \
--max_steps 500000 --warmup_steps $warmup_steps --lr 0.0018 --decay_every_n_steps 10000"

if [ -n "${PRINT_OPTIONS:-}" ]; then echo "$options"; exit 0; fi

# ----------------------------------------------------- RUN ----------------------------------------------------------
: "${NUCLEO_DATA_ROOT:?set NUCLEO_DATA_ROOT to the data root (docs/datasets.md, section 1)}"
for f in "$parent_ckpt" "$parent_ema"; do
  [ -s "$f" ] || { echo "MISSING: $f"; exit 1; }
done
source "$WORK_DIR/tutorial/launchers/nucleo_env.sh"   # nucleo, or nucleo_bw on B300 / RTX PRO 6000
cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH:-}:$WORK_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "Job ${LSB_JOBID:-local} on $(hostname) at $(date); GPUs ${CUDA_VISIBLE_DEVICES:-}"

PYTHONHASHSEED=0 python scripts/preflight_cells.py $options || { echo "PREFLIGHT FAILED: not launching"; exit 1; }

mkdir -p "$base_dir" "$WORK_DIR/output/$EXP/results"
{ echo "head_sha: $(git rev-parse HEAD)"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"
  echo "launched: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "parent: $parent_ckpt ($MODE)"
  echo "options: $options"; git status --porcelain; git diff HEAD; } \
  > "$WORK_DIR/output/$EXP/results/${RUN_NAME}_${LSB_JOBID:-local}.gitstate.txt"

torchrun --nproc_per_node=8 ./runner/train_rna.py $options
rc=$?
echo "Finished with exit code $rc at $(date)"
exit $rc   # LSF records the trainer's exit, so a crashed run shows as Exited
