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
#BSUB -W 6:00
#BSUB -q gpu_h100
#BSUB -J nucleo_eval
#BSUB -P <your_project>
#BSUB -o output/lsf_eval_%J.out
#BSUB -e output/lsf_eval_%J.err
# =====================================================================================================================
# EVALUATE ONE CHECKPOINT on the validation sets with runner/inference_rna.py: predictions + in-loop metrics.
#
# One job = one seed. The 15-seed cell is seeds 101..115 x 5 samples; the loop at the bottom submits it. For the paper's
# numbers and for released checkpoints use the evals harness instead (docs/evaluation.md); this launcher scores a
# checkpoint of your own training run (<step>.pt / <step>_ema_0.999.pt). Set #BSUB -P and -q for your cluster.
#
#   PRINT_OPTIONS=1 CKPT_DIR=... STEP=... SEED=101 bash tutorial/launchers/eval_checkpoint.sh
#   mkdir -p output                                            # the #BSUB -o / -e logs go there
#   CKPT_DIR=... STEP=... SEED=101 bsub < tutorial/launchers/eval_checkpoint.sh
#
# Outputs: output/$EXP/<tag>_s<seed>/... predictions (CIF) + per-sample JSONs with tmscore_casp, in-house lDDT,
# pLDDT. For any number you will quote, score the CIFs with benchmark/scoring (OST stereochecked lDDT, TM-score):
#   cd benchmark && python -m scoring.score pair --model <pred.cif> --reference <gt>
#
# GOTCHAS
# - ARCH_OPTS must repeat the --model.* and chemmap flags the checkpoint was TRAINED with. Wrong or missing flags do not
#   error; you silently evaluate a different model. The default below (with CHEM=1) matches the training launchers.
# - --model_name selects the architecture (keep protenix_base_default_v1.0.0); the weights come from CKPT_DIR / STEP.
# - EMA weights are what we report (EMA=0.999 reads <STEP>_ema_0.999.pt). EMA=none evaluates the raw weights.
# - inference_rna.py skips a sample that runs out of GPU memory ("[OOM ERROR]" in the log) or fails otherwise, carries
#   on, and exits 1 at the end; the launcher passes that exit code on. An L4 (22 GB) predicts every validation target,
#   but the in-loop metrics of the largest one run out of memory and are skipped; use an A100 / H100 / RTX PRO 6000 for
#   a complete eval.
# - Compare numbers only within one GPU type. On gpu_b300 / gpu_rtx6000 nucleo_env.sh loads nucleo_bw (docs/install.md).
# - TEST_SETS defaults to the configs_data.py validation sets (eval_external, plus eval_internal where its data are
#   present).
# =====================================================================================================================

# ----------------------------------------------------- CONFIG -------------------------------------------------------
WORK_DIR=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
CKPT_DIR=${CKPT_DIR:?set CKPT_DIR=<output/<exp>/<run>/<run>_<date>/checkpoints>}
STEP=${STEP:?set STEP=<checkpoint step, e.g. 14499>}
SEED=${SEED:-101}
EMA=${EMA:-0.999}
CHEM=${CHEM:-1}                                         # 1 if the checkpoint was trained with chemical mapping input
TEST_SETS=${TEST_SETS:-}                                # empty: the configs_data.py default
EXP=${EXP:-$(date +%Y%m%d)_eval}
TAG=${TAG:-$(basename "$(dirname "$(dirname "$CKPT_DIR")")")_$STEP}
PROJECT=${PROJECT:-Nucleo_${EXP#*_}}
USE_WANDB=${USE_WANDB:-false}
run_name="${TAG}_s${SEED}"
base_dir="$WORK_DIR/output/$EXP/$run_name/"

ARCH_OPTS=${ARCH_OPTS:-"--model.contact_map_module.enable true --model.template_embedder.empty_returns_zero true"}
if [ "$CHEM" = 1 ]; then
  ARCH_OPTS="$ARCH_OPTS --data.chemical_mapping.enable_1D true --data.chemical_mapping.enable_2D true --data.template.enable_1D true --data.template.enable_2D true"
else
  ARCH_OPTS="$ARCH_OPTS --data.chemical_mapping.enable_1D false --data.chemical_mapping.enable_2D false"
fi
if [ "$EMA" = none ]; then EMA_OPTS="--eval_ema_only false --ema_decay -1"; else EMA_OPTS="--eval_ema_only true --ema_decay $EMA"; fi

options="--model_name protenix_base_default_v1.0.0 --run_name $run_name --project $PROJECT --base_dir $base_dir \
--eval_checkpoint_dir $CKPT_DIR --eval_checkpoint_start_step $STEP --eval_checkpoint_end_step $STEP $EMA_OPTS \
--eval_metrics true --eval_first true --eval_only true --save_eval_structures true --use_wandb $USE_WANDB \
${TEST_SETS:+--data.test_sets $TEST_SETS }--data.num_dl_workers 4 --data.overlap_check warn \
--data.msa.enable true --data.msa.enable_rna_msa true --data.template.enable_3D true --data.template.enable_contact true \
--test_max_n_token 1024 --metrics.per_entity_metrics true \
--metrics.clash.chunk_size 1024 --seed $SEED --dtype bf16 \
--log_interval 1 --eval_interval 1 --checkpoint_interval 1 --max_steps 100000 --warmup_steps 1 --lr 0.0001 $ARCH_OPTS"

if [ -n "${PRINT_OPTIONS:-}" ]; then echo "$options"; exit 0; fi

# ----------------------------------------------------- RUN ----------------------------------------------------------
suffix=$([ "$EMA" = none ] && echo "" || echo "_ema_$EMA")
[ -s "$CKPT_DIR/${STEP}${suffix}.pt" ] || { echo "MISSING: $CKPT_DIR/${STEP}${suffix}.pt"; exit 1; }
: "${NUCLEO_DATA_ROOT:?set NUCLEO_DATA_ROOT to the data root (docs/datasets.md, section 1)}"
source "$WORK_DIR/tutorial/launchers/nucleo_env.sh"   # nucleo, or nucleo_bw on B300 / RTX PRO 6000
cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH:-}:$WORK_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "Job ${LSB_JOBID:-local} on $(hostname) at $(date); $(nvidia-smi --query-gpu=name --format=csv,noheader)"
mkdir -p "$base_dir" "$WORK_DIR/output/$EXP/results"
{ echo "head_sha: $(git rev-parse HEAD)"; echo "checkpoint: $CKPT_DIR @ $STEP (EMA $EMA)"; echo "options: $options"
  git status --porcelain; git diff HEAD; } > "$WORK_DIR/output/$EXP/results/${run_name}.gitstate.txt"
python3 ./runner/inference_rna.py $options
rc=$?
echo "Finished with exit code $rc at $(date)"
exit $rc   # LSF records the runner's exit, so a job with failed samples shows as Exited

# ----------------------------------------------------- 15-SEED CELL -------------------------------------------------
# The benchmark cell (seeds 101..115, 5 samples each, top 5 by pLDDT, best of 5). Submit from the repo root:
#   for s in $(seq 101 115); do CKPT_DIR=... STEP=... SEED=$s EXP=... bsub < tutorial/launchers/eval_checkpoint.sh; done
