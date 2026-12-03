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
#BSUB -W 4:00
#BSUB -q gpu_l4
#BSUB -J nucleo_smoke
#BSUB -P <your_project>
#BSUB -o output/smoke/smoke_%J.out
#BSUB -e output/smoke/smoke_%J.err
# =====================================================================================================================
# SMOKE TEST: run the exact options of a training launcher at toy scale before you spend a week of GPUs on it.
#
# What it does: asks another launcher for its option string (PRINT_OPTIONS=1), then appends scale overrides (later
# flags win): 1 GPU, crop 256, RNAs <= 384 tokens in training AND eval, 300 steps, evals at steps 0 / 149 / 299, no
# wandb, its own output dir. Same data, same model flags, same eval sets as the real run. When the launcher logs to
# wandb, the wandb login and entity are checked up front instead (a warning in the .out log when they fail).
#
# Use:
#   mkdir -p output/smoke
#   LAUNCHER=tutorial/launchers/train_from_protenix.sh EXP=... RUN_NAME=... bsub < tutorial/launchers/smoke_test.sh
#   (pass every env var the launcher itself requires; they are forwarded to it; set #BSUB -P and -q for your cluster)
#
# Pass when, in output/smoke/<run>/:
#   1. the training loss is finite at every logged step (grep "loss" in the .err log);
#   2. every test set you asked for printed "Step N, eval <set>" at steps 0, 149 and 299;
#   3. fixed_val_loss.tsv has rows for those sets;
#   4. overlap_check.tsv exists and every row you see is one you expected (data.overlap_check);
#   5. the .out log has no "WARNING: wandb" line (the real run would stop at wandb.init).
#
# GOTCHAS
# - Short RNAs only (<= 384 tokens) so it fits a 22 GB L4. That is the point: it tests wiring, not memory.
# - A smoke test on L4 is fine for checking wiring. Never compare numbers across GPU types.
# - Any GPU queue but L4 for numbers you compare; on gpu_b300 / gpu_rtx6000 nucleo_env.sh loads nucleo_bw.
# - Run from the repo root. Never write options or outputs under /tmp: compute nodes cannot see the login node's /tmp.
# =====================================================================================================================
set -u
LAUNCHER=${LAUNCHER:?set LAUNCHER=<path of the training launcher to smoke-test>}
WORK_DIR=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
cd "$WORK_DIR"

base=$(PRINT_OPTIONS=1 bash "$LAUNCHER" | tail -1)
[ -n "$base" ] || { echo "$LAUNCHER printed no options (does it support PRINT_OPTIONS=1?)"; exit 1; }
out="$WORK_DIR/output/smoke/"
overrides="--run_name smoke_$(basename "$LAUNCHER" .sh) --base_dir $out --use_wandb false \
--train_crop_size 256 --train_max_n_token 384 --test_max_n_token 384 \
--max_steps 300 --eval_interval 150 --checkpoint_interval 100000 --eval_first true \
--iters_to_accumulate 1 --fixed_val_loss.n_seeds 1 --data.num_dl_workers 4"

if [ -n "${PRINT_OPTIONS:-}" ]; then echo "$base $overrides"; exit 0; fi

source "$WORK_DIR/tutorial/launchers/nucleo_env.sh"   # nucleo, or nucleo_bw on B300 / RTX PRO 6000
export PYTHONPATH="${PYTHONPATH:-}:$WORK_DIR"
: "${NUCLEO_DATA_ROOT:?set NUCLEO_DATA_ROOT to the data root (docs/datasets.md, section 1)}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# the real run logs to wandb, this one does not: check the login and the entity now, not at the real run's wandb.init
if [[ " $base " == *" --use_wandb true "* ]]; then
  entity=$(sed -n 's/.*--wandb_entity \([^ ]*\).*/\1/p' <<< "$base")
  python3 - "$entity" <<'PY' || echo "WARNING: wandb check failed (above): run 'wandb login', or give the launcher --wandb_entity <yours>, or set USE_WANDB=false"
import sys
from configs.configs_base import basic_configs
entity = sys.argv[1] or basic_configs["wandb_entity"]
try:
    import wandb
    v = wandb.Api().viewer
except Exception as e:  # noqa: BLE001 - any failure here is the warning
    sys.exit(f"wandb: no usable login ({type(e).__name__}: {e})")
if entity and entity not in [v.username, v.entity] + v.teams:
    sys.exit(f"wandb: user {v.username} is not in entity {entity} (teams: {v.teams})")
print(f"wandb: logged in as {v.username}, entity {entity or v.entity} reachable")
PY
fi
echo "Job ${LSB_JOBID:-local} on $(hostname) at $(date); $(nvidia-smi --query-gpu=name --format=csv,noheader)"
python3 ./runner/train_rna.py $base $overrides; rc=$?
echo "Finished with exit code $rc at $(date)"
exit $rc   # LSF records the trainer's exit, so a failed smoke shows as Exited
