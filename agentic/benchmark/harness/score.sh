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

# Score the campaign on LSF, three chained jobs: list the unscored models (score.py list), score them in NSHARD array
# jobs (score_files.py, the checkout's benchmark/scoring), then write scores/summary.tsv (score.py summary),
# scores/usage.tsv (usage.py) and figures/scatter.png (plot_scatter.py). Re-run it after retries: scored models are kept.
# The jobs run in the conda env $NUCLEO_INFER_ENV (default nucleo), which carries benchmark/scoring's dependencies.
# Usage: [NSHARD=8] bash harness/score.sh            (the job body: score.sh --job list|shard|summary)
. "$(dirname "$0")/common.sh"
if [ "${1:-}" = --job ]; then
  eval "$(mamba shell hook --shell bash)"; mamba activate "${NUCLEO_INFER_ENV:-nucleo}"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$CHECKOUT
  case $2 in
    list) python "$C/harness/score.py" list;;
    shard) cd "$CHECKOUT/benchmark" && SHARD=$((LSB_JOBINDEX - 1)) NSHARD=$3 \
             python "$C/harness/score_files.py" "$C/scores/list.tsv" "$C/scores";;
    summary) python "$C/harness/score.py" summary && python "$C/harness/usage.py" && python "$C/harness/plot_scatter.py";;
  esac
  exit
fi
NS=${NSHARD:-8}
B=(-q "$CPU_QUEUE" -n 1 "${PFLAG[@]}")
bsub "${B[@]}" -W 0:30 -J "${PREFIX}_sc_list" -o "$C/scores/list.%J.out" bash "$C/harness/score.sh" --job list
bsub "${B[@]}" -W 6:00 -J "${PREFIX}_sc_shard[1-$NS]" -w "done(${PREFIX}_sc_list)" -o "$C/scores/shard.%J.%I.out" \
  bash "$C/harness/score.sh" --job shard "$NS"
bsub "${B[@]}" -W 1:00 -J "${PREFIX}_sc_summary" -w "ended(${PREFIX}_sc_shard)" -o "$C/scores/summary.%J.out" \
  bash "$C/harness/score.sh" --job summary
echo "summary lands in $C/scores/summary.tsv (and scores/summary.<job>.out)"
