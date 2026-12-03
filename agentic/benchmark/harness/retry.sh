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

# Retry a target from scratch: a new session in the next rep (one retry per run that ships no EXPERT bundle; the
# scored run is the latest with a full EXPERT bundle, else with a full BASE bundle, else the latest: score.py).
# Refuses a second retry unless FORCE=1. Logs the reason in approvals/.
# Usage: bash harness/retry.sh TARGET "<one-line reason>"
set -eu
. "$(dirname "$0")/common.sh"
T=$1; WHY=$2
r=$(latest_rep "$T"); [ -n "$r" ] || { echo "no run for $T: supervise.sh starts rep1"; exit 2; }
REP=$(( ${r##*/rep} + 1 ))
[ "$REP" -le 2 ] || [ "${FORCE:-0}" = 1 ] || { echo "$T already has rep$((REP - 1)); one retry per run (FORCE=1 overrides)"; exit 2; }
mkdir -p "$C/runs/$T/rep$REP"
printf "target %s retry rep %s at %s\nreason: %s\n" "$T" "$REP" "$(date -Is)" "$WHY" > "$C/approvals/${T}_r${REP}_retry.md"
bsub -q "$CPU_QUEUE" -n "$AGENT_SLOTS" -W "$AGENT_WALL" "${PFLAG[@]}" -J "${PREFIX}_r${REP}_$T" -o "$C/logs/${T}_r${REP}_s1.%J.out" \
  env REP="$REP" bash "$C/harness/run_agent.sh" "$T"
