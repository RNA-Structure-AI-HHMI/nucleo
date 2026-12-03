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

# Resume a stopped run (the target's latest rep) with one canned reply (harness/replies/<ID>.md); log it in approvals/.
# Usage: bash harness/resume.sh TARGET REPLY_ID "<one-line reason the stop matched this reply>"
set -eu
. "$(dirname "$0")/common.sh"
T=$1; R=$2; WHY=$3
RT=$C/harness/replies/$R.md; [ -f "$RT" ] || { echo "no reply $R (harness/replies/)"; exit 2; }
r=$(latest_rep "$T"); [ -n "$r" ] || { echo "no run for $T"; exit 2; }
REP=${r##*/rep}; H=$r/_harness
SID=$(grep -h '^session_id' "$H"/segment_*.meta | tail -1 | cut -d' ' -f2)
[ -n "$SID" ] || { echo "no session id in $H (the session never started: use retry.sh)"; exit 2; }
n=$(( $(ls "$H"/segment_*.jsonl | wc -l) + 1 ))
# the reply as sent: the template with harness.env's MAX_PREDICTIONS filled in
M=$C/approvals/${T}_r${REP}_seg${n}_$R.message.md
python3 "$C/harness/render_prompt.py" "$RT" "$M" "MAX_PREDICTIONS=$MAX_PREDICTIONS"
printf "target %s rep %s segment %s reply %s at %s\nreason: %s\n" "$T" "$REP" $n "$R" "$(date -Is)" "$WHY" \
  > "$C/approvals/${T}_r${REP}_seg${n}_$R.md"
J=$(bsub -q "$CPU_QUEUE" -n "$AGENT_SLOTS" -W "$AGENT_WALL" "${PFLAG[@]}" -J "${PREFIX}_res_$T" -o "$C/logs/${T}_r${REP}_s$n.%J.out" \
  env REP="$REP" bash "$C/harness/run_agent.sh" "$T" "$SID" "$M" | sed -n 's/^Job <\([0-9]*\)>.*/\1/p')
[ -n "$J" ] || { echo "bsub failed"; exit 2; }
# the run is pending until the job starts (score.py ended(); run_agent.sh removes the file when it writes its meta)
echo "job $J queued $(date -Is)" > "$H/segment_$n.queued"
echo "Job <$J> submitted"
