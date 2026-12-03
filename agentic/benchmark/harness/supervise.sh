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

# Keep MAX sessions running: every 2 min, launch the next unstarted target (targets.tsv order) while fewer than MAX
# of this campaign's agent jobs are pending or running. Exit (for the operator) when a run's latest segment ended
# without a full EXPERT bundle, printing it: answer it with resume.sh (a canned reply) or retry.sh (a fresh rep), or
# accept it; then start supervise.sh again. Also exits when every target has ended (ALL_DONE).
# State: harness/.handled (stops the operator has seen). Usage: MAX=12 bash harness/supervise.sh
. "$(dirname "$0")/common.sh"
S=$C/harness/.handled; touch "$S"; MAX=${MAX:-12}
while true; do
  stop=0
  for T in $(awk -F'\t' 'NR>1{print $1}' "$TARGETS"); do
    r=$(latest_rep "$T"); [ -n "$r" ] || continue
    m=$(last_meta "$r"); [ -n "$m" ] && grep -q "^end" "$m" || continue
    queued "$r" && continue
    key="$T:$(basename "$r"):$(basename "$m")"
    if [ "$(n_expert "$r")" -lt 5 ] && ! grep -qx "$key" "$S"; then
      echo "NEEDS_OPERATOR $T $(basename "$r") $(basename "$m") expert=$(n_expert "$r")$([ -e "$r/bundle/DO_NOT_SHIP.md" ] && echo ' do_not_ship') $(grep -E '^end|^result' "$m" | tr '\n' ' ' | cut -c1-160)"
      echo "$key" >> "$S"; stop=1
    fi
  done
  [ $stop = 1 ] && exit 0
  a=$(active)
  while [ "$a" -lt "$MAX" ]; do
    T=$(awk -F'\t' 'NR>1{print $1}' "$TARGETS" | while read -r t; do [ -e "$C/runs/$t/rep1" ] || { echo "$t"; break; }; done)
    [ -z "$T" ] && break
    mkdir -p "$C/runs/$T/rep1"
    bsub -q "$CPU_QUEUE" -n "$AGENT_SLOTS" -W "$AGENT_WALL" "${PFLAG[@]}" -J "${PREFIX}_s_$T" -o "$C/logs/${T}_r1_s1.%J.out" \
      env REP=1 bash "$C/harness/run_agent.sh" "$T" > /dev/null
    echo "launch $T rep1 $(date -Is)" >> "$C/logs/waves.log"; echo "LAUNCHED $T"; a=$((a + 1))
  done
  left=$(awk -F'\t' 'NR>1{print $1}' "$TARGETS" | while read -r t; do [ -e "$C/runs/$t/rep1" ] || echo "$t"; done | wc -l)
  [ "$left" = 0 ] && [ "$(active)" = 0 ] && { echo "ALL_DONE"; exit 0; }
  sleep 120
done
