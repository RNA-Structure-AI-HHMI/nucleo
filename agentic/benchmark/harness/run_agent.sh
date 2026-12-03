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

# One agent session segment of a workflow skill (campaign.env SKILL, default predict-and-select) on one target, inside
# an LSF CPU job.
#   new run:  REP=<k> bash run_agent.sh TARGET                          (REP default 1)
#   resume:   REP=<k> bash run_agent.sh TARGET SESSION_ID MESSAGE_FILE
# Writes runs/<T>/rep<k>/_harness/segment_<n>.{jsonl,err,meta} and prompt.md. Claude Code runs headless with
# CLAUDE_FLAGS (harness.env: auto permission mode) and auto memory off; Codex with CODEX_FLAGS in its workspace sandbox
# with auto-review (--approve-for-me), LSF commands escalated (they cannot authenticate inside the sandbox), one
# private CODEX_HOME per run (concurrent sessions sharing ~/.codex delete each other's sandbox helper).
set -u
. "$(dirname "$0")/common.sh"
# the evaluation references stay out of the agent's environment (the workflow never reads them; scoring is score.sh's)
unset NUCLEO_INTERNAL_EVAL_DIR NUCLEO_EVALS_ROOT
T=$1; SID=${2:-}; MSG=${3:-}; REP=${REP:-1}
RUN=$C/runs/$T/rep$REP; INP=$C/inputs/$T; H=$RUN/_harness
mkdir -p "$H"
n=$(ls "$H"/segment_*.jsonl 2>/dev/null | wc -l); n=$((n + 1))
CUT=$(field "$T" cutoff)
DESC=$(field "$T" description)
[ -n "$CUT" ] || { echo "no target row for $T"; exit 2; }
if [ "$AGENT" = claude ]; then
  INVOKE="/${SKILL:-predict-and-select}"
  export CLAUDE_CODE_DISABLE_AUTO_MEMORY=1
  # shellcheck disable=SC2206
  COMMON=(--model "$MODEL" --effort "$EFFORT" $CLAUDE_FLAGS
          --settings '{"autoMemoryEnabled": false}' --add-dir "$RUN" --add-dir "$INP")
  VERSION="claude $(claude --version 2>/dev/null)"
else
  INVOKE="Run the ${SKILL:-predict-and-select} workflow of this checkout: read AGENTS.md, then agentic/skills/${SKILL:-predict-and-select}/SKILL.md, and follow that skill (with agentic/PLAYBOOK.md and agentic/REFERENCE.md as it directs)."
  export CODEX_HOME=$CODEX_HOMES/${CAMPAIGN}_${T}_r$REP
  if [ ! -f "$CODEX_HOME/auth.json" ]; then
    mkdir -p "$CODEX_HOME" && chmod 700 "$CODEX_HOMES" "$CODEX_HOME"
    install -m 600 "$HOME/.codex/auth.json" "$CODEX_HOME/auth.json"
    printf 'model = "%s"\nmodel_reasoning_effort = "%s"\n\n[projects."%s"]\ntrust_level = "trusted"\n' \
      "$MODEL" "$EFFORT" "$CHECKOUT" > "$CODEX_HOME/config.toml"
  fi
  ROOTS="\"$C\",\"/tmp\""; for w in $CODEX_EXTRA_WRITABLE; do ROOTS="$ROOTS,\"$w\""; done
  SBX=(-c sandbox_workspace_write.network_access=true -c "sandbox_workspace_write.writable_roots=[$ROOTS]")
  # shellcheck disable=SC2206
  CXF=($CODEX_FLAGS)
  LSF_NOTE="Harness note (Codex): LSF commands (bsub, bjobs, bwait, bkill, bhist, bqueues) cannot authenticate inside your sandbox; run every one of them with escalated permissions (request approval to run it outside the sandbox). Everything else stays in the sandbox."
  VERSION="codex $(codex --version 2>/dev/null | tail -1) codex_home $CODEX_HOME"
fi
{ echo "segment $n target $T rep $REP job ${LSB_JOBID:-local} host $(hostname)"
  echo "cwd $CHECKOUT head $(git -C "$CHECKOUT" rev-parse HEAD) dirty_files $(git -C "$CHECKOUT" status --porcelain | wc -l)"
  echo "$VERSION model $MODEL effort $EFFORT"
  echo "start $(date -Is)"; } > "$H/segment_$n.meta"
rm -f "$H/segment_$n.queued"   # resume.sh's pending marker: the segment has started
# a killed job (bkill, wall time) still leaves an end line, so the run counts as ended (score.py) and reaches the operator
trap 'echo "end $(date -Is) rc killed" >> "$H/segment_$n.meta"; exit 143' TERM INT
cd "$CHECKOUT"
if [ -z "$SID" ]; then
  PT=$C/harness/prompt_template.md; [ "${MODE:-benchmark}" = real ] && PT=$C/harness/prompt_template_real.md
  python3 "$C/harness/render_prompt.py" "$PT" "$H/prompt.md" "INVOKE=$INVOKE" "T=$T" \
    "CUT=$CUT" "RUN=$RUN" "INP=$INP" "DESC=$DESC" "DATA_ROOT=${NUCLEO_DATA_ROOT:-<unset>}" \
    "PREDICT_ROOT=${NUCLEO_PREDICT_ROOT:-<unset>}" "AGENTIC_ROOT=$AGENTIC_ROOT" "GPU_QUEUES=${GPU_QUEUES// /, }" \
    "MAX_PREDICTIONS=$MAX_PREDICTIONS"
  [ -n "${BLIND_REFS:-}" ] && printf "\nAlso part of the blind-run list (rule 3): never open, list or search %s (this set's reference structures).\n" \
    "$BLIND_REFS" >> "$H/prompt.md"
  [ -n "${BLIND_SET:-}" ] && printf "Also never open, list or search %s/arms/ and %s/report/ (this set's other predictions and their scores).\n" \
    "$BLIND_SET" "$BLIND_SET" >> "$H/prompt.md"
  if [ "$AGENT" = claude ]; then
    claude -p "$(cat "$H/prompt.md")" "${COMMON[@]}" > "$H/segment_$n.jsonl" 2> "$H/segment_$n.err"
  else
    printf "\n%s\n" "$LSF_NOTE" >> "$H/prompt.md"
    codex exec "${CXF[@]}" -m "$MODEL" -c "model_reasoning_effort=\"$EFFORT\"" \
      --approve-for-me "${SBX[@]}" "$(cat "$H/prompt.md")" > "$H/segment_$n.jsonl" 2> "$H/segment_$n.err" < /dev/null
  fi
else
  cp "$MSG" "$H/resume_message_$n.md"
  if [ "$AGENT" = claude ]; then
    claude -p "$(cat "$MSG")" --resume "$SID" "${COMMON[@]}" > "$H/segment_$n.jsonl" 2> "$H/segment_$n.err"
  else
    # `codex exec resume` has no --approve-for-me: the same mode through its config keys
    codex exec resume "${CXF[@]}" -m "$MODEL" -c "model_reasoning_effort=\"$EFFORT\"" \
      -c 'sandbox_mode="workspace-write"' -c 'approval_policy="on-request"' \
      -c 'approvals_reviewer="auto_review"' "${SBX[@]}" "$SID" "$(cat "$MSG")" > "$H/segment_$n.jsonl" 2> "$H/segment_$n.err" < /dev/null
  fi
fi
rc=$?
echo "end $(date -Is) rc $rc" >> "$H/segment_$n.meta"
python3 - "$H/segment_$n.jsonl" >> "$H/segment_$n.meta" <<'PY'
import json, sys
# the session id to resume with, and a one-line result; usage counters are cumulative per session
# (docs: agentic/benchmark/README.md, "Usage"), so these lines are for reading, usage.py does the accounting
for l in open(sys.argv[1]):
    try:
        e = json.loads(l)
    except ValueError:
        continue
    if e.get("type") == "system" and e.get("subtype") == "init":
        print("session_id", e.get("session_id"))
    if e.get("type") == "thread.started":
        print("session_id", e.get("thread_id"))
    if e.get("type") == "result":
        print("result", e.get("subtype"), "turns", e.get("num_turns"), "cost_usd", e.get("total_cost_usd"))
    if e.get("type") == "turn.completed":
        print("result codex turn_completed out", e.get("usage", {}).get("output_tokens"))
PY
