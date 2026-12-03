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

# Create one benchmark campaign (one cell: agent x model x effort) under $NUCLEO_AGENTIC_ROOT.
#   bash agentic/benchmark/harness/new_campaign.sh AGENT EFFORT [--ref GITREF] [--targets T1,T2,...] [--name NAME]
#     [--inputs DIR] [--mode benchmark|real] [--skill NAME]
# AGENT: claude (Claude Code) or codex (Codex CLI); the model is CLAUDE_MODEL / CODEX_MODEL of harness.env, MODEL=...
#   overrides it. EFFORT: the agent's effort / reasoning level (low, medium, high, xhigh).
# --skill: the agentic/skills/<NAME> the agents run (default predict-and-select, the Nucleo CASP fleet); recorded in
#   campaign.env and grid.yaml.
# --ref: the workflow commit or branch to benchmark (default HEAD of this repository). --targets: a subset (smoke
#   test); default every target of the input set. --inputs: the staged input set (default $NUCLEO_AGENTIC_INPUTS), a
#   folder with targets.tsv and one folder per target, e.g. SET/inputs from blind_eval/stage.py (its targets.tsv names
#   each target's reference).
# --mode: the workflow mode the prompt sets (default benchmark: web research before the cutoff, archive hits of the
#   target dropped, escalation off; harness/prompt_template.md). real: the workflow as on a new target (no web date
#   limit, archive hits usable, escalation per the PLAYBOOK; harness/prompt_template_real.md). Real mode
#   is valid only on structures that are not public anywhere (a blind set); the name gets a _real suffix.
# Run from the repository root, on a compute node (it clones the repository and copies the inputs). Writes
# <root>/<name>/: checkout/ (the workflow under test, with links to this repository's weights, its CCD files and its
# prebuilt layer-norm kernel), inputs/, harness/ (a frozen copy of these scripts), config/{harness.env,site.env,
# campaign.env,grid.yaml}, approvals/, logs/, runs/, scores/, figures/. Stops (exit 2) when neither
# release_data/ccd_cache nor $NUCLEO_DATA_ROOT/ccd_cache holds the CCD (docs/install.md, section 4).
set -eu
AGENT=$1; EFFORT=$2; shift 2
REF=HEAD; SUBSET=""; NAME=""; INPUTS=""; MODE=benchmark; SKILL=predict-and-select
while [ $# -gt 0 ]; do
  case $1 in
    --ref) REF=$2; shift 2;;
    --targets) SUBSET=$2; shift 2;;
    --name) NAME=$2; shift 2;;
    --inputs) INPUTS=$2; shift 2;;
    --mode) MODE=$2; shift 2;;
    --skill) SKILL=$2; shift 2;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
case $MODE in benchmark|real) ;; *) echo "--mode must be benchmark or real"; exit 2;; esac
REPO=$(git rev-parse --show-toplevel)
H=$REPO/agentic/benchmark/harness
[ -f "$REPO/.env" ] && { set -a; . "$REPO/.env"; set +a; }
. "$H/harness.env"
case $AGENT in
  claude) MODEL=${MODEL:-$CLAUDE_MODEL};;
  codex) MODEL=${MODEL:-$CODEX_MODEL};;
  *) echo "AGENT must be claude or codex"; exit 2;;
esac
: "${NUCLEO_AGENTIC_ROOT:?set it in harness.env or the environment}"
IN=$(cd "${INPUTS:-${NUCLEO_AGENTIC_INPUTS:?set it in harness.env, the environment or with --inputs}}" && pwd)
TT=$IN/targets.tsv; [ -f "$TT" ] || { echo "no $TT"; exit 2; }
for c in target cutoff description; do
  head -1 "$TT" | tr '\t' '\n' | grep -qx "$c" || { echo "$TT has no '$c' column"; exit 2; }
done
SHA=$(git -C "$REPO" rev-parse "$REF")
# the workflow's research starts from each target's description: refuse a selected target without one
NODESC=$(awk -F'\t' -v s=",$SUBSET," 'NR==1{for(i=1;i<=NF;i++) if($i=="description") c=i}
  NR>1 && (s == ",," || index(s, "," $1 ",")) && $c ~ /^[ \t]*$/{printf "%s ", $1}' "$TT")
[ -z "$NODESC" ] || { echo "no description for: $NODESC- add one line per target (what the RNA is) to targets.tsv"; exit 2; }
NAME=${NAME:-$(date +%Y%m%d)_${AGENT}_${MODEL//./}_${EFFORT}}
[ "$MODE" = real ] && [ "${NAME%_real}" = "$NAME" ] && NAME=${NAME}_real
C=$NUCLEO_AGENTIC_ROOT/$NAME
[ -e "$C" ] && { echo "$C exists"; exit 2; }
# every prediction needs the CCD: this repository's release_data/ccd_cache (linked into the checkout below) or
# $NUCLEO_DATA_ROOT/ccd_cache, which configs/configs_data.py reads only when it also holds clusters-by-entity-40.txt
ccd_pair() {
  for n in components.cif components.v20240608.cif; do [ -f "$1/$n" ] && [ -f "$1/$n.rdkit_mol.pkl" ] && return 0; done
  return 1
}
DR=${NUCLEO_DATA_ROOT:-}
if ! ccd_pair "$REPO/release_data/ccd_cache" \
   && ! { [ -n "$DR" ] && ccd_pair "$DR/ccd_cache" && [ -f "$DR/ccd_cache/clusters-by-entity-40.txt" ]; }; then
  echo "no CCD for the campaign: neither $REPO/release_data/ccd_cache nor \$NUCLEO_DATA_ROOT/ccd_cache" \
    "(NUCLEO_DATA_ROOT=${DR:-unset}) holds components.v20240608.cif and its .rdkit_mol.pkl; install it" \
    "(docs/install.md, section 4) and run again"
  exit 2
fi
mkdir -p "$C"/{config,approvals,logs,runs,scores,figures,inputs}

# the workflow under test: a clone at SHA, its .env and links to this repository's weights files
git clone -q "$REPO" "$C/checkout"
git -C "$C/checkout" checkout -q "$SHA"
[ -f "$C/checkout/agentic/skills/$SKILL/SKILL.md" ] || { echo "no skill $SKILL at $REF (agentic/skills/$SKILL/SKILL.md)"; exit 2; }
# the harness reads the full .env (config/site.env); the agent's checkout gets it without the evaluation roots
if [ -f "$REPO/.env" ]; then
  cp "$REPO/.env" "$C/config/site.env"
  grep -v -E '^[[:space:]]*(export[[:space:]]+)?NUCLEO_(INTERNAL_EVAL_DIR|EVALS_ROOT)=' "$REPO/.env" > "$C/checkout/.env"
fi
W=release_data/checkpoints
(cd "$REPO/$W" && find . -name '*.pt') | while read -r f; do
  mkdir -p "$(dirname "$C/checkout/$W/$f")"; ln -sfn "$REPO/$W/$f" "$C/checkout/$W/$f"
done
(cd "$C/checkout/$W" && sha256sum -c --ignore-missing --quiet SHA256SUMS) \
  || { echo "weights checksum mismatch under $REPO/$W: see docs/install.md"; exit 2; }
# the untracked files predictions need besides the weights: the CCD of this repository (release_data/ccd_cache/,
# docs/install.md section 4) and its prebuilt layer-norm kernel (nucleo/model/layer_norm/*.so, section 5), as links
CCD=release_data/ccd_cache
if [ -d "$REPO/$CCD" ]; then
  mkdir -p "$C/checkout/$CCD"
  find "$REPO/$CCD" -maxdepth 1 -type f -printf '%f\n' | while read -r f; do
    ln -sfn "$REPO/$CCD/$f" "$C/checkout/$CCD/$f"
  done
fi
LN=nucleo/model/layer_norm
for f in "$REPO/$LN"/*.so; do
  if [ -f "$f" ]; then ln -sfn "$f" "$C/checkout/$LN/$(basename "$f")"; fi
done
mkdir -p "$C/checkout/output"

# inputs: all targets or the subset, in targets.tsv order
head -1 "$TT" > "$C/inputs/targets.tsv"
awk -F'\t' -v s=",$SUBSET," 'NR>1 && (s == ",," || index(s, "," $1 ","))' "$TT" >> "$C/inputs/targets.tsv"
awk -F'\t' 'NR>1{print $1}' "$C/inputs/targets.tsv" | while read -r T; do cp -r "$IN/$T" "$C/inputs/"; done
NT=$(($(wc -l < "$C/inputs/targets.tsv") - 1))
[ "$NT" -gt 0 ] || { echo "no targets selected"; exit 2; }
# the set's reference structures' folders, and with --inputs the set's arms/ and report/ (blind_eval/), join the
# prompt's blind-run list (run_agent.sh)
BLIND_REFS=$(awk -F'\t' 'NR==1{for(i=1;i<=NF;i++) if($i=="reference") c=i} NR>1 && c && $c!=""{print $c}' "$TT" \
  | xargs -r -n1 dirname | sort -u | paste -sd' ')
BLIND_SET=""; [ -n "$INPUTS" ] && BLIND_SET=$(dirname "$IN")

cp -r "$H" "$C/harness"
rm -f "$C/harness/new_campaign.sh"
mv "$C/harness/harness.env" "$C/config/harness.env"
PREFIX=ab$(printf '%s' "$NAME" | md5sum | cut -c1-6)
# the staged inputs' identity (per target: its files and cutoff; score_files.py --inputs-identity), for provenance
INPUTS_SHA256=$(python3 "$C/harness/score_files.py" --inputs-identity "$C/inputs" | sha256sum | cut -c1-64)
cat > "$C/config/campaign.env" <<EOT
CAMPAIGN=$NAME
AGENT=$AGENT
MODEL=$MODEL
EFFORT=$EFFORT
MODE=$MODE
BLIND_REFS="$BLIND_REFS"
BLIND_SET="$BLIND_SET"
PREFIX=$PREFIX
AGENTIC_ROOT=$NUCLEO_AGENTIC_ROOT
SKILL=$SKILL
SOURCE_REPO=$REPO
INPUTS=$IN
INPUTS_SHA256=$INPUTS_SHA256
EOT
cat > "$C/config/grid.yaml" <<EOT
# Frozen design of this campaign (agentic/benchmark/README.md). Written by new_campaign.sh $(date -Is).
campaign: $NAME
workflow: $SKILL (agentic/skills/$SKILL)
workflow_commit: $SHA   # checkout/ is a clone at this commit (--ref $REF)
agent: $AGENT ($( [ "$AGENT" = claude ] && claude --version 2>/dev/null || codex --version 2>/dev/null | tail -1))
model: $MODEL
effort: $EFFORT
reps: 1, and one retry from scratch for a run that ships no EXPERT bundle (retry.sh)
targets: inputs/targets.tsv ($NT targets, from $IN)
mode: $MODE
prompt: harness/prompt_template$([ "$MODE" = real ] && echo _real).md
reply_policy: harness/replies/ (canned replies keyed by stop type; any other reply is flagged)
settings: config/harness.env
scorer: checkout/benchmark/scoring, best-of-5 TM and OST lDDT vs the evaluation references
EOT
echo "campaign $C ($NT targets, workflow $SHA, job prefix $PREFIX)"
echo "next: cd $C && MAX=12 bash harness/supervise.sh   (in a persistent shell, e.g. tmux or an LSF job)"
