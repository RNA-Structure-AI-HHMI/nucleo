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

# Predict one arm on every staged target of a blind set: one GPU job per target (fleet_predict.py), 75 structures per
# target as the evals run them, OpenMM relax on (the evals score relaxed structures; --no-relax skips it), top 5 by
# the spec's ranker. Targets whose arm already has its top 5 are skipped.
#   bash blind_eval/predict.sh SET ARM [--spec fleet_specs/X.yaml] [--templates mmseqs|user|none] [--no-relax]
# ARM: fleet (the Nucleo CASP fleet, 5 members x 3 seeds x 5 samples, one pick per member), nucleo_post_casp
#      (Nucleo post-CASP, 15 seeds x 5 samples), or any name with --spec: a spec of N members gets ceil(15 / N) seeds
#      x 5 samples. Templates: the staged templates_user/ when the target has one, else templates_mmseqs/;
#      --templates overrides.
# Output: SET/arms/<ARM>/<T>/ (fleet_predict.py's layout) and SET/arms/<ARM>/arm.env (the settings).
# Queue: $NUCLEO_GPU_QUEUE (required; docs/lsf.md); GPU=<queue> overrides. One GPU type per arm keeps the coordinates
# comparable.
# Project: $NUCLEO_LSF_PROJECT when set. The jobs inherit the exported NUCLEO_* variables.
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
S=$(cd "$1" && pwd); ARM=$2; shift 2
SPEC=""; TPL=""; RELAX=openmm
while [ $# -gt 0 ]; do
  case $1 in
    --spec) SPEC=$2; shift 2;;
    --templates) TPL=$2; shift 2;;
    --no-relax) RELAX=none; shift;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
Q=${GPU:-${NUCLEO_GPU_QUEUE:-}}
[ -n "$Q" ] || { echo "set NUCLEO_GPU_QUEUE to your cluster's GPU queue (docs/lsf.md), or GPU=<queue> for one call"; exit 2; }
case $ARM in
  fleet) SPEC=${SPEC:-fleet_specs/nucleo_casp_fleet.yaml};;
  nucleo_post_casp) SPEC=${SPEC:-fleet_specs/nucleo_post_casp.yaml};;
  *) [ -n "$SPEC" ] || { echo "arm $ARM needs --spec"; exit 2; };;
esac
case $SPEC in /*) SPECP=$SPEC;; *) SPECP=$REPO/$SPEC;; esac
[ -f "$SPECP" ] || { echo "no spec $SPECP"; exit 2; }
NMEM=$(python3 -c 'import sys, yaml; print(len(yaml.safe_load(open(sys.argv[1]))["checkpoints"]))' "$SPECP")
NSEED=$(( (15 + NMEM - 1) / NMEM )); SEEDS=$(seq -s, 101 $((100 + NSEED)))
MAXPER=$([ "$NMEM" -ge 5 ] && echo 1 || echo 5)
NTOP=$(( NMEM * MAXPER < 5 ? NMEM * MAXPER : 5 ))   # rows of a complete top 5
A=$S/arms/$ARM; mkdir -p "$A/logs"
# the code revision: git, else $NUCLEO_CODE_REV or .nucleo_rev (a tree without git metadata), else unknown
if REV=$(git -C "$REPO" rev-parse HEAD 2>/dev/null); then
  git -C "$REPO" diff --quiet HEAD -- . || REV="$REV+dirty"
else
  REV=${NUCLEO_CODE_REV:-$(head -1 "$REPO/.nucleo_rev" 2>/dev/null || true)}; REV=${REV:-unknown}
fi
cat > "$A/arm.env.new" <<EOF
ARM=$ARM
SPEC=$SPEC
SPEC_SHA256=$(sha256sum "$SPECP" | cut -d' ' -f1)
REPO_COMMIT=$REV
SEEDS=$SEEDS
N_SAMPLE=5
MAX_PER_CKPT=$MAXPER
RANK_BY=plddt
POSTPROCESS=$RELAX
TEMPLATES=${TPL:-default (mmseqs; templates_user when staged)}
GPU_QUEUE=$Q
EOF
# one arm = one set of settings: refuse a call that would change them (the commit may move)
if [ -f "$A/arm.env" ] && ! diff -q <(grep -v ^REPO_COMMIT "$A/arm.env") <(grep -v ^REPO_COMMIT "$A/arm.env.new") >/dev/null; then
  echo "arm $ARM was run with other settings ($A/arm.env): use a new arm name"; diff <(grep -v ^REPO_COMMIT "$A/arm.env") <(grep -v ^REPO_COMMIT "$A/arm.env.new"); rm "$A/arm.env.new"; exit 2
fi
mv "$A/arm.env.new" "$A/arm.env"
# jobs run a frozen copy of the job script: bash reads a script as it runs, so editing predict_job.sh would break running jobs
JOB=$A/logs/predict_job.$(date +%Y%m%d%H%M%S).$$.sh; cp "$REPO/blind_eval/predict_job.sh" "$JOB"
for D in "$S"/inputs/*/; do
  T=$(basename "$D"); [ -f "$D/input.json" ] || continue
  [ -f "$D/MANIFEST.tsv" ] || { echo "$T: not staged yet (python blind_eval/stage.py status $S); skipped"; continue; }
  # done = a top 5 of NTOP rows whose structures exist (a smaller pool after a failed member is not done)
  M=$A/$T/$T/fleet_top_5_by_plddt/manifest.tsv
  [ -f "$M" ] && python3 -c 'import csv, os, sys; r = list(csv.DictReader(open(sys.argv[1]), delimiter="\t")); sys.exit(0 if len(r) == int(sys.argv[2]) and all(os.path.exists(x["cif"]) for x in r) else 1)' "$M" "$NTOP" \
    && { echo "skip $T (done)"; continue; }
  bjobs -noheader -o job_name 2>/dev/null | grep -qx "bl_${ARM}_$T" && { echo "skip $T (a job is pending or running)"; continue; }
  [ -d "$A/$T" ] && { echo "$T: $A/$T exists without a complete top 5 (a failed member, or a failed or killed run): move it aside to rerun"; continue; }
  t=${TPL:-$([ -d "$D/templates_user" ] && echo user || echo mmseqs)}
  TD=$([ "$t" = none ] && echo "" || echo "$D/templates_$t")
  [ -z "$TD" ] || [ -d "$TD" ] || { echo "$T: no templates_$t (staged template-free or the search failed): runs template-free"; TD=""; }
  bsub -q "$Q" -gpu "num=1" -n 8 -W 12:00 ${NUCLEO_LSF_PROJECT:+-P "$NUCLEO_LSF_PROJECT"} \
    -J "bl_${ARM}_$T" -o "$A/logs/$T.%J.out" \
    env BLIND_REPO="$REPO" bash "$JOB" "$D" "$A/$T" "$SPECP" "$SEEDS" "$MAXPER" "$RELAX" "$TD"
done
