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

# The GPU job of predict.sh: one target, one arm. Args: INPUT_DIR OUT_DIR SPEC SEEDS MAX_PER_CKPT POSTPROCESS TEMPLATE_DIR
# (an empty TEMPLATE_DIR runs template-free: every chain gets a header-only CSV, so fleet_predict.py turns templates off).
set -eu
D=$1; OUT=$2; SPEC=$3; SEEDS=$4; MAXPER=$5; RELAX=$6; TD=$7
REPO=${BLIND_REPO:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$REPO"   # predict.sh runs a frozen copy and passes the repo
source tutorial/launchers/nucleo_env.sh   # the env for this GPU; the NUCLEO_* variables come from the submitting shell
export PYTHONPATH=$REPO
if [ -z "$TD" ]; then
  TD=$OUT/_blank_templates; mkdir -p "$TD"
  python3 - "$D/input.json" "$TD" <<'PY'
import json, sys
sys.path.insert(0, "scripts/rna_predict_select")
from preflight_input import physical_chains
for letter, kind, seq, _ in physical_chains(json.load(open(sys.argv[1]))):
    if kind == "rna":
        open(f"{sys.argv[2]}/{letter}.templates.csv", "w").write("ID,resname,resid,x_1,y_1,z_1\n")
PY
fi
mkdir -p "$OUT"; TPL=(--tpl-dir "$TD")
# a supplied template CIF (conditioning.json with template_cif) is merged into this arm's input; MMseqs2's
# conditioning.json is not: the CSVs go through --tpl-dir and each fleet member sets its own template gate
IN=$(python3 blind_eval/stage.py arm-input "$D/input.json" "$TD" "$OUT/_input.json")
[ "$IN" = "$D/input.json" ] || TPL=()
# a protein chain staged without an MSA runs without one (flagged in the set's notes)
NOPROT=$(python3 -c "import json,sys; e=[x['proteinChain'] for x in json.load(open(sys.argv[1]))[0]['sequences'] if 'proteinChain' in x]; print(int(any(not (p.get('unpairedMsaPath') or p.get('unpairedMsa') or p.get('pairedMsaPath')) for p in e)))" "$IN")
export INPUT_MSA_DIR=$D/msa INPUT_TEMPLATES_DIR=$TD OUTPUT_DIR=$OUT
python scripts/rna_predict_select/preflight_input.py "$IN" --msa-dir "$INPUT_MSA_DIR" "${TPL[@]}"
python fleet_predict.py --fleet_spec "$SPEC" --input_json "$IN" --seeds "$SEEDS" --n_sample 5 \
  --top_n 5 --max_per_ckpt "$MAXPER" --rank_by plddt --postprocess "$RELAX" $([ "$NOPROT" = 1 ] && echo --allow_missing_protein_msa True)
