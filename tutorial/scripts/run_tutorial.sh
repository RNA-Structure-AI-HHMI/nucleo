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

# End-to-end tutorial runner: predict one example input with Nucleo post-CASP and keep the top 5 by pLDDT.
#
# Usage:
#   bash tutorial/scripts/run_tutorial.sh <archetype_dir> <variant> [N_sample] [seeds]
#
# Example:
#   bash tutorial/scripts/run_tutorial.sh 01_monomer_9OBM msa_on_tpl_off
#   bash tutorial/scripts/run_tutorial.sh 04_dimer_9G4Q msa_on_tpl_off 5 "101,102"
#
# Writes CIFs/PDBs/summary_confidence JSONs to
#   tutorial/outputs/<archetype>/<variant>/
# plus a top_5_by_plddt/ dir with symlinks + manifest.tsv.
#
# Exit status: predict_rna.py's when it fails (2 when the CCD is not installed, docs/install.md section 4), 1 when it
# wrote no structure (the errors are in <dump_dir>/ERR/), else 0.
#
# CKPT_DIR / CKPT_NAME pick another checkpoint (default: release_data/checkpoints / nucleo_post_casp). A release file
# brings its own config; the Protenix base (protenix_base_*) runs with the legacy v1 profile.

set -eu

if [ $# -lt 2 ]; then
    echo "Usage: $0 <archetype_dir> <variant> [N_sample] [seeds]" >&2
    echo "  archetype_dir : one of 01_monomer_9OBM, 02_protein_complex_9RVP," >&2
    echo "                  03_ligand_9HRO, 04_dimer_9G4Q, 05_templates_9M6C" >&2
    echo "  variant       : one of msa_{off,on}_tpl_{off,on}" >&2
    exit 2
fi

ARCHETYPE="$1"
VARIANT="$2"
N_SAMPLE="${3:-5}"
SEEDS="${4:-101}"

REPO="${NUCLEO_REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
INPUT_JSON="$REPO/tutorial/examples/$ARCHETYPE/input_${VARIANT}.json"
DUMP_DIR="$REPO/tutorial/outputs/$ARCHETYPE/$VARIANT"

if [ ! -f "$INPUT_JSON" ]; then
    echo "[fatal] missing $INPUT_JSON" >&2
    exit 2
fi

CKPT_DIR="${CKPT_DIR:-$REPO/release_data/checkpoints}"
CKPT_NAME="${CKPT_NAME:-nucleo_post_casp}"

mkdir -p "$DUMP_DIR"

echo "[tutorial] input   : $INPUT_JSON"
echo "[tutorial] dump_dir: $DUMP_DIR"
echo "[tutorial] ckpt    : $CKPT_DIR/$CKPT_NAME"
echo "[tutorial] seeds   : $SEEDS  N_sample: $N_SAMPLE"

# The env that matches the GPU: nucleo, or nucleo_bw on B300 / RTX PRO 6000 (docs/install.md)
set +eu; source "$REPO/tutorial/launchers/nucleo_env.sh" 2>/dev/null; set -eu
case "${CONDA_DEFAULT_ENV:-}" in
  nucleo|nucleo_bw) ;;
  *) echo "[tutorial] WARNING: the nucleo env is not active (CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-unset}); running with $(command -v python3 || echo 'no python3')" >&2;;
esac

export PYTHONPATH="${PYTHONPATH:-}:$REPO"

# Memory settings (docs/troubleshooting.md, section 2)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_FORCE_TORCH_TRIMUL_N=4096
export NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1

# Torch triangle kernels on a host without CUDA (the cuEquivariance kernels need a GPU).
KERNEL_OPTS=()
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    KERNEL_OPTS=(--triangle_attention torch --triangle_multiplicative torch)
fi

# The Protenix base has no checkpoint config: run it with the legacy v1 settings and no contact or chemical mapping
# channels (the repo defaults would add a contact map module it has no weights for). A release file brings its own.
CKPT_OPTS=()
case "$CKPT_NAME" in
    protenix_base_*) CKPT_OPTS=(--ckpt_config "$REPO/configs/ckpt_profiles/protenix_v1.yaml"
                                --data.template.enable_contact False --data.template.enable_2D False
                                --data.template.enable_1D False);;
esac

# The example JSONs hold repo-relative MSA / template paths.
cd "$REPO"
# predict_rna.py exits 0 when a target fails (the error goes to ERR/<name>.txt): this marker tells which structures
# this run wrote.
START_MARK="$DUMP_DIR/.run_tutorial_start"
touch "$START_MARK"
set +e
python "$REPO/runner/predict_rna.py" \
    --input_json_path "$INPUT_JSON" \
    --dump_dir "$DUMP_DIR" \
    --load_checkpoint_dir "$CKPT_DIR" \
    --model_name "$CKPT_NAME" \
    ${CKPT_OPTS[@]+"${CKPT_OPTS[@]}"} \
    ${KERNEL_OPTS[@]+"${KERNEL_OPTS[@]}"} \
    --seeds "$SEEDS" \
    --sample_diffusion.N_sample "$N_SAMPLE" \
    --allow_missing_protein_msa True \
    --use_wandb False \
    --num_workers 0 \
    --ranking.top_n 5 \
    --ranking.rank_by plddt \
    --ranking.random_seed 101
rc=$?
set -e

if [ "$rc" -ne 0 ]; then
    rm -f "$START_MARK"
    echo "[tutorial] FAILED: predict_rna.py exited with status $rc (its message is above)" >&2
    exit "$rc"
fi
N_NEW=$(find "$DUMP_DIR" -path '*/predictions/*.cif' -newer "$START_MARK" 2>/dev/null | wc -l)
if [ "$N_NEW" -eq 0 ]; then
    echo "[tutorial] FAILED: predict_rna.py wrote no structure. Errors of this run:" >&2
    find "$DUMP_DIR/ERR" -name '*.txt' -newer "$START_MARK" 2>/dev/null | while read -r f; do
        echo "--- $f" >&2; tail -n 5 "$f" >&2
    done
    rm -f "$START_MARK"
    echo "[tutorial] See tutorial/04_troubleshooting.md and docs/troubleshooting.md." >&2
    exit 1
fi
rm -f "$START_MARK"

echo
echo "[tutorial] done: $N_NEW structures written. Outputs:"
ls -la "$DUMP_DIR" 2>/dev/null || true
