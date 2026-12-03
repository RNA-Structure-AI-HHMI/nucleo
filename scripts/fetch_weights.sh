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

# Fetch the Nucleo release weights into release_data/checkpoints/ and check them against SHA256SUMS.
#
# Usage, from any directory:
#   bash scripts/fetch_weights.sh [--source DIR] [--copy] [--dest DIR] [--download-dir DIR] [--no-verify] [--no-kernel]
#
#   (no --source)  download the files from the Nucleo model repository on Hugging Face (NUCLEO_HF_* below)
#   --source DIR   take the files from a local folder in the layout below (or set NUCLEO_WEIGHTS_SOURCE): a mirror,
#                  a container mount
#   --copy         with --source: copy the files (default: symbolic links to the source; a container that mounts only
#                  the weights root needs --copy)
#   --dest DIR     weights root (default: release_data/checkpoints of this checkout)
#   --download-dir DIR
#                  where downloads go before they are checked (default: DEST/.download); an interrupted download
#                  resumes from here, and each checked file is moved into place
#   --no-verify    skip the SHA256SUMS check
#   --no-kernel    do not fetch or place the prebuilt layer-norm kernel
#
#   NUCLEO_HF_REPO      the model repository (default below)
#   NUCLEO_HF_REVISION  a branch, tag or commit of it (default below)
#   NUCLEO_HF_ENDPOINT  the Hugging Face server (default https://huggingface.co)
#
# Files, relative to the weights root (model cards and configs beside them are in git):
#   nucleo_post_casp.pt                    Nucleo post-CASP
#   casp_fleet/PDB-1.pt ... Distilled-3.pt  the Nucleo CASP fleet
#   specialists/contact.pt                 the contact specialist
#   specialists/atom_template_contacts.pt  the atom template and contacts specialist
#   kernels/torch2.7.1_cu128/fast_layer_norm_cuda_v2.so
#                                          the prebuilt fused layer-norm kernel (torch 2.7.1, CUDA 12.8; sm_80, sm_90),
#                                          placed in nucleo/model/layer_norm/ of this checkout (docs/install.md,
#                                          section 5); skipped with a note when it is not available
# Every file is checked against this checkout's release_data/checkpoints/SHA256SUMS before anything is placed, and a
# copy is checked again before it replaces a file. The Protenix v1.0.0 base (protenix_base_20250630_v1.0.0.pt, used by
# the tutorial's base-model example and as the training start) is not part of the Nucleo release: get it from upstream
# Protenix (docs/install.md, section 3). When it sits in the source folder or the weights root, the script checks it
# against its SHA256SUMS line too.
set -euo pipefail

HF_REPO=${NUCLEO_HF_REPO:-RNA-Structure-AI-HHMI/nucleo}
HF_REVISION=${NUCLEO_HF_REVISION:-v1.0.1}  # the release tag of the weights and the evaluation inputs
HF_ENDPOINT=${NUCLEO_HF_ENDPOINT:-https://huggingface.co}
BASE_URL=https://protenix.tos-cn-beijing.volces.com/checkpoint/protenix_base_20250630_v1.0.0.pt

FILES=(
  nucleo_post_casp.pt
  casp_fleet/PDB-1.pt
  casp_fleet/PDB-2.pt
  casp_fleet/Distilled-1.pt
  casp_fleet/Distilled-2.pt
  casp_fleet/Distilled-3.pt
  specialists/contact.pt
  specialists/atom_template_contacts.pt
)
BASE=protenix_base_20250630_v1.0.0.pt
KERNEL=kernels/torch2.7.1_cu128/fast_layer_norm_cuda_v2.so
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SUMS=$REPO/release_data/checkpoints/SHA256SUMS
# Tests only: a different file list (space-separated paths), digest file and kernel destination.
[ -z "${NUCLEO_WEIGHTS_FILES:-}" ] || read -r -a FILES <<< "$NUCLEO_WEIGHTS_FILES"
SUMS=${NUCLEO_WEIGHTS_SUMS:-$SUMS}
KERNEL_DIR=${NUCLEO_WEIGHTS_KERNEL_DIR:-$REPO/nucleo/model/layer_norm}

src=${NUCLEO_WEIGHTS_SOURCE:-}
dest=$REPO/release_data/checkpoints
dl=
mode=link
verify=1
kernel=1
need() { [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "$1 needs a value" >&2; exit 2; }; }
while [ $# -gt 0 ]; do
  case $1 in
    --source) need "$@"; src=$2; shift 2;;
    --dest) need "$@"; dest=$2; shift 2;;
    --download-dir) need "$@"; dl=$2; shift 2;;
    --copy) mode=copy; shift;;
    --no-verify) verify=0; shift;;
    --no-kernel) kernel=0; shift;;
    -h|--help) sed -n '17,51p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done
mkdir -p "$dest"
dest=$(cd "$dest" && pwd)
[ "$verify" = 0 ] || [ -f "$SUMS" ] || { echo "no $SUMS" >&2; exit 1; }

digest() { awk -v f="$1" '$1 !~ /^#/ && $2 == f {print $1}' "$SUMS"; }
sha() { sha256sum "$1" | awk '{print $1}'; }

# Download into the download folder: a file that already matches its digest is kept, a partial one resumes.
fetch() {
  local f=$1 out=$dl/$1 want
  want=$(digest "$f")
  if [ -s "$out" ] && [ -n "$want" ] && [ "$(sha "$out")" = "$want" ]; then echo "have $f"; return 0; fi
  mkdir -p "$(dirname "$out")"
  echo "download $f"
  curl -L --fail --silent --show-error -C - -o "$out" "$HF_ENDPOINT/$HF_REPO/resolve/$HF_REVISION/$f"
}
if [ -z "$src" ]; then
  dl=${dl:-$dest/.download}
  mkdir -p "$dl"
  dl=$(cd "$dl" && pwd)
  echo "fetching from $HF_ENDPOINT/$HF_REPO (revision $HF_REVISION) into $dl"
  # The Hub counts a model download by a request for config.json; one request per run, never fatal.
  curl -L --fail --silent -o /dev/null "$HF_ENDPOINT/$HF_REPO/resolve/$HF_REVISION/config.json" || true
  for f in "${FILES[@]}"; do fetch "$f" || { echo "download failed: $f (rerun to resume)" >&2; exit 1; }; done
  if [ "$kernel" = 1 ] && ! fetch "$KERNEL"; then
    rm -f -- "$dl/$KERNEL"
    echo "note: $KERNEL could not be downloaded (the fused layer norm is built on first GPU use, or falls back to torch)"
  fi
  src=$dl
  mode=move
fi
[ -d "$src" ] || { echo "source folder not found: $src" >&2; exit 2; }
src=$(cd "$src" && pwd)

missing=0
for f in "${FILES[@]}"; do
  [ -e "$src/$f" ] || { echo "missing in $src: $f" >&2; missing=1; }
done
[ "$missing" = 0 ] || { echo "some release files are missing (above); nothing placed" >&2; exit 1; }

check() {
  local f=$1 p=$2 want got
  want=$(digest "$f")
  if ! [[ $want =~ ^[0-9a-f]{64}$ ]]; then echo "no digest recorded for $f in $SUMS" >&2; return 1; fi
  got=$(sha "$p")
  if [ "$got" = "$want" ]; then echo "OK $f"; else echo "FAILED $f: sha256 $got, expected $want" >&2; return 1; fi
}
if [ "$verify" = 1 ]; then
  bad=0
  for f in "${FILES[@]}"; do check "$f" "$src/$f" || bad=1; done
  if [ "$kernel" = 1 ] && [ -e "$src/$KERNEL" ]; then check "$KERNEL" "$src/$KERNEL" || bad=1; fi
  if [ -e "$src/$BASE" ]; then check "$BASE" "$src/$BASE" || bad=1; fi
  [ "$bad" = 0 ] || { echo "SHA256SUMS check failed (above); nothing placed (--no-verify skips the check)" >&2; exit 1; }
else
  echo "SHA256SUMS check skipped (--no-verify)"
fi

place() {
  local f=$1 s=$src/$1 p=${2:-$dest/$1}
  mkdir -p "$(dirname "$p")"
  if [ "$mode" = move ]; then
    mv -f "$s" "$p"
  elif [ "$mode" = copy ]; then
    cp -p "$s" "$p.partial"
    local want
    want=$(digest "$f")
    if [ "$verify" = 1 ] && [ -n "$want" ] && [ "$(sha "$p.partial")" != "$want" ]; then
      rm -f -- "$p.partial"
      echo "FAILED $f: the copy differs from SHA256SUMS" >&2
      exit 1
    fi
    mv -f "$p.partial" "$p"
  else
    ln -sfn "$s" "$p"
  fi
  echo "placed $p"
}
for f in "${FILES[@]}"; do place "$f"; done
if [ -e "$src/$BASE" ]; then
  place "$BASE"
elif [ -e "$dest/$BASE" ]; then
  if [ "$verify" = 1 ]; then check "$BASE" "$dest/$BASE" || exit 1; fi
else
  echo "note: $BASE is not here; get it from upstream Protenix ($BASE_URL) and put it in $dest"
fi
if [ "$kernel" = 0 ]; then
  echo "prebuilt layer-norm kernel not placed (--no-kernel)"
elif [ -e "$src/$KERNEL" ]; then
  place "$KERNEL" "$KERNEL_DIR/$(basename "$KERNEL")"
else
  echo "note: $KERNEL not available (the fused layer norm is built on first GPU use, or falls back to torch)"
fi
[ "$mode" != move ] || find "$dl" -depth -type d -empty -delete 2>/dev/null || true
if [ "$verify" = 1 ]; then echo "all ${#FILES[@]} release files match SHA256SUMS"; fi
