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

# Fetch the evaluation inputs of the 32 public targets (the data/ folder of the nucleo-eval dataset repository on
# Hugging Face) and check them against this checkout's release_data/eval_inputs.SHA256SUMS. The destination becomes
# $NUCLEO_DATA_ROOT, or is merged into an existing one (docs/data.md).
#
# Usage, from any directory:
#   bash scripts/fetch_eval_data.sh [--dest DIR] [--source DIR] [--download-dir DIR] [--no-verify]
#
#   --dest DIR     where the inputs go (default: $NUCLEO_DATA_ROOT; one of the two is required)
#   (no --source)  download from the nucleo-eval dataset repository on Hugging Face: NUCLEO_HF_EVAL_REPO (default
#                  the owner of the model repository in scripts/fetch_weights.sh, /nucleo-eval),
#                  NUCLEO_HF_EVAL_REVISION (default NUCLEO_HF_REVISION), NUCLEO_HF_ENDPOINT
#   --source DIR   copy from a local folder with the same layout (a mirror of the dataset's data/ folder)
#   --download-dir DIR
#                  where downloads go before they are checked (default: DEST/.download); an interrupted download
#                  resumes from here, and each checked file is moved into place
#   --no-verify    skip the digest check
#
# Every file is checked before anything is placed; a file already in DEST is replaced.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# The owner, revision and server come from scripts/fetch_weights.sh, the one place that names them.
eval "$(grep -E '^HF_(REPO|REVISION|ENDPOINT)=' "$REPO/scripts/fetch_weights.sh")"
HF_EVAL_REPO=${NUCLEO_HF_EVAL_REPO:-${HF_REPO%/*}/nucleo-eval}
HF_EVAL_REVISION=${NUCLEO_HF_EVAL_REVISION:-$HF_REVISION}
SUMS=${NUCLEO_EVAL_SUMS:-$REPO/release_data/eval_inputs.SHA256SUMS}  # tests may point it elsewhere

dest=${NUCLEO_DATA_ROOT:-}
src=
dl=
verify=1
need() { [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "$1 needs a value" >&2; exit 2; }; }
while [ $# -gt 0 ]; do
  case $1 in
    --dest) need "$@"; dest=$2; shift 2;;
    --source) need "$@"; src=$2; shift 2;;
    --download-dir) need "$@"; dl=$2; shift 2;;
    --no-verify) verify=0; shift;;
    -h|--help) sed -n '17,34p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done
[ -n "$dest" ] || { echo "no destination: pass --dest DIR or set NUCLEO_DATA_ROOT" >&2; exit 2; }
[ -f "$SUMS" ] || { echo "no $SUMS" >&2; exit 1; }
mkdir -p "$dest"
dest=$(cd "$dest" && pwd)
mapfile -t FILES < <(awk '$1 !~ /^#/ && NF == 2 {print $2}' "$SUMS")

digest() { awk -v f="$1" '$1 !~ /^#/ && $2 == f {print $1}' "$SUMS"; }
sha() { sha256sum "$1" | awk '{print $1}'; }

if [ -z "$src" ]; then
  dl=${dl:-$dest/.download}
  mkdir -p "$dl"
  dl=$(cd "$dl" && pwd)
  echo "fetching ${#FILES[@]} files from $HF_ENDPOINT/datasets/$HF_EVAL_REPO (revision $HF_EVAL_REVISION) into $dl"
  for f in "${FILES[@]}"; do
    out=$dl/$f
    if [ -s "$out" ] && [ "$(sha "$out")" = "$(digest "$f")" ]; then continue; fi
    mkdir -p "$(dirname "$out")"
    curl -L --fail --silent --show-error -C - -o "$out" "$HF_ENDPOINT/datasets/$HF_EVAL_REPO/resolve/$HF_EVAL_REVISION/data/$f" \
      || { echo "download failed: data/$f (rerun to resume)" >&2; exit 1; }
  done
  src=$dl
  mode=move
else
  [ -d "$src" ] || { echo "source folder not found: $src" >&2; exit 2; }
  src=$(cd "$src" && pwd)
  mode=copy
fi

missing=0
for f in "${FILES[@]}"; do [ -e "$src/$f" ] || { echo "missing in $src: $f" >&2; missing=1; }; done
[ "$missing" = 0 ] || { echo "some files are missing (above); nothing placed" >&2; exit 1; }
if [ "$verify" = 1 ]; then
  bad=0
  for f in "${FILES[@]}"; do
    [ "$(sha "$src/$f")" = "$(digest "$f")" ] || { echo "FAILED $f" >&2; bad=1; }
  done
  [ "$bad" = 0 ] || { echo "digest check failed (above); nothing placed (--no-verify skips the check)" >&2; exit 1; }
  echo "all ${#FILES[@]} files match $(basename "$SUMS")"
else
  echo "digest check skipped (--no-verify)"
fi

for f in "${FILES[@]}"; do
  mkdir -p "$(dirname "$dest/$f")"
  if [ "$mode" = move ]; then mv -f "$src/$f" "$dest/$f"; else cp -p "$src/$f" "$dest/$f"; fi
done
[ "$mode" != move ] || find "$dl" -depth -type d -empty -delete 2>/dev/null || true
echo "placed ${#FILES[@]} files under $dest (use it as NUCLEO_DATA_ROOT)"
