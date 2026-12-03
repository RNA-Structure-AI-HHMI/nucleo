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

# ColabFold-format protein a3m for one protein chain (for proteinChain.unpairedMsaPath).
# The sequence is SENT TO THE PUBLIC ColabFold MSA server (api.colabfold.com) through
# scripts/msa/fetch_protein_msa_batch.py; the first row of the output is >query + the sequence.
# Needs network access and `requests` (env nucleo). Light; to run it on LSF:
#   bsub -q "$NUCLEO_CPU_QUEUE" -n 1 -W 2:00 -o protein_msa.log scripts/msa/protein_msa_one.sh SEQ out/A.a3m
#
# Usage: scripts/msa/protein_msa_one.sh [--mode env|all|nofilter] SEQUENCE_OR_FASTA OUT.a3m
#   SEQUENCE_OR_FASTA   one-letter protein sequence, or a FASTA file (first record)
set -euo pipefail

usage() { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-2}"; }
MODE=env
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    -h|--help) usage 0 ;;
    --*) echo "unknown option $1" >&2; usage ;;
    *) break ;;
  esac
done
[ $# -eq 2 ] || usage
SRC="$1"; OUT="$2"
if [ -f "$SRC" ]; then
  RAW=$(awk '/^>/{n++; next} n==1' "$SRC")
else
  RAW="$SRC"
fi
SEQ=$(printf '%s' "$RAW" | tr -d ' \t\r\n' | tr 'a-z' 'A-Z')
[[ "$SEQ" =~ ^[A-Z]+$ ]] || { echo "not a one-letter protein sequence: ${SEQ:0:40}" >&2; exit 2; }
[ -e "$OUT" ] && { echo "$OUT exists; not overwriting" >&2; exit 1; }

HERE=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/protein_msa_XXXXXX")
trap 'rm -rf "$TMP"' EXIT
printf '>query\n%s\n' "$SEQ" > "$TMP/query.fasta"
python "$HERE/fetch_protein_msa_batch.py" --in_dir "$TMP" --mode "$MODE"
[ -s "$TMP/query.a3m" ] || { echo "ColabFold fetch failed (no a3m written)" >&2; exit 1; }
[ "$(sed -n 1p "$TMP/query.a3m")" = ">query" ] && [ "$(sed -n 2p "$TMP/query.a3m")" = "$SEQ" ] \
  || { echo "first record of the a3m is not >query + the sequence" >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"
mv "$TMP/query.a3m" "$OUT"
echo "wrote $OUT: $(grep -c '^>' "$OUT") rows (incl. query), length ${#SEQ}"
