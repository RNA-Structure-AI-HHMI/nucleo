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

# Run rMSA for one RNA sequence on LSF; the output <NAME>.afa lands in $NUCLEO_RMSA_CACHE.
# The job line is `$NUCLEO_RMSA_JOB <fasta> <cpus>` (cpus 16, or 32 above 1000 nt), as for the training-set RNA
# MSAs. The script upper-cases the query and maps T -> U and every non-ACGU residue -> N, as those MSAs did.
# Exits 0 without submitting when the cache already holds a finished MSA for NAME or a job rmsa_NAME is in
# flight; refuses when the cache's NAME.fasta holds another sequence.
# Stage the result with: python scripts/msa/stage_msa.py --name NAME --seq SEQ --out <dir>/A.a3m
#
# Usage: scripts/msa/rmsa_one.sh [--dry-run] [--wait] [--cpus N] [--wall H:MM] NAME SEQUENCE_OR_FASTA
#   NAME     letters, digits, '_' or '-' (rMSA cuts the output name at the first '.')
#   --wait   submit with bsub -K (block until the job ends)
# Needs NUCLEO_RMSA_CACHE, NUCLEO_RMSA_JOB, NUCLEO_CPU_QUEUE; NUCLEO_LSF_PROJECT is used when set.
set -euo pipefail

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-2}"; }
DRY=0; WAIT=0; CPUS=""; WALL="48:00"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --wait) WAIT=1; shift ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --wall) WALL="$2"; shift 2 ;;
    -h|--help) usage 0 ;;
    --*) echo "unknown option $1" >&2; usage ;;
    *) break ;;
  esac
done
[ $# -eq 2 ] || usage
NAME="$1"; SRC="$2"
[[ "$NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "NAME must match [A-Za-z0-9_-]+: $NAME" >&2; exit 2; }
for v in NUCLEO_RMSA_CACHE NUCLEO_RMSA_JOB NUCLEO_CPU_QUEUE; do
  [ -n "${!v:-}" ] || { echo "$v is not set: load the site config (set -a; . ./site.<site>.env; set +a)" >&2; exit 2; }
done
[ -x "$NUCLEO_RMSA_JOB" ] || { echo "NUCLEO_RMSA_JOB is not an executable file: $NUCLEO_RMSA_JOB" >&2; exit 2; }

if [ -f "$SRC" ]; then
  RAW=$(awk '/^>/{n++; next} n==1' "$SRC" | tr -d ' \t\r\n')
else
  RAW="$SRC"
fi
SEQ=$(printf '%s' "$RAW" | tr 'a-z' 'A-Z' | tr 'T' 'U' | sed 's/[^ACGU]/N/g')
[ -n "$SEQ" ] || { echo "empty sequence" >&2; exit 2; }
LEN=${#SEQ}
[ -n "$CPUS" ] || { if [ "$LEN" -gt 1000 ]; then CPUS=32; else CPUS=16; fi; }

C="$NUCLEO_RMSA_CACHE"; LOG="$C/logs"; FA="$C/$NAME.fasta"; JOB="rmsa_$NAME"
if [ -f "$FA" ] && [ "$(awk 'NR==2' "$FA")" != "$SEQ" ]; then
  echo "$FA exists with a different sequence: pick another NAME" >&2; exit 1
fi
if [ -s "$C/$NAME.MSA.fasta" ] || { [ -s "$C/$NAME.afa" ] && grep -q "Successfully completed." "$LOG/$JOB.out" 2>/dev/null; }; then
  echo "cached: $C/$NAME.afa (or .MSA.fasta); not submitting"; exit 0
fi
if bjobs -noheader -o "job_name" 2>/dev/null | grep -qx "$JOB"; then
  echo "$JOB is pending or running; not submitting"; exit 0
fi

CMD=(bsub)
[ -n "${NUCLEO_LSF_PROJECT:-}" ] && CMD+=(-P "$NUCLEO_LSF_PROJECT")
[ "$WAIT" -eq 1 ] && CMD+=(-K)
CMD+=(-q "$NUCLEO_CPU_QUEUE" -n "$CPUS" -R "span[hosts=1]" -W "$WALL" -J "$JOB"
      -o "$LOG/$JOB.out" -e "$LOG/$JOB.err" "$NUCLEO_RMSA_JOB $FA $CPUS")
if [ "$DRY" -eq 1 ]; then
  echo "# would write $FA ($LEN nt) and run from $C:"
  printf '%q ' "${CMD[@]}"; echo
  exit 0
fi
mkdir -p "$LOG"
printf '>%s\n%s\n' "$NAME" "$SEQ" > "$FA"
cd "$C"
"${CMD[@]}" < /dev/null
if [ "$WAIT" -eq 1 ]; then
  [ -s "$C/$NAME.afa" ] || { echo "job ended without $C/$NAME.afa; see $LOG/$JOB.out" >&2; exit 1; }
  echo "done: $C/$NAME.afa"
fi
