#!/bin/bash
#BSUB -n 8
#BSUB -W 3:00
# Relax the top capped ITT models across the escalation ladder, restrained and unrestrained.
# The question is NOT whether relax smooths the A11/U12 twist (it will not -- that is a rotamer
# basin, and 7Q6L shares it). It is whether the G16 CAP and the 24/24 Hoogsteen ring survive
# minimisation, given relax previously inflated the 3'-outer tetrad 42.6 -> 49.0 A^2.
#   --k 0      unrestrained (what the shipped bundle used)
#   --k 10000  positional restraints on every heavy atom EXCEPT those the worker flags as
#              clashing -- i.e. hold what is already good, free only what is wonky
set -euo pipefail
: site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
WORK=$NUCLEO_REPO; PROJ="$WORK/projects/CAMPAIGN"
cd "$WORK"; export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export NUCLEO_DATA_ROOT
W=runner/_postprocess_openmm_worker.py
IN="$PROJ/itt/relax_in"; OUT="$PROJ/itt/relax_out"; mkdir -p "$OUT"
for f in "$IN"/*.pdb; do
  b=$(basename "$f" .pdb)
  for it in 20 100 500; do
    for k in 0 10000; do
      python3 "$W" --input "$f" --output "$OUT/${b}.k${k}.i${it}.pdb" --k $k --iter $it >/dev/null 2>&1 \
        && echo "ok   $b k=$k iter=$it" || echo "FAIL $b k=$k iter=$it"
    done
  done
done
echo "RELAX DONE $(date)  outputs=$(ls "$OUT" | wc -l)"
