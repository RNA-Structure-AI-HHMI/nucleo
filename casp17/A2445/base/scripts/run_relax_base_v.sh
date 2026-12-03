#!/bin/bash
# BASE arm (DASLAB_HHMI_BASE) Stage 6: OpenMM relax + pLDDT B-factor restore + 5'-phosphate
# re-injection for the 50 frozen-policy picks in ensemble_base/selected.tsv.
# ITER=2000 (not the v1 default of 100): A2445 is 456 nt and half the BASE picks come from the
# lower-confidence rnaonly checkpoint — the regime where iter=100 can leave/raise clashes
# (openmm_iter_large_lowconf_rna_20260727).
set -e
: site_modules cuda/12.8
: site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo

WORK_DIR="$NUCLEO_REPO"
cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
PROJ="$WORK_DIR/projects/CAMPAIGN"
ENS="$PROJ/${ENSDIR:-ensemble_base}"
ITER="${ITER:-2000}"

{ echo "HEAD $(git rev-parse HEAD)"; echo "branch $(git rev-parse --abbrev-ref HEAD)";
  echo "date $(date)"; echo "ITER $ITER"; echo "--- git diff --stat ---"; git diff --stat; } \
  > "$ENS/relax.gitstate.txt" 2>/dev/null || true

echo "Job:$LSB_JOBID Host:$(hostname) ITER=$ITER"
python3 "$PROJ/scripts/relax_ensemble.py" --ens-dir "$ENS" --iter "$ITER"
python3 "$PROJ/scripts/reinject_5p_phosphate.py" --ens-dir "$ENS"
echo "DONE relax+reinject $(date)"
