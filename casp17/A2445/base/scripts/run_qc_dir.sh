#!/bin/bash
# Phenix + OST on an arbitrary <dir>/final (tables land in <dir>/). QCDIR is relative to the project.
set -e
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"; ENS="$PROJ/${QCDIR:?set QCDIR}"
source $PHENIX_HOME/phenix_env.sh
bash "$PROJ/scripts/qc_ensemble_phenix.sh" "$ENS/final"
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo_ost
ost "$PROJ/scripts/qc_ensemble_ost.py" "$ENS/final"
echo "DONE QC $QCDIR $(date)"
