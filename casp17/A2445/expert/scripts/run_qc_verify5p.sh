#!/bin/bash
# QC the SHIPPED (fixed-phosphate) 820/859 coordinates, MODEL-stripped so Phenix can parse them.
set -e
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"; ENS="$PROJ/verify5p"
source $PHENIX_HOME/phenix_env.sh
bash "$PROJ/scripts/qc_ensemble_phenix.sh" "$ENS/final"
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo_ost
ost "$PROJ/scripts/qc_ensemble_ost.py" "$ENS/final"
echo "DONE verify5p QC $(date)"
