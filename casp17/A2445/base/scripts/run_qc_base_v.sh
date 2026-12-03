#!/bin/bash
# BASE arm Stage 6b QC: Phenix clashscore on the relaxed models AND on the raw picks (so the
# per-model raw-vs-relaxed arbitration is measured, not assumed), then OST stereochemistry.
set -e
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
ENS="$PROJ/${ENSDIR:-ensemble_base}"

source $PHENIX_HOME/phenix_env.sh
echo "=== Phenix clashscore: RELAXED ==="
bash "$PROJ/scripts/qc_ensemble_phenix.sh" "$ENS/final"
echo "=== Phenix clashscore: RAW (pre-relax) ==="
OUT="$ENS/phenix_qc_raw.tsv" bash "$PROJ/scripts/qc_ensemble_phenix.sh" "$ENS/rna_only_inputs"

eval "$(mamba shell hook --shell bash)"
mamba activate nucleo_ost
echo "=== OST stereochemistry: RELAXED ==="
ost "$PROJ/scripts/qc_ensemble_ost.py" "$ENS/final"
echo "DONE QC $(date)"
