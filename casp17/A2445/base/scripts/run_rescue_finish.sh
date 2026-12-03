#!/bin/bash
# Finish the restrained rescue: (a) reinject 5'-P + QC the two models that succeeded (12, 34);
# (b) sweep k for model_05, whose k=100 restrained relax died with "Particle coordinate is NaN"
#     (skill: sweep k when the restrained relax NaNs; k=1000/10000 have worked elsewhere).
set -e
: site_modules cuda/12.8; : site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
WORK="$NUCLEO_REPO"; cd "$WORK"; export PYTHONPATH="$PYTHONPATH:$WORK"
PROJ="$WORK/projects/CAMPAIGN"; ENS="$PROJ/ensemble_base_rescue"

python3 "$PROJ/scripts/reinject_5p_phosphate.py" --ens-dir "$ENS"

for K in 1000 10000; do
  D="$ENS/k$K"; mkdir -p "$D/rna_only_inputs"
  cp "$ENS/rna_only_inputs/model_05.pdb" "$D/rna_only_inputs/"
  python3 "$PROJ/scripts/run_openmm_variant.py" --input-dir "$D/rna_only_inputs" \
    --input-glob 'model_*.pdb' --out-dir "$D/openmm" --variant openmm_only --model-family v1 \
    --openmm-iter 200 --openmm-k "$K" || echo "  k=$K FAILED for model_05"
  ls -l "$D/openmm"/*.openmm.pdb 2>/dev/null || echo "  k=$K produced no output"
done

source $PHENIX_HOME/phenix_env.sh
bash "$PROJ/scripts/qc_ensemble_phenix.sh" "$ENS/final"
mamba activate nucleo_ost
ost "$PROJ/scripts/qc_ensemble_ost.py" "$ENS/final"
echo "DONE rescue-finish $(date)"
