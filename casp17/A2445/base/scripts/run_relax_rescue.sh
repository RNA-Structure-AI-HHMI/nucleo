#!/bin/bash
# RESTRAINED rescue for BASE models that fail OST in BOTH unrestrained variants. Unrestrained
# minimization relieved their clashes by over-stretching bonds (model_34: 2 bad bonds -> 33) or
# no-opped (model_12). k_rest holds the non-clashing heavy atoms and frees only the clashing ones
# (skill: M1435 BASE rank_02 went 56.5 -> 0.64 clashscore this way).
set -e
: site_modules cuda/12.8; : site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
WORK="$NUCLEO_REPO"; cd "$WORK"; export PYTHONPATH="$PYTHONPATH:$WORK"
PROJ="$WORK/projects/CAMPAIGN"; ENS="$PROJ/ensemble_base_rescue"
K="${K:-100}"; ITER="${ITER:-200}"
python3 "$PROJ/scripts/run_openmm_variant.py" --input-dir "$ENS/rna_only_inputs" \
  --input-glob 'model_*.pdb' --out-dir "$ENS/openmm" --variant openmm_only --model-family v1 \
  --openmm-iter "$ITER" --openmm-k "$K"
python3 - <<'PY'
import os, glob, sys
sys.path.insert(0,os.path.expanduser("$NUCLEO_REPO/projects/CAMPAIGN/scripts"))
from relax_ensemble import restore_bfactors_only
ENS=os.path.expanduser("$NUCLEO_REPO/projects/CAMPAIGN/ensemble_base_rescue")
os.makedirs(f"{ENS}/final",exist_ok=True)
for f in sorted(glob.glob(f"{ENS}/openmm/model_*.openmm.pdb")):
    nn=os.path.basename(f).replace(".openmm.pdb","")
    restore_bfactors_only(f, f"{ENS}/rna_only_inputs/{nn}.pdb", f"{ENS}/final/{nn}.pdb")
    print("restored", nn)
PY
python3 "$PROJ/scripts/reinject_5p_phosphate.py" --ens-dir "$ENS"
source $PHENIX_HOME/phenix_env.sh
bash "$PROJ/scripts/qc_ensemble_phenix.sh" "$ENS/final"
mamba activate nucleo_ost
ost "$PROJ/scripts/qc_ensemble_ost.py" "$ENS/final"
echo "DONE rescue K=$K ITER=$ITER $(date)"
