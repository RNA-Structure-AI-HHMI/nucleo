#!/bin/bash
# OpenMM-relax the slot-5 4-SL pick (msa-off seed_101 sample_0, dominant 4-SL basin).
set -euo pipefail
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
PRIOR=$NUCLEO_REPO/projects/CAMPAIGN
EXP=$NUCLEO_REPO/projects/CAMPAIGN
cd $NUCLEO_REPO; export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
STAGE=$EXP/openmm/inputs; RAW=$EXP/openmm/raw_openmm; FULL=$EXP/openmm/full
mkdir -p "$STAGE" "$RAW" "$FULL"
SRC=$EXP/slot5_outputs/msaoff/R2341/seed_101/predictions/R2341_seed_101_sample_0.pdb
[ -e "$SRC" ] || { echo "MISSING $SRC"; exit 2; }
grep -v "^HETATM" "$SRC" > "$STAGE/slot_5_pdb.pdb"
python3 "$PRIOR/scripts/run_openmm_variant.py" --input-dir "$STAGE" --input-glob 'slot_5_pdb.pdb' \
  --out-dir "$RAW" --variant openmm_only --model-family v1
python3 "$PRIOR/scripts/restore_pdb_atoms_and_bfactors.py" --refined "$RAW/slot_5_pdb.openmm.pdb" \
  --original "$STAGE/slot_5_pdb.pdb" --out "$FULL/slot_5_pdb.openmm.full.pdb" && echo "slot 5: $FULL/slot_5_pdb.openmm.full.pdb"
echo "DONE"
