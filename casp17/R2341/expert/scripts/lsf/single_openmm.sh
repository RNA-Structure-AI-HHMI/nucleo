#!/bin/bash
# OpenMM-relax the 4 locked 5-SL picks (basins 87/53/69/39), then re-inject 5'-PO3
# + pLDDT B-factors. amber14-all unrestrained min, iter=100 (v1 default, 186 nt). CPU.
set -euo pipefail
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo
PRIOR=$NUCLEO_REPO/projects/CAMPAIGN
EXP=$NUCLEO_REPO/projects/CAMPAIGN
cd $NUCLEO_REPO
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

STAGE=$EXP/openmm/inputs; RAW=$EXP/openmm/raw_openmm; FULL=$EXP/openmm/full
mkdir -p "$STAGE" "$RAW" "$FULL"

P1="$PRIOR/fleet_outputs_0424_msa_both/R2341/A1_complex_no_tpl_msaon/R2341/seed_101/predictions/R2341_seed_101_sample_0.pdb"
P2="$PRIOR/fleet_outputs_0424_msa_both/R2341/A3_rnaonly_no_tpl_wildcard_msaon/R2341/seed_101/predictions/R2341_seed_101_sample_1.pdb"
P3="$PRIOR/fleet_outputs_0424_msa_both/R2341/A3_rnaonly_no_tpl_wildcard_msaoff/R2341/seed_101/predictions/R2341_seed_101_sample_0.pdb"
P4="$PRIOR/output_4fresh_tpl/A4_rnaonly_tpl_msaon/R2341/seed_303/predictions/R2341_seed_303_sample_0.pdb"
i=1; for P in "$P1" "$P2" "$P3" "$P4"; do
  [ -e "$P" ] || { echo "MISSING: $P"; exit 2; }
  grep -v "^HETATM" "$P" > "$STAGE/slot_${i}_pdb.pdb"; i=$((i+1))
done

python3 "$PRIOR/scripts/run_openmm_variant.py" \
  --input-dir "$STAGE" --input-glob 'slot_*_pdb.pdb' \
  --out-dir "$RAW" --variant openmm_only --model-family v1

for s in 1 2 3 4; do
  python3 "$PRIOR/scripts/restore_pdb_atoms_and_bfactors.py" \
    --refined  "$RAW/slot_${s}_pdb.openmm.pdb" \
    --original "$STAGE/slot_${s}_pdb.pdb" \
    --out      "$FULL/slot_${s}_pdb.openmm.full.pdb" && echo "slot ${s}: $FULL/slot_${s}_pdb.openmm.full.pdb"
done
echo "DONE $(date)"
