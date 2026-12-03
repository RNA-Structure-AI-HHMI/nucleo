#!/bin/bash
# OpenMM-relax the top-5 raw ranks for both R2341 bundles and re-inject 5'-PO3
# + pLDDT B-factors. After this, run lsf/run_phenix_top5.sh to score both raw
# and openmm versions for per-rank clashscore arbitration.
set -euo pipefail
: site_modules cuda/12.8
: site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo

PROJ=$NUCLEO_REPO/projects/CAMPAIGN
cd $NUCLEO_REPO
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

# Bundles: top-5 symlinks point at predict_rna PDBs (RNA-only monomer, no HETATM).
declare -A BUNDLES=(
  [base]="$PROJ/submissions/fleet0424/strategy_1_one_per_ckpt_plddt/R2341"
  [ai_hhmi_srv]="$PROJ/submissions/fleet0424_msa_both/strategy_S1cap_combined_plddt/R2341"
)

for slot in base ai_hhmi_srv; do
  bundle="${BUNDLES[$slot]}"
  echo "=== OpenMM relax: $slot ==="
  # Copy raw rank PDBs into a flat staging dir (strip HETATM defensively even though monomer has none).
  STAGE="$bundle/openmm/rna_only_inputs"
  RAW_OPENMM="$bundle/openmm/raw_openmm"
  FULL_OPENMM="$bundle/openmm"
  mkdir -p "$STAGE" "$RAW_OPENMM"
  for r in 01 02 03 04 05; do
    in_pdb="$bundle/rank_${r}_pdb.pdb"
    if [ ! -e "$in_pdb" ]; then
      echo "  rank $r missing: $in_pdb"; continue
    fi
    grep -v "^HETATM" "$(readlink -f "$in_pdb")" > "$STAGE/rank_${r}_pdb.pdb"
  done

  python3 "$PROJ/scripts/run_openmm_variant.py" \
    --input-dir "$STAGE" \
    --input-glob 'rank_*_pdb.pdb' \
    --out-dir   "$RAW_OPENMM" \
    --variant   openmm_only \
    --model-family v1

  # Re-inject 5'-PO3 (PDBFixer strips OP3/P/OP1/OP2 of res 1) and pLDDT.
  for r in 01 02 03 04 05; do
    refined="$RAW_OPENMM/rank_${r}_pdb.openmm.pdb"
    original="$STAGE/rank_${r}_pdb.pdb"
    out="$FULL_OPENMM/rank_${r}_pdb.openmm.full.pdb"
    if [ -e "$refined" ] && [ -e "$original" ]; then
      python3 "$PROJ/scripts/restore_pdb_atoms_and_bfactors.py" \
        --refined  "$refined" \
        --original "$original" \
        --out      "$out"
      echo "  rank ${r}: $out"
    else
      echo "  rank ${r}: skip (refined or original missing)"
    fi
  done
done

echo "DONE $(date)"
