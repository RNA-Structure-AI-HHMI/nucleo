#!/bin/bash
# AS-BUILT base-stack steer of the 5 OpenMM-relaxed AHS ranks (reconstructed from
# openmm/ahs_stack/steer_all.log + PROVENANCE_ahs.md).
# Pulls each pegaptanib U14 uracil ring (RNA nt 67 / 204) onto its Cys137 SG via a
# CustomCentroidBondForce (scripts/restrained_stack_refine.py): k_stack=8000, free min
# (k_global=0 -> only the stack pull + amber14/gbn2 act). Works for ranks 1-4
# (base->SG ~4 A, clashscore <=0.3); rank 5's base is geometrically blocked and its
# steered output breaks (clashscore 55.8) -> rank 5 ships UN-STEERED.
# Then re-inject 5'-PO3 + pLDDT B-factors (restore_pdb_atoms_and_bfactors.py).
# Env: nucleo_openmm. Run interactively on a compute node (bsub -I -q interactive).
set -e
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
IN="$PROJ/openmm/ahs_clashtest"     # OpenMM-relaxed ranks: rank_XX_pdb.openmm.fixed.pdb
OUT="$PROJ/openmm/ahs_stack"; mkdir -p "$OUT"
RAW="$PROJ/submissions/ahs_staging"  # raw selected ranks (for pLDDT/PO3 restore source)
log="$OUT/steer_all.log"
for rk in 01 02 03 04 05; do
  echo "=== steer rank_$rk $(date +%T) ===" >> "$log"
  python3 "$PROJ/scripts/restrained_stack_refine.py" \
    --input  "$IN/rank_${rk}_pdb.openmm.fixed.pdb" \
    --output "$OUT/rank_${rk}_stack.pdb" \
    --k-stack 8000 --d0 0.37 --k-global 0 --iter 500
  python3 "$PROJ/scripts/restore_pdb_atoms_and_bfactors.py" \
    --relaxed "$OUT/rank_${rk}_stack.pdb" \
    --raw     "$RAW/rank_${rk}_pdb.pdb" \
    --output  "$OUT/rank_${rk}_stack.fixed.pdb"
  echo "rank_$rk done" >> "$log"
done
echo "ALL STEER DONE $(date +%T)" >> "$log"
# rank 5 ships un-steered: use openmm/ahs_clashtest/rank_05_pdb.openmm.fixed.pdb instead.
