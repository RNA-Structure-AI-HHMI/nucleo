#!/bin/bash
# Re-relax ONE model with a tunable backbone restraint + restore B-factors. env: IN_PDB, OUT_PDB, K_BB, ITER.
set -e
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo_openmm
: site_modules cuda/12.8 gcc/12.3 2>/dev/null || true
cd "$NUCLEO_REPO"; export PYTHONPATH="${PYTHONPATH}:$(pwd)"
P=projects/CAMPAIGN
export K_BB="${K_BB:-3}"
tmp=$(mktemp --suffix=.pdb)
echo "relax $IN_PDB with K_BB=$K_BB ITER=${ITER:-10000} on $(hostname)"
python3 $P/scripts/relax_complex.py "$IN_PDB" "$tmp" "${ITER:-10000}"
python3 $P/scripts/restore_pdb_atoms_and_bfactors.py --refined "$tmp" --original "$IN_PDB" --out "$OUT_PDB" 2>/dev/null || cp "$tmp" "$OUT_PDB"
rm -f "$tmp"
echo "DONE $(date)"
