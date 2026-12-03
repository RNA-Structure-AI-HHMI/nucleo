#!/bin/bash
# M1439 complex OpenMM relax of one bundle's 5 models + restore pLDDT B-factors. env: BUNDLE_DIR, ITER.
set -e
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo_openmm
: site_modules cuda/12.8 gcc/12.3 2>/dev/null || true
cd "$NUCLEO_REPO"; export PYTHONPATH="${PYTHONPATH}:$(pwd)"
P=projects/CAMPAIGN
BD="$BUNDLE_DIR"
arm=$(basename "$(dirname "$BD")")
mkdir -p "$BD/relaxed" "$P/openmm/tmp"
echo "relax $BD on $(hostname) $(date)"
for r in 01 02 03 04 05; do
  tmp="$P/openmm/tmp/${arm}_rank_${r}.pdb"
  python3 $P/scripts/relax_complex.py "$BD/rank_${r}.pdb" "$tmp" "${ITER:-3000}"
  if python3 $P/scripts/restore_pdb_atoms_and_bfactors.py --refined "$tmp" --original "$BD/rank_${r}.pdb" --out "$BD/relaxed/rank_${r}.pdb" 2>/dev/null; then
    echo "  rank_${r}: relaxed + B-factors restored"
  else
    cp "$tmp" "$BD/relaxed/rank_${r}.pdb"; echo "  rank_${r}: relaxed (restore skipped)"
  fi
done
cp "$BD/MANIFEST.tsv" "$BD/relaxed/MANIFEST.tsv" 2>/dev/null || true
echo "DONE $(date)"
