#!/bin/bash
# Candidate-top5 (4-fresh swap) pipeline: OpenMM relax -> restore 5'-PO3 +
# pLDDT B-factors -> Phenix clashscore on raw + relaxed.
#
# After this, scripts/finalize_candidate.py (TBD) applies the per-rank
# OpenMM-vs-raw arbitration on clashscore and builds the new AHS_SRV / AHS
# multi-MODEL PDBs.
#
# CPU-only, runs in ~5 min wall.
set -euo pipefail
: site_modules cuda/12.8
: site_modules gcc/12.3
source $PHENIX_HOME/phenix_env.sh
PHENIX_BIN_DIR=$(dirname "$(which phenix.clashscore)")
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo
export PATH="$PATH:$PHENIX_BIN_DIR"

PROJ=$NUCLEO_REPO/projects/CAMPAIGN
cd $NUCLEO_REPO
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

ROOT="$PROJ/submissions/candidate_top5_4fresh_swap"
STAGE="$ROOT/openmm_bundle"            # rank_NN_pdb.pdb (raw, symlinks)
RAW_OPENMM="$ROOT/openmm/raw_openmm"   # rank_NN_pdb.openmm.pdb (post-relax, pre-restore)
FULL_OPENMM="$ROOT/openmm"             # rank_NN_pdb.openmm.full.pdb (final, with 5'-PO3 + pLDDT)
mkdir -p "$STAGE" "$RAW_OPENMM" "$FULL_OPENMM"

echo "=== OpenMM relax (max_iter=100, model_family=v1 -> default 100) ==="
python3 "$PROJ/scripts/run_openmm_variant.py" \
  --input-dir "$STAGE" \
  --input-glob 'rank_*_pdb.pdb' \
  --out-dir   "$RAW_OPENMM" \
  --variant   openmm_only \
  --model-family v1

echo ""
echo "=== Restore 5'-PO3 + pLDDT B-factors ==="
for r in 01 02 03 04 05; do
  refined="$RAW_OPENMM/rank_${r}_pdb.openmm.pdb"
  original=$(readlink -f "$STAGE/rank_${r}_pdb.pdb")
  out="$FULL_OPENMM/rank_${r}_pdb.openmm.full.pdb"
  if [ -e "$refined" ] && [ -e "$original" ]; then
    python3 "$PROJ/scripts/restore_pdb_atoms_and_bfactors.py" \
      --refined  "$refined" \
      --original "$original" \
      --out      "$out"
    echo "  rank ${r}: $out"
  else
    echo "  rank ${r}: SKIP (refined=$refined exists=$([ -e "$refined" ] && echo yes || echo no); original=$original exists=$([ -e "$original" ] && echo yes || echo no))"
  fi
done

echo ""
echo "=== Phenix clashscore on raw + relaxed ==="
which phenix.clashscore
python3 "$PROJ/scripts/run_phenix_candidate.py"

echo ""
echo "DONE $(date)"
