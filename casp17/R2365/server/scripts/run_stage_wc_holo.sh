#!/bin/bash
set -euo pipefail
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd "$NUCLEO_REPO"; export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"; DSSR=x3dna-dssr
echo "Job: $LSB_JOBID Host: $(hostname) Date: $(date)"
declare -A SRC=( [04]="$PROJ/fleet_outputs_ahs/R2365/A1_complex_no_tpl/R2365/seed_606/predictions/R2365_seed_606_sample_4.pdb" \
                 [05]="$PROJ/fleet_outputs_ahs_msaon/R2365/A2_complex_tpl/R2365/seed_505/predictions/R2365_seed_505_sample_3.pdb" )
mkdir -p $PROJ/openmm/ahs/rna_only_inputs
for r in 04 05; do
  src="${SRC[$r]}"; dst="$PROJ/openmm/ahs/rna_only_inputs/rank_${r}_pdb.pdb"
  grep -v '^HETATM' "$src" > "$dst"
  echo "rank $r staged: $(grep -c '^ATOM' $dst) ATOM (from $(basename $(dirname $(dirname $(dirname $src)))) $(basename $src))"
  # DSSR 2D check
  tmp=$(mktemp -d); $DSSR -i="$dst" -o="$tmp/o.txt" 2>/dev/null
  pairs=$(grep -c -E '[A-Za-z]\.[ACGU][0-9]' "$tmp/o.txt" 2>/dev/null || echo "?")
  tet=$(grep -oE 'List of [0-9]+ G-tetrads' "$tmp/o.txt" | grep -oE '[0-9]+' | head -1 || echo 0)
  echo "   DSSR: ~$pairs pair-lines, tetrads=${tet:-0}"
  rm -rf "$tmp"
done
echo "DONE $(date)"
