#!/bin/bash
# Relax the staged bulged-U229 finalists (OpenMM-only iter=100, v1 family) + restore 5'-PO3/pLDDT.
set -e
eval "$(mamba shell hook --shell bash)"
WORK=$NUCLEO_REPO
CORR="$WORK/projects/CAMPAIGN"
RX="$CORR/atom_template/bulged_relax"
SCR="$WORK/projects/CAMPAIGN/scripts"

mamba activate nucleo_openmm
echo "[relax] OpenMM-only iter=100 on $(ls $RX/relax_in/rank_*.pdb | wc -l) bulged finalists ..."
python3 "$SCR/run_openmm_variant.py" \
    --input-dir "$RX/relax_in" --input-glob 'rank_*.pdb' \
    --out-dir "$RX/relax_out" --variant openmm_only --model-family v1 --openmm-iter 100

echo "[restore] re-inject 5'-PO3 + pLDDT ..."
for f in "$RX"/relax_out/rank_*.pdb; do
    b=$(basename "$f")
    python3 "$SCR/restore_pdb_atoms_and_bfactors.py" \
        --refined "$f" --original "$RX/relax_in/$(basename "$f" .openmm.pdb).pdb" --out "$RX/restored/$b"
done
echo "[relax_bulged] DONE $(date)"
