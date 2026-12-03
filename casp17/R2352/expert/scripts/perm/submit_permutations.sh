#!/bin/bash
# Launch the R2352 8-cell conditioning-permutation sweep (MSA x token-3DT x atom-T on/off) on the
# v341_3cond p@0.95 atom-template ckpt. All conditioning conveys the CORRECTED 9K9G IC3 motif.
# One LSF job per cell on gpu_h200. 3 seeds x 8 samples = 24/cell, dropout ON for diversity.
set -e
WORK="$NUCLEO_REPO"; cd "$WORK"
CORR="$WORK/projects/CAMPAIGN"
SINGLE="$CORR/lsf/single_perm.sh"
LOG="$CORR/lsf/logs"; mkdir -p "$LOG"
CELLS="$CORR/atom_template/cells.tsv"

# byte-identical to release_data/checkpoints/RNAnix-ITT-base_..._step@23999_ema_0.999.pt (md5 0e068e93...)
export CKPT_DIR="$WORK/output/20260429_v341_3cond_production/v341_3cond_MSA_3DT_atomT_contact_fromscratch_p@0.95/v341_3cond_MSA_3DT_atomT_contact_fromscratch_p@0.95_20260504_022721/checkpoints"
export MODEL_NAME="23999_ema_0.999"
export SEEDS="101,202,303"
export N_SAMPLE=8

GIT="$(git -C "$WORK" rev-parse --short HEAD) $(git -C "$WORK" rev-parse --abbrev-ref HEAD)"
mkdir -p "$CORR/atom_template/perm_out"
echo "GITSTATE: $GIT  | R2352 atom-tpl permutation sweep (corrected 9K9G motif)" | tee "$CORR/atom_template/perm_out/GITSTATE.txt"

tail -n +2 "$CELLS" | while IFS=$'\t' read -r cell msa tok atom; do
  [ -z "$cell" ] && continue
  export CELL="$cell"
  export INPUT_JSON="$CORR/atom_template/inputs/${cell}.json"
  export DUMP_DIR="$CORR/atom_template/perm_out/${cell}"
  [ "$msa" = "1" ] && export USE_MSA=True || export USE_MSA=False
  [ "$tok" = "1" ] && export ENABLE_3D=True || export ENABLE_3D=False
  bsub -q "${QUEUE:-gpu_h200}" -n 4 -gpu "num=1" -W 6:00 \
    -J "R2352perm_$cell" -o "$LOG/perm_${cell}.%J.out" -e "$LOG/perm_${cell}.%J.err" \
    -env "all" < "$SINGLE"
  echo "submitted $cell (msa=$msa tok3d=$tok atom=$atom)"
  sleep 2
done
echo "submitted 8-cell permutation sweep"
