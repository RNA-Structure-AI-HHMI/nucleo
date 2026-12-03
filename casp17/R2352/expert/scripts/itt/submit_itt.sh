#!/bin/bash
# Launch the R2352 ITT candidates: A (fleet A1), B (atom-tpl ckpt, no atom-tpl input),
# C (atom-tpl ckpt, WITH atom-tpl input) -- each at lr 3e-4 and 1e-4. gpu_h200, ITT is fast (~3-5 min).
set -e
WORK="$NUCLEO_REPO"; cd "$WORK"
P="$WORK/projects/CAMPAIGN/20260608_R2352_itt"; SINGLE="$P/lsf/train_itt.sh"; LOG="$P/lsf/logs"; mkdir -p "$LOG"
A1="release_data/checkpoints/calibrated_20260424/A1_complex_no_tpl.pt"
# stable copy of the atom-template ITT base (md5 0e068e93...); see docs/inference_time_training.md
P095="release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt"
[ -f "$A1" ] || { echo "MISSING $A1"; exit 2; }
[ -f "$P095" ] || { echo "MISSING $P095"; exit 2; }
export STEPS=20 EVERY=5

sub () {  # $1=TAG $2=CKPT_PATH $3=ATOM_TPL $4=LR
  export TAG="$1" CKPT_PATH="$2" ATOM_TPL="$3" LR="$4"
  bsub -q "${QUEUE:-gpu_h200}" -n 8 -gpu "num=1" -W 2:00 \
    -J "itt_$1" -o "$LOG/$1.%J.out" -e "$LOG/$1.%J.err" -env "all" < "$SINGLE"
  echo "submitted $1 (ckpt=$(basename $2) atom_tpl=$3 lr=$4)"; sleep 2
}
for LR in 3e-4 1e-4; do
  sub "A_fleet_lr$LR"    "$A1"   0 "$LR"
  sub "B_atomckpt_lr$LR" "$P095" 0 "$LR"
  sub "C_atomtpl_lr$LR"  "$P095" 1 "$LR"
done
echo "submitted 6 ITT jobs"
