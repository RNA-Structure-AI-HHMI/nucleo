#!/bin/bash
# Infer all 6 R2353 ITT candidates seq-only (steps 9/14/19), + the 2 atom-tpl-ckpt candidates ALSO with
# atom-template input. gpu_h200. Run after training completes.
set -e
WORK="$NUCLEO_REPO"; cd "$WORK"
P="$WORK/projects/CAMPAIGN/20260608_R2353_itt"; SINGLE="$P/lsf/infer_itt.sh"; LOG="$P/lsf/logs"; mkdir -p "$LOG"
export INFER_STEPS="9 14 19" NSAMPLE=3 SEEDS="101,202"
SEQJSON="$P/data/R2353/infer.json"; ATOMJSON="$P/data/R2353/infer_atomtpl.json"

sub () {  # $1=TAG $2=JSON $3=ATOM_IN $4=OUTSUF
  local tag="$1"
  local ckptdir
  ckptdir=$(ls -d $P/outputs/$tag/itt_${tag}_*/checkpoints 2>/dev/null | head -1)
  [ -z "$ckptdir" ] && { echo "no ckptdir for $tag"; return; }
  export TAG="$tag" CKPTDIR="$ckptdir" JSON="$2" ATOM_IN="$3" OUTSUF="$4"
  bsub -q "${QUEUE:-gpu_h200}" -n 8 -gpu "num=1" -W 3:00 \
    -J "inf_${tag}_$4" -o "$LOG/inf_${tag}_$4.%J.out" -e "$LOG/inf_${tag}_$4.%J.err" -env "all" < "$SINGLE"
  echo "submitted inf_${tag}_$4"; sleep 2
}
for LR in 3e-4 1e-4; do
  sub "A_fleet_lr$LR"    "$SEQJSON"  0 seqonly
  sub "B_atomckpt_lr$LR" "$SEQJSON"  0 seqonly
  sub "C_atomtpl_lr$LR"  "$SEQJSON"  0 seqonly
  sub "C_atomtpl_lr$LR"  "$ATOMJSON" 1 atomin    # candidate C also WITH atom-tpl input
done
echo "submitted inference jobs"
