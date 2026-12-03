#!/bin/bash
# Fan out 4 predict_rna.py jobs for the new 4-PDB RRE-SLII template set:
#   2 ckpts (A2_complex_tpl, A4_rnaonly_tpl) × 2 MSA variants (on, off)
# Each: 3 seeds × N_sample=5 = 15 raw predictions. Total 60.
set -euo pipefail
cd "$NUCLEO_REPO"

QUEUE="${QUEUE:-gpu_h100}"
WALL="${WALL:-1:00}"

PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
LSF_LOGS="$PROJ/lsf/logs"
mkdir -p "$LSF_LOGS"

declare -a CKPTS=("A2_complex_tpl" "A4_rnaonly_tpl")
declare -a MSA_MODES=("on" "off")

n_submitted=0
for CKPT_NAME in "${CKPTS[@]}"; do
  for MSA_MODE in "${MSA_MODES[@]}"; do
    JNAME="R2341_4fresh_${CKPT_NAME}_msa${MSA_MODE}"
    bsub \
      -J "$JNAME" \
      -q "$QUEUE" -n 4 -gpu "num=1" -W "$WALL" \
      -o "$LSF_LOGS/predict_4fresh_${CKPT_NAME}_msa${MSA_MODE}.%J.out" \
      -e "$LSF_LOGS/predict_4fresh_${CKPT_NAME}_msa${MSA_MODE}.%J.err" \
      -env "all,CKPT_NAME=$CKPT_NAME,MSA_MODE=$MSA_MODE" \
      < "$PROJ/lsf/single_predict_4fresh.sh"
    n_submitted=$((n_submitted + 1))
  done
done

echo "submitted $n_submitted jobs."
