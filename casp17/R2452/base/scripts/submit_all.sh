#!/bin/bash
# R2452 fleet submission. Three arms, staggered.
#   core   re0512 msa_both (10 cells: 6 free A1/A3/A3wild + 4 tpl A2/A4)   x15x3 = 450
#   exact  exact_balanced_20260723, 2x2 grid msa x token-3D template       x10x2 = 400
#   ext    template ckpts fed the EXT structure-guided map (36-39->40-43)  x10x2 = 180
# Queue fallback order per repo convention: h200 -> h100 -> a100 -> l4.
set -euo pipefail
PROJ=$NUCLEO_REPO/projects/CAMPAIGN
LOGS=$PROJ/lsf/logs
mkdir -p $LOGS

Q=${Q:-gpu_h200}
GPU="num=1"

sub () {  # sub <jobname> <armdir> <seeds> <spec> <nsample> <tag>
  bsub -q "$Q" -gpu "$GPU" -n 8 -W 8:00 \
       -J "$1" -o "$LOGS/$6.out" -e "$LOGS/$6.err" \
       "bash $PROJ/lsf/prod.sh $2 $3 $4 $5 $6"
}

sub r2452_core  R2452     101,202,303 fleet_specs/calibrated_20260424_re0512_msa_both.yaml 15 core
sleep 20
sub r2452_exact R2452     101,202     fleet_specs/exact_balanced_20260723.yaml             10 exact
sleep 20
sub r2452_ext   R2452_ext 101,202     $PROJ/fleet_specs/ext_template_arm.yaml              10 ext

echo "submitted; poll with: bjobs -w | grep r2452"
