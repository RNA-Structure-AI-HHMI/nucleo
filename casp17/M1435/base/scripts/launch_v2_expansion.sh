#!/bin/bash
# v2 EXPANSION launch — the ~2,040 predictions that `lsf/launch_v2_full.sh` does NOT fire.
#
# launch_v2_full.sh only covers the FIRST v2 wave: 3 single seeds (101/202/303, n_sample 15) on the
# core + the 3 M1435_v2_ctc_H{1,2,3} contact hedges at seed 101. Everything the v2 selection actually
# ran on — the 5 core seed-groups (201-215) and the 8-arm contact GRID — was submitted interactively
# and never staged. This script reproduces that expansion:
#   CORE  5 jobs  x 20 samples x 3 seeds x 2 ckpts (0424 + re0512) =   600 preds
#   GRID 24 jobs  x 20 samples x 3 seeds x 1 ckpt  (contactspec)   = 1,440 preds
#                                                            total = 2,040 preds
#
# GROUND TRUTH for what actually ran is `pool_v2/*.gitstate.txt`, not this file. Each one records
# `arm= seeds= spec= ns=` plus HEAD dev:09 (branch
# dev) with `template_slot_groups` as an uncommitted working-tree diff. The arm/seed/
# spec/n_sample values below were reconstructed FROM those files and match them exactly. The one thing
# the gitstates do NOT record is the original `-W` — the values here are generous bounds (observed
# runtime was ~7 min/job on gpu_h200), not recovered wall-times.
#
# Runner is `lsf/prod_v2_seeds.sh <ARM> <SEEDS_csv> <SPEC> <NS> <TAG>` (output -> pool_v2/<ARM>_<TAG>).
set -euo pipefail
P=$NUCLEO_REPO/projects/CAMPAIGN
mkdir -p $P/logs

# --- 5 CORE seed-groups covering seeds 201-215, n_sample 20 (120 cifs each: 20 x 3 seeds x 2 ckpts)
for SG in "201,202,203:sg201" "204,205,206:sg204" "207,208,209:sg207" "210,211,212:sg210" "213,214,215:sg213"; do
  SEEDS=${SG%%:*}; TAG=${SG##*:}
  bsub -q gpu_h200 -gpu "num=1" -n 4 -W 10:00 -J v2x_core_$TAG \
    -oo $P/logs/v2x_core_$TAG.out -eo $P/logs/v2x_core_$TAG.err -env all \
    bash $P/lsf/prod_v2_seeds.sh M1435_v2_core "$SEEDS" fleet_specs_v2_core.yaml 20 $TAG
  sleep 2
done

# --- 8 CONTACT-GRID arms x 3 seed-groups, n_sample 20 (60 cifs each: 20 x 3 seeds x 1 ckpt)
# Arm dirs are the 8 grid inputs built by scripts/build_grid_v2.py under fleet_inputs_v2/.
for A in M1435_grid_g1_rrr_centre M1435_grid_g2_clamp_ssA M1435_grid_g3_rrr_3pstack \
         M1435_grid_g4_rrr_5pstack M1435_grid_g5_rrr_blunt M1435_grid_g6_rrr_linker_centre \
         M1435_grid_g7_rrr_vcr2_centre M1435_grid_g8_rrr_P1junction; do
  SHORT=${A#M1435_grid_}
  for SG in "201,202,203:sg201" "204,205,206:sg204" "207,208,209:sg207"; do
    SEEDS=${SG%%:*}; TAG=${SG##*:}
    bsub -q gpu_h200 -gpu "num=1" -n 4 -W 8:00 -J v2x_${SHORT}_$TAG \
      -oo $P/logs/v2x_${SHORT}_$TAG.out -eo $P/logs/v2x_${SHORT}_$TAG.err -env all \
      bash $P/lsf/prod_v2_seeds.sh $A "$SEEDS" fleet_specs_contact.yaml 20 $TAG
    sleep 2
  done
done

echo "launched 29 v2-expansion jobs (5 core seed-groups + 8 grid arms x 3 seed-groups) = 2040 preds"
