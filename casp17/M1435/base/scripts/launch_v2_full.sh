#!/bin/bash
# Launch after the smoke confirms 3 slots + protein-fold jump. Run from repo root context.
P=$NUCLEO_REPO/projects/CAMPAIGN
for S in 101 202 303; do
  bsub -q gpu_h200 -gpu "num=1" -n 4 -W 8:00 -J v2_core_s$S \
    -oo $P/logs/v2_core_s$S.out -eo $P/logs/v2_core_s$S.err \
    "$P/lsf/prod_v2.sh M1435_v2_core $S fleet_specs_v2_core.yaml 15"
done
for A in M1435_v2_ctc_H1 M1435_v2_ctc_H2 M1435_v2_ctc_H3; do
  bsub -q gpu_h200 -gpu "num=1" -n 4 -W 6:00 -J v2_$A \
    -oo $P/logs/$A.out -eo $P/logs/$A.err \
    "$P/lsf/prod_v2.sh $A 101 fleet_specs_contact.yaml 15"
done
