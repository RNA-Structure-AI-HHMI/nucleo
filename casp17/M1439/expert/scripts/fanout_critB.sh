#!/bin/bash
# Fan out the CRIT-B constructed-template generation: 2 arms x 4 jobs x 40 samples = 320.
# Same bsub pattern as work/gen/fanout.sh; spec is the atom-template one (see build_launch_arms.py
# header for why the literal m1439_expert3_itt.yaml would disable the channel CRIT-B needs).
# Usage: NPER=4 N=40 SEED_BASE=6000 bash fanout_critB.sh
set -e
cd "$NUCLEO_REPO"
P4=projects/CAMPAIGN/iterations/iter04_expert_r2
E=$P4/experiments/critB_atomtpl
COND="$(pwd)/projects/CAMPAIGN/runs/pz73_gen/lsf/single_fleet_cond.sh"
SPEC="$(pwd)/$E/fleet_spec_atomtpl.yaml"
NPER="${NPER:-4}"; N="${N:-40}"; SEED_BASE="${SEED_BASE:-6000}"
ARMS=(cb_p61 cb_p91)
QUEUES=(gpu_a100 gpu_h200 gpu_h100)
mkdir -p "$P4/work/gen/logs"
k=0
for arm in "${ARMS[@]}"; do
  short="${arm#cb_}"
  IN="$(pwd)/$E/inputs/${arm}"
  for j in $(seq 1 "$NPER"); do
    k=$((k+1)); seed=$((SEED_BASE+k)); q=${QUEUES[$(( (k-1) % ${#QUEUES[@]} ))]}
    bsub -q "$q" -gpu "num=1" -n 4 -J "m1439i4_cb_${short}_${j}" \
      -o "$P4/work/gen/logs/cb_${short}_${j}.out" -e "$P4/work/gen/logs/cb_${short}_${j}.err" \
      -env "all, FLEET_SPEC=$SPEC, INPUT_JSON=$IN/bare_input.json, OUTPUT_DIR=$(pwd)/$P4/work/gen/pool/${arm}/job_${j}, INPUT_MSA_DIR=$IN, INPUT_TEMPLATES_DIR=$IN, N_SAMPLE=$N, SEEDS=$seed" \
      bash "$COND"
  done
done
echo "submitted $k jobs x N=$N = $((k*N)) samples across ${#ARMS[@]} arms / ${#QUEUES[@]} queues"
