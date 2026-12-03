#!/bin/bash
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo_openmm
export OPENMM_CPU_THREADS=8
cd $NUCLEO_REPO/projects/CAMPAIGN/iterations/iter04_expert_r2/experiments/critB_atomtpl
python build/close_chain.py --input target/graft_raw.pdb --output target/critB_target_v2.pdb --iter "${ITER:-3000}" 2>&1
