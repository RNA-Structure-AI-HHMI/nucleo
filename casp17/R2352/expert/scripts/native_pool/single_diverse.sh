#!/bin/bash
# Diverse-model generation wrapper: MSA-on, no-template, NEW seeds, high n_sample.
# Only TARGET comes from -env (no commas); SEEDS baked here to dodge LSF comma-split.
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
export FLEET_SPEC="$PROJ/fleet_specs/f0424_msaon_notpl.yaml"
export FLEET_TAG="diverse_msaon"
export SEEDS="404,505,606"
export N_SAMPLE="8"
export TOP_N="8"
export MAX_PER_CKPT="8"
exec bash "$PROJ/lsf/single_fleet_expert.sh"
