#!/bin/bash
set -e
: site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd $NUCLEO_REPO
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
python3 projects/CAMPAIGN/scripts/select_ahs_diverse.py
echo DONE
