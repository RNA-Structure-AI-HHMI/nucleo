#!/bin/bash
# 3D clustering of the 5-SL pool (insert C1' RMSD). CPU-only.
set -euo pipefail
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo
cd "$NUCLEO_REPO"
python3 projects/CAMPAIGN/cluster_5sl.py
