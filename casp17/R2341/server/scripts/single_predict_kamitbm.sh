#!/bin/bash
# Run scripts/kamitbm_search.py for R2341. CPU-only, ~seconds wall.
#
# Required env vars (via bsub -env):
#   TARGET     — target_id (e.g. R2341)
#
# Optional:
#   N_TEMPLATES=4
#   TEMPORAL_CUTOFF=2026-05-18

set -e
: site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo

WORK_DIR="$NUCLEO_REPO"
cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

for v in TARGET; do
    if [ -z "${!v}" ]; then echo "ERROR: $v must be set via bsub -env" >&2; exit 2; fi
done
N_TEMPLATES="${N_TEMPLATES:-4}"
TEMPORAL_CUTOFF="${TEMPORAL_CUTOFF:-2026-05-18}"

PROJ="$WORK_DIR/projects/CAMPAIGN"
INPUT_JSON="$PROJ/fleet_inputs/$TARGET/bare_input.json"
OUTPUT_DIR="$PROJ/kamitbm_outputs/$TARGET"

if [ ! -f "$INPUT_JSON" ]; then echo "ERROR: $INPUT_JSON missing" >&2; exit 2; fi
mkdir -p "$OUTPUT_DIR"

echo "Job:        $LSB_JOBID"
echo "Host:       $(hostname)"
echo "Date:       $(date)"
echo "TARGET:     $TARGET"
echo "INPUT_JSON: $INPUT_JSON"
echo "OUTPUT_DIR: $OUTPUT_DIR"
echo "N_TEMPLATES: $N_TEMPLATES"
echo "TEMPORAL_CUTOFF: $TEMPORAL_CUTOFF"
echo "------------------------------------------------------"

python3 ./scripts/kamitbm_search.py \
    --input_json "$INPUT_JSON" \
    --output_dir "$OUTPUT_DIR" \
    --kaggle2_dir release_data/kaggle2 \
    --temporal_cutoff "$TEMPORAL_CUTOFF" \
    --n_templates "$N_TEMPLATES"

echo "DONE $(date)"
