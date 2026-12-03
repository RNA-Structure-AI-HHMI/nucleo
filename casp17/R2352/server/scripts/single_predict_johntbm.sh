#!/bin/bash
# Run predict_rna_johntbm.py for R2352. CPU-only. (record: the JohnTBM runner is not released)
#
# Required env vars (via bsub -env):
#   TARGET     — target_id (e.g. R2352)
#
# Optional:
#   N_TEMPLATES=5
#   TEMPORAL_CUTOFF=2026-05-27
#   ARENA_MODE=5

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
N_TEMPLATES="${N_TEMPLATES:-5}"
TEMPORAL_CUTOFF="${TEMPORAL_CUTOFF:-2026-05-27}"
ARENA_MODE="${ARENA_MODE:-5}"

PROJ="$WORK_DIR/projects/CAMPAIGN"
INPUT_JSON="$PROJ/fleet_inputs/$TARGET/bare_input.json"
OUTPUT_DIR="$PROJ/predict_rna_johntbm_outputs/$TARGET"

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

python3 ./runner/predict_rna_johntbm.py \
    --input_json "$INPUT_JSON" \
    --output_dir "$OUTPUT_DIR" \
    --n_templates "$N_TEMPLATES" \
    --temporal_cutoff "$TEMPORAL_CUTOFF" \
    --n_workers 8 \
    --arena_mode "$ARENA_MODE"

echo "DONE $(date)"
