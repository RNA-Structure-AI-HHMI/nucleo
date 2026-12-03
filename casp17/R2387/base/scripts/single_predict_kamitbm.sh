#!/bin/bash
# Run scripts/kamitbm_search.py for R2387 over the v341 complex template library.
# CPU-only, ~1-2 min wall (library build + alignment search).
#
# The stock kamitbm --kaggle2_dir (release_data/kaggle2) ships no
# train_sequences.csv / train_labels.csv, so we build a kamitbm-format library
# from release_data/rna_v341_complex first (build_v341_kamitbm_library.py), then
# run the unmodified kamitbm_search.py over it. v341 contains the NAD+-II parents
# (8HBA/8HB8/8GXB/8HB1/...), so this is a genuine alternative template source to
# JohnTBM (which also lands on the same family).
#
# Required env vars (via bsub -env):
#   TARGET     — target_id (e.g. R2387)
#
# Optional:
#   N_TEMPLATES=5
#   TEMPORAL_CUTOFF=2026-06-15
#   QUERY_LEN=43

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
TEMPORAL_CUTOFF="${TEMPORAL_CUTOFF:-2026-06-15}"
QUERY_LEN="${QUERY_LEN:-43}"

PROJ="$WORK_DIR/projects/CAMPAIGN"
INPUT_JSON="$PROJ/fleet_inputs/$TARGET/bare_input.json"
OUTPUT_DIR="$PROJ/kamitbm_outputs/$TARGET"
LIB_DIR="$PROJ/kamitbm_lib_v341"

if [ ! -f "$INPUT_JSON" ]; then echo "ERROR: $INPUT_JSON missing" >&2; exit 2; fi
mkdir -p "$OUTPUT_DIR"

echo "Job:        $LSB_JOBID"
echo "Host:       $(hostname)"
echo "Date:       $(date)"
echo "TARGET:     $TARGET"
echo "INPUT_JSON: $INPUT_JSON"
echo "OUTPUT_DIR: $OUTPUT_DIR"
echo "LIB_DIR:    $LIB_DIR"
echo "N_TEMPLATES: $N_TEMPLATES   TEMPORAL_CUTOFF: $TEMPORAL_CUTOFF   QUERY_LEN: $QUERY_LEN"
echo "------------------------------------------------------"

# Step 1: build the v341 kamitbm-format library (skip if already built)
if [ ! -f "$LIB_DIR/train_sequences.csv" ]; then
    python3 "$PROJ/scripts/build_v341_kamitbm_library.py" \
        --v341_dir release_data/rna_v341_complex \
        --out_dir "$LIB_DIR" \
        --query_len "$QUERY_LEN" \
        --length_ratio 0.3 \
        --temporal_cutoff "$TEMPORAL_CUTOFF" \
        --workers 16
fi

# Step 2: run the (unmodified) kamitbm search over the v341 library
python3 ./scripts/kamitbm_search.py \
    --input_json "$INPUT_JSON" \
    --output_dir "$OUTPUT_DIR" \
    --kaggle2_dir "$LIB_DIR" \
    --temporal_cutoff "$TEMPORAL_CUTOFF" \
    --n_templates "$N_TEMPLATES"

echo "DONE $(date)"
