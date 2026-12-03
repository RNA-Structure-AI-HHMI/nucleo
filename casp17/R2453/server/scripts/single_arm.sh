#!/bin/bash
#BSUB -n 12
#BSUB -gpu "num=1"
#BSUB -W 8:00
# queue / job name / logs set per-invocation by submit_all.sh
#
# One fleet arm for the BCL2 rG4 pair. Required env (set via `bsub -env`):
#   ARM       — R2454_regA | R2453_regA | R2453_regB
#   N_SAMPLE  — samples per seed per ckpt
#   SEEDS_U   — UNDERSCORE-separated seeds (LSF -env splits on commas, so the
#               seed list cannot be passed comma-separated; translated below)
#   SPEC      — fleet spec stem under fleet_specs/

: site_modules cuda/12.8
: site_modules gcc/12.3

eval "$(mamba shell hook --shell bash)"
mamba activate nucleo

WORK_DIR="$NUCLEO_REPO"
PROJ="$WORK_DIR/projects/CAMPAIGN"
cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

: "${ARM:?ARM must be set}"
: "${N_SAMPLE:=15}"
: "${SEEDS_U:=101_202_303}"
: "${SPEC:=calibrated_20260424_re0512_msa_both}"
SEEDS="${SEEDS_U//_/,}"

OUT="$PROJ/pool/${SPEC}__${ARM}"
mkdir -p "$OUT"

# provenance: exact code state at launch
GITSTATE="$OUT/gitstate.txt"
{ echo "HEAD  $(git rev-parse HEAD)"
  echo "BRANCH $(git rev-parse --abbrev-ref HEAD)"
  echo "DATE  $(date -Iseconds)"
  echo "--- uncommitted diff ---"
  git diff HEAD
} > "$GITSTATE"

echo "============================================================"
echo "Job ID:   $LSB_JOBID   Host: $(hostname)   GPU: $CUDA_VISIBLE_DEVICES"
echo "ARM:      $ARM   SPEC: $SPEC"
echo "N_SAMPLE: $N_SAMPLE   SEEDS: $SEEDS"
echo "Start:    $(date)"
echo "============================================================"

INPUT_MSA_DIR="$PROJ/fleet_inputs/$ARM" \
INPUT_TEMPLATES_DIR="$PROJ/fleet_inputs/$ARM" \
OUTPUT_DIR="$OUT" \
python3 fleet_predict.py \
  --input_json "$PROJ/fleet_inputs/$ARM/bare_input.json" \
  --fleet_spec "fleet_specs/${SPEC}.yaml" \
  --n_sample "$N_SAMPLE" \
  --seeds "$SEEDS" \
  --top_n 5 \
  --max_per_ckpt 1 \
  --rank_by plddt \
  --postprocess none

rc=$?
echo "============================================================"
echo "fleet_predict exit=$rc   End: $(date)"
echo "CIF count: $(find "$OUT" -name '*.cif' | wc -l)"
echo "============================================================"
exit $rc
