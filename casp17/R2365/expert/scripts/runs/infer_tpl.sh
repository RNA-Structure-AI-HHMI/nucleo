#!/bin/bash
# R2365 ITT inference WITH the base+ribose atom template (the productive regime): the overfit
# ckpt locks the scaffold, the atom template places the GTP at the target site. Directly
# comparable to bundle_v5 (same template, base ckpt). Env: SITE (req), TPL (GC|CG), STEP (19).
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
WORK_DIR="$NUCLEO_REPO"; cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_FORCE_TORCH_TRIMUL_N=4096
export NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1
export NUCLEO_MODEL_DTYPE=bf16
SITE="${SITE:?set SITE}"; TPL="${TPL:?set TPL (GC|CG)}"; STEP="${STEP:-19}"
SEEDS="${SEEDS:-404,505,606}"; NSAMPLE="${NSAMPLE:-5}"
PROJ="$WORK_DIR/projects/CAMPAIGN"; P="$PROJ/itt"; TARGET="R2365"
CKPTDIR=$(ls -d $P/outputs/C${SITE}/itt_R2365_C${SITE}_*/checkpoints 2>/dev/null | head -1)
[ -z "$CKPTDIR" ] && { echo "no ckptdir for C${SITE}"; exit 2; }

SPEC="$P/fleet_specs/itt_tpl_C${SITE}.yaml"; mkdir -p "$P/fleet_specs"
cat > "$SPEC" <<YAML
name: itt_tpl_C${SITE}
description: R2365 ITT overfit C${SITE} step ${STEP} + base+ribose atom template, MSA on.
checkpoints:
  - id: ITT_C${SITE}_tpl
    ckpt_dir: ${CKPTDIR}
    model_name: "${STEP}"
    use_msa: true
    use_template: false
    rnaonly: false
    use_contact: false
    use_atom_template: true
    description: R2365 ITT overfit C${SITE} + atom template
YAML

INPUT_JSON="$PROJ/fleet_inputs/atomtpl_br_C${SITE}_${TPL}.json"
export INPUT_MSA_DIR="$PROJ/fleet_inputs/msa_on"
export INPUT_TEMPLATES_DIR="$PROJ/fleet_inputs/msa_off"
export OUTPUT_DIR="$P/infer_tpl_outputs/C${SITE}_${TPL}/$TARGET"
[ -d "$OUTPUT_DIR" ] && rm -rf "$OUTPUT_DIR"; mkdir -p "$OUTPUT_DIR"

echo "Job $LSB_JOBID Host $(hostname) ITT+tpl C${SITE} ${TPL} step${STEP} — $(date)"
echo "INPUT_JSON: $INPUT_JSON"
python3 "$WORK_DIR/fleet_predict.py" \
    --input_json "$INPUT_JSON" --fleet_spec "$SPEC" \
    --n_sample "$NSAMPLE" --seeds "$SEEDS" --top_n 5 --rank_by plddt \
    --max_per_ckpt 5 --timeout_per_ckpt_seconds 14400 --postprocess none
echo "DONE $(date)"
