#!/bin/bash
# ROUTE D cell for the cb_cspec measurement: runner/predict_rna.py driven DIRECTLY, so that
# --data.template.atom_template_inject_mode can be set to "both" -- the mode the ITT and
# contact-specialist checkpoints were trained with. fleet_predict.py cannot set it
# (docs/CASP/01_conditioning_reference.md, "Operational traps"), which is the only reason this
# script exists.  The input is the ALREADY-HARNESS-REWRITTEN JSON, so the RNA a3m is attached as
# rnaSequence.unpairedMsaPath and the runner will not re-search.
#
# Required env: REWRITTEN MODEL OUTPUT_DIR   Optional: N_SAMPLE SEEDS
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd "$NUCLEO_REPO"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_MODEL_DTYPE=bf16
for v in REWRITTEN MODEL OUTPUT_DIR; do
  if [ -z "${!v}" ]; then echo "ERROR: $v must be set" >&2; exit 2; fi
done
N_SAMPLE="${N_SAMPLE:-40}"; SEEDS="${SEEDS:-101}"
mkdir -p "$OUTPUT_DIR"
echo "Job $LSB_JOBID on $(hostname) [$LSB_QUEUE]  $(date)"
echo "MODEL=$MODEL  INPUT=$REWRITTEN  OUT=$OUTPUT_DIR  N_SAMPLE=$N_SAMPLE SEEDS=$SEEDS"
nvidia-smi -L 2>/dev/null | head -1
python3 runner/predict_rna.py \
  --input_json_path "$REWRITTEN" \
  --dump_dir "$OUTPUT_DIR" \
  --load_checkpoint_dir release_data/checkpoints \
  --model_name "$MODEL" \
  --seeds "$SEEDS" \
  --sample_diffusion.N_sample "$N_SAMPLE" \
  --inference_dropout False \
  --use_msa True \
  --data.template.enable_3D True \
  --data.template.enable_contact True \
  --data.template.enable_2D False \
  --data.template.enable_1D False \
  --data.template.enable_atom_template True \
  --data.template.atom_template_inject_mode both \
  --max_atom_templates 3 \
  --use_wandb False \
  --num_workers 0 \
  --load_strict False \
  --ranking.top_n 0 \
  --postprocess.recipe none
echo "EXIT=$? $(date)"
