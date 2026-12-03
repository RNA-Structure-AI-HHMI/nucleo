#!/bin/bash
#BSUB -n 12
#BSUB -gpu "num=1"
#BSUB -W 6:00
# Deep sample from the chosen ITT checkpoint (v01b step 45: best ring in the sweep --
# 24.0/24 mean Hoogsteen, 98% at 24/24, G16 lateral 4.17+-2.10).
# Conditioning = atom template over the 12 CORE guanines only; NOTHING at residue 16, so G16's
# placement remains attributable to the weight edit.
set -euo pipefail
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
WORK=$NUCLEO_REPO; PROJ="$WORK/projects/CAMPAIGN"
cd "$WORK"; export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CK=$(find "$PROJ/itt/v01b/outputs" -type d -name checkpoints | head -1)
OUT="$PROJ/pool/itt_v01b_step45_deep"; mkdir -p "$OUT"
python3 runner/predict_rna.py \
  --input_json_path "$PROJ/fleet_inputs/regA_core12_nog16/input.json" \
  --dump_dir "$OUT" \
  --load_checkpoint_dir "$CK" --model_name 44 \
  --seeds 101,202,303,404,505,606 \
  --sample_diffusion.N_sample 20 \
  --inference_dropout True --use_msa False \
  --data.template.enable_3D True --data.template.enable_contact False \
  --data.template.enable_2D False --data.template.enable_1D False \
  --data.template.enable_atom_template True --data.template.atom_template_inject_mode both \
  --use_wandb False --num_workers 0 --ranking.top_n 0 --postprocess.recipe none
echo "DEEP DONE $(date)  cifs=$(find "$OUT" -name '*_sample_*.cif'|wc -l)"
