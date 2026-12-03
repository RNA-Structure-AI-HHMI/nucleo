#!/bin/bash
#BSUB -n 12
#BSUB -gpu "num=1"
#BSUB -W 6:00
#
# Atom-level-template arm on the ITT specialist, MSA OFF.
#
# Purpose: the C1'-only token-3D template pins the tetrad columns but cannot fix the one
# measured deficiency of the pool -- the 3'-outer tetrad area is 48.6 A^2 in our predictions
# vs 42.25 +- 0.44 A^2 over all 60 NMR frames (~14 sigma out). Tetrad area is a packing
# property, which is what an atom template controls.
#
# MSA is OFF deliberately: the atom template is a strong local prior and the MSA carries no
# register information for a G4 (no Watson-Crick covariation), so leaving it on only dilutes
# the conditioning (INV-58 regime).
#
# The atom template is shipped ALONGSIDE the token-3D pin over the same core residues
# (INV-6: atom template alone under-performs).
#
# Required env: ARM (e.g. R2454_regA), N_SAMPLE, SEEDS_U

: site_modules cuda/12.8
: site_modules gcc/12.3
eval "$(mamba shell hook --shell bash)"
mamba activate nucleo

WORK_DIR="$NUCLEO_REPO"
PROJ="$WORK_DIR/projects/CAMPAIGN"
cd "$WORK_DIR"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

: "${ARM:?ARM must be set}"
: "${N_SAMPLE:=20}"
: "${SEEDS_U:=101_202_303}"
SEEDS="${SEEDS_U//_/,}"

CKPT="RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999"
OUT="$PROJ/pool/atomtpl__${ARM}"
mkdir -p "$OUT"

{ echo "HEAD  $(git rev-parse HEAD)"; echo "BRANCH $(git rev-parse --abbrev-ref HEAD)";
  echo "DATE  $(date -Iseconds)"; echo "CKPT $CKPT"; } > "$OUT/gitstate.txt"

echo "=== atom-template arm  ARM=$ARM  ckpt=$CKPT  n_sample=$N_SAMPLE seeds=$SEEDS ==="

python3 runner/predict_rna.py \
  --input_json_path "$PROJ/fleet_inputs/atomtpl_${ARM}/atomtpl_input.json" \
  --dump_dir "$OUT" \
  --load_checkpoint_dir release_data/checkpoints \
  --model_name "$CKPT" \
  --seeds "$SEEDS" \
  --sample_diffusion.N_sample "$N_SAMPLE" \
  --inference_dropout True \
  --use_msa False \
  --data.template.enable_3D True \
  --data.template.enable_contact False \
  --data.template.enable_2D False \
  --data.template.enable_1D False \
  --data.template.enable_atom_template True \
  --data.template.atom_template_inject_mode both \
  --use_wandb False \
  --num_workers 0 \
  --load_strict False \
  --ranking.top_n 0 \
  --postprocess.recipe none

rc=$?
echo "exit=$rc  cifs=$(find "$OUT" -name '*_sample_*.cif' | wc -l)  $(date)"
exit $rc
