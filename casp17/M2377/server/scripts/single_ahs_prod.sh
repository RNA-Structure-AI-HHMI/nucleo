#!/bin/bash
# AHS production cell. Env: MODE (a|b), MSAON (0|1), SEEDS (comma list), OUTROOT.
#   (a) HBD-free:   RBD atom-tpl 2VPF + U67/U204<->Cys137 contacts; HBD free.
#   (b) HBD-guided: (a) + HBD token-3D template (1VGH); enable_3D True.
# MSAON=1 uses the *_msa input (unpairedMsaPath set) + --use_msa True. ITT ckpt.
set -e
: site_modules cuda/12.8 gcc/12.3
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
cd "$NUCLEO_REPO"; export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export NUCLEO_DATA_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_MODEL_DTYPE=bf16
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
MODE="${MODE:?a|b}"; MSAON="${MSAON:?0|1}"; SEEDS="${SEEDS:?}"; OUTROOT="${OUTROOT:-fleet_outputs_ahs_prod}"
CKPTDIR="release_data/checkpoints"
MODEL="RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999"
SUF=""; [ "$MSAON" = "1" ] && SUF="_msa"
INPUT="$PROJ/fleet_inputs/M1377_cond_${MODE}${SUF}/bare_input.json"
OUTDIR="$PROJ/$OUTROOT/${MODE}_msa${MSAON}"
TPL3D="False"; [ "$MODE" = "b" ] && TPL3D="True"
USEMSA="False"; [ "$MSAON" = "1" ] && USEMSA="True"
echo "Job $LSB_JOBID on $(hostname) MODE=$MODE MSAON=$MSAON enable_3D=$TPL3D use_msa=$USEMSA SEEDS=$SEEDS $(date)"
python3 runner/predict_rna.py \
  --input_json_path "$INPUT" \
  --dump_dir "$OUTDIR" \
  --load_checkpoint_dir "$CKPTDIR" --model_name "$MODEL" \
  --seeds $SEEDS --sample_diffusion.N_sample 5 \
  --inference_dropout False --use_msa $USEMSA \
  --data.template.enable_atom_template True --max_atom_templates 3 \
  --data.template.atom_template_inject_mode both \
  --data.template.enable_contact True \
  --data.template.enable_3D $TPL3D \
  --data.template.enable_2D False --data.template.enable_1D False \
  --use_wandb False --num_workers 0 --load_strict False --ranking.top_n 0 \
  --postprocess.recipe none
echo "DONE $(date)"
