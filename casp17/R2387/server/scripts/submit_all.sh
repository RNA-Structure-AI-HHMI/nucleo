#!/bin/bash
# Launch the full R2387 fleet: BASE + AHS-2tpl + AHS-1tpl + specialist x3.
# Requires fleet_inputs/R2387/A.a3m already staged (the rMSA gate). 43 nt -> cheap.
# Queue fallback: override QUEUE (default gpu_a100; bump to gpu_l4 if PEND).
set -eu
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
LOG_DIR="$PROJ/lsf/logs/fleet"; mkdir -p "$LOG_DIR"
QUEUE="${QUEUE:-gpu_a100}"
FIN="$PROJ/fleet_inputs"

if [ ! -f "$FIN/R2387/A.a3m" ]; then echo "ERROR: $FIN/R2387/A.a3m missing (stage MSA first)" >&2; exit 2; fi
# 1-tpl templates dir (same MSA, 1-tpl template csv)
mkdir -p "$FIN/R2387_1tpl"
cp -f "$FIN/R2387/A.templates_1tpl.csv" "$FIN/R2387_1tpl/A.templates.csv"

sub () {  # name  FLEET_SPEC  INPUT_JSON  OUTPUT_SUB  TPL_DIR  extra_env
  local name="$1" spec="$2" inp="$3" outsub="$4" tpldir="$5" extra="${6:-}"
  bsub -J "R2387_${name}" -q "$QUEUE" -gpu "num=1" -n 4 \
       -o "$LOG_DIR/${name}_%J.out" -e "$LOG_DIR/${name}_%J.err" \
       -env "all, FLEET_SPEC=$PROJ/fleet_specs/$spec, INPUT_JSON=$PROJ/fleet_inputs/$inp, OUTPUT_DIR=$PROJ/$outsub/R2387, INPUT_MSA_DIR=$FIN/R2387, INPUT_TEMPLATES_DIR=$tpldir${extra:+, $extra}" \
       < "$SCRIPT_DIR/single_fleet.sh"
  echo "submitted R2387_${name} -> $outsub  (spec=$spec input=$inp)"
  sleep 15
}

# BASE (frozen): 0424 5-ckpt, holo input, 2-tpl, one-per-ckpt by pLDDT
sub base   calibrated_20260424.yaml            R2387/bare_input_holo.json   fleet_outputs_base      "$FIN/R2387"

# AHS 0424 msa_both x {2-tpl, 1-tpl}
sub ahs2tpl calibrated_20260424_msa_both.yaml  R2387/bare_input_holo.json   fleet_outputs_ahs_2tpl  "$FIN/R2387"
sub ahs1tpl calibrated_20260424_msa_both.yaml  R2387/bare_input_holo.json   fleet_outputs_ahs_1tpl  "$FIN/R2387_1tpl"

# specialist x3 conditioning variants (no C1' template; conditioning in the input JSON)
sub spec_atomtpl    specialist_atomT_contact.yaml  specialist/atomtpl_nad.json          fleet_outputs_spec_atomtpl    "$FIN/R2387"
sub spec_atomtplcon specialist_atomT_contact.yaml  specialist/atomtpl_contact_nad.json  fleet_outputs_spec_atomtplcon "$FIN/R2387"
sub spec_contact    specialist_atomT_contact.yaml  specialist/contact_nad.json          fleet_outputs_spec_contact    "$FIN/R2387"

echo "Submitted 6 fleet jobs to $QUEUE. Monitor: bjobs -J 'R2387_*'"
