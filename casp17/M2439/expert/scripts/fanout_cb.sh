#!/bin/bash
# M2439 gen2 -- the cb_cspec ATOM-TEMPLATE MEASUREMENT arm.  NOT LAUNCHED by the build task.
#
# Two routes, because they differ in ONE thing that decides which atom-template channel fires:
#
#   ROUTE F (fleet, MODE=fleet, default)
#     fleet_predict.py -> predict_rna.py.  fleet_predict emits only the INERT
#     --data.template.enable_atom_template flag (fleet_predict.py:409) and NEVER sets
#     --data.template.atom_template_inject_mode, so the configs_data.py:3225 default "input" stands:
#     ONLY the mean-pooled per-token POSITION channel is on; the SE(3)-invariant per-atom-pair
#     ORIENTATION channel in the diffusion cache stays off.
#     This is EXACTLY how the iter04 CRIT-B 16/200 number was produced (its fanout_critB.sh used the
#     same single_fleet_cond.sh -> fleet_predict path), so route F is the apples-to-apples arm.
#
#   ROUTE D (direct, MODE=direct)
#     runner/predict_rna.py on the ALREADY-HARNESS-REWRITTEN JSON in ../verify/, with
#     --data.template.atom_template_inject_mode both -- the mode BOTH checkpoints were trained with
#     (docs/CASP/01_conditioning_reference.md 'Operational traps'; docs/inference_time_training.md:118).
#     Use this to also measure the orientation channel. It is a DIFFERENT cell from the 16/200
#     baseline; do not pool the two.
#
# Usage
#   MODE=fleet  NPER=5 N=40 SEED_BASE=8000 bash fanout_cb.sh    # 2 ckpts x 5 jobs x 40 = 400
#   MODE=direct NPER=5 N=40 SEED_BASE=8500 bash fanout_cb.sh    # 2 ckpts x 5 jobs x 40 = 400
#   MODE=fleet  NPER=1 N=2 bash fanout_cb.sh                    # smoke
set -e
cd "$NUCLEO_REPO"
G2=projects/CAMPAIGN/gen2
COND="$(pwd)/projects/CAMPAIGN/runs/pz73_gen/lsf/single_fleet_cond.sh"
MODE="${MODE:-fleet}"
NPER="${NPER:-5}"; N="${N:-40}"; SEED_BASE="${SEED_BASE:-8000}"
SPECS="${SPECS:-cb_cspec cb_itt}"
QUEUES=(gpu_h200 gpu_h100 gpu_a100)
IN="$(pwd)/$G2/inputs/cb_cspec"
mkdir -p "$G2/logs"
k=0
for spec in $SPECS; do
  SPEC="$(pwd)/$G2/specs/m2439_gen2_${spec}.yaml"
  [ -f "$SPEC" ] || { echo "missing $SPEC" >&2; exit 2; }
  for j in $(seq 1 "$NPER"); do
    k=$((k+1)); seed=$((SEED_BASE+k)); q=${QUEUES[$(( (k-1) % ${#QUEUES[@]} ))]}
    OUT="$(pwd)/$G2/pool/${MODE}_${spec}/cb_cspec/job_${j}"
    if [ "$MODE" = "fleet" ]; then
      bsub -q "$q" -gpu "num=1" -n 4 -J "m2439cb_${spec}_${j}" \
        -o "$G2/logs/cb_${MODE}_${spec}_${j}.out" -e "$G2/logs/cb_${MODE}_${spec}_${j}.err" \
        -env "all, FLEET_SPEC=$SPEC, INPUT_JSON=$IN/bare_input.json, OUTPUT_DIR=$OUT, INPUT_MSA_DIR=$IN, INPUT_TEMPLATES_DIR=$IN, N_SAMPLE=$N, SEEDS=$seed" \
        bash "$COND"
    else
      case "$spec" in
        cb_cspec) CID=CB_CSPEC ;;
        cb_itt)   CID=CB_ITT ;;
        *) echo "unknown spec $spec" >&2; exit 2 ;;
      esac
      REWRITTEN="$(pwd)/$G2/verify/cb_cspec__${CID}.json"
      [ -f "$REWRITTEN" ] || { echo "missing $REWRITTEN -- run verify_cb_cspec.py first" >&2; exit 2; }
      MODEL=$(grep -m1 'model_name:' "$SPEC" | awk '{print $2}')
      bsub -q "$q" -gpu "num=1" -n 4 -J "m2439cbD_${spec}_${j}" \
        -o "$G2/logs/cb_${MODE}_${spec}_${j}.out" -e "$G2/logs/cb_${MODE}_${spec}_${j}.err" \
        -env "all, REWRITTEN=$REWRITTEN, MODEL=$MODEL, OUTPUT_DIR=$OUT, N_SAMPLE=$N, SEEDS=$seed" \
        bash "$(pwd)/$G2/scripts/single_cb_direct.sh"
    fi
  done
done
echo "MODE=$MODE  submitted $k jobs x N=$N = $((k*N)) samples"
echo
echo "POST-LAUNCH CHECK (a silently-dropped restraint wastes the whole run):"
echo "  grep -h 'Template from'   $G2/logs/cb_*.err | sort -u  # MUST be '2 slot(s), 460 mapped tokens'"
echo "  grep -h 'Atom template'   $G2/logs/cb_*.err | sort -u  # MUST be '130 atoms matched across 6 residue mappings'"
echo "  grep -h 'Contact map:'    $G2/logs/cb_*.err | sort -u  # MUST be '1 in-contact, ... 0 unmapped'"
echo "  # 460 tokens (206 RNA + 254 protein), NOT the 454 of the other gen2 arms -- the CRIT-B pin"
echo "  # carries the extra 151-156 bulge run.  454 here would mean the wrong template CIF."
echo "  # The 'Both template_cif and template_csv_files' WARNING is expected and harmless: our CIF"
echo "  # already carries BOTH chains."
