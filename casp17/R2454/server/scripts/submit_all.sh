#!/bin/bash
# Submit the three fleet arms for the coupled R2453/R2454 BCL2 rG4 pair.
#   R2454_regA — the single available register (tract2 forced to 8-10 by 11A)
#   R2453_regA — tract3 = G13-G14-G15, spare G16 at the 3'-face exit
#   R2453_regB — tract3 = G14-G15-G16, spare G13 at the 5'-face entry
# Queue fallback order per repo convention: h200 -> h100 -> a100 -> l4.
set -u

PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
LOGS="$PROJ/logs"
mkdir -p "$LOGS"

QUEUE="${QUEUE:-gpu_h200}"
N_SAMPLE="${N_SAMPLE:-15}"
# NB seeds are NOT passed via -env: LSF's -env parser splits on commas, so a
# comma-separated seed list is "Invalid syntax for option -env". Seeds are set
# inside single_arm.sh instead (SEEDS_UNDERSCORE is translated there).
SEEDS_U="${SEEDS_U:-101_202_303}"
SPEC="${SPEC:-calibrated_20260424_re0512_msa_both}"
ARMS="${ARMS:-R2454_regA R2453_regA R2453_regB}"

for ARM in $ARMS; do
  bsub \
       -q "$QUEUE" \
       -gpu "num=1" \
       -n 12 \
       -W 8:00 \
       -J "bcl2_${SPEC:0:10}_${ARM}" \
       -o "$LOGS/${SPEC:0:10}_${ARM}.out" \
       -e "$LOGS/${SPEC:0:10}_${ARM}.err" \
       -env "all, ARM=${ARM}, N_SAMPLE=${N_SAMPLE}, SEEDS_U=${SEEDS_U}, SPEC=${SPEC}" \
       < "$PROJ/scripts/single_arm.sh"
  echo "submitted $ARM ($SPEC) to $QUEUE"
  sleep 5
done

bjobs -w 2>/dev/null | head -20
