#!/bin/bash
# Phenix clashscore per A2445 ensemble model -> ensemble/phenix_qc.tsv
# (complementary to OST GetClashes: Reduce adds H, counts >=0.4 A overlaps).
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
FINAL="${1:-$PROJ/ensemble/final}"
PX=$PHENIX_HOME/bin/phenix.clashscore
OUT="${OUT:-$(dirname "$FINAL")/phenix_qc.tsv}"
printf "model\tclashscore\n" > "$OUT"
for f in "$FINAL"/model_*.pdb; do
  cs=$($PX "$f" 2>/dev/null | grep -oE "clashscore = [0-9.]+" | tail -1 | awk '{print $3}')
  printf "%s\t%s\n" "$(basename "$f")" "${cs:-ERROR}" | tee -a "$OUT"
done
echo "-> $OUT"
