#!/bin/bash
# Phenix clashscore on both final bundles (the SUBMITTED coordinates).
PX=$PHENIX_HOME/bin/phenix.clashscore
for bundle in base_final srv_final; do
  echo "=== $bundle ==="
  for i in 01 02 03 04 05; do
    cs=$($PX picks/$bundle/rank_$i.pdb 2>/dev/null | grep -oE "clashscore = [0-9.]+" | tail -1 | awk '{print $3}')
    printf "  rank_%s  clashscore = %s\n" "$i" "${cs:-ERROR}"
  done
done
