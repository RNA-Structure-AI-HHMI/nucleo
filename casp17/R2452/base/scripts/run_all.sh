#!/bin/bash
# R2452 end-to-end analysis, from a finished fleet pool to the QC'd bundles + review package.
# Prediction itself is lsf/submit_all.sh (GPU); everything here is CPU.
set -euo pipefail
eval "$(mamba shell hook --shell bash)"; mamba activate nucleo
REPO=$NUCLEO_REPO
P=$REPO/projects/CAMPAIGN
cd $REPO

echo "### 0. validate every detector on the reference structures BEFORE the pool"
python3 $P/scripts/hdv_reference_geometry.py $P/templates/cif/{1DRZ,1CX0,1VC7,1SJ3,4PRF}.cif \
  | tee $P/research/hdv_reference_geometry.txt
python3 $P/scripts/exact_metrics.py --preset hdv $P/templates/cif/{1DRZ,1CX0,1VC7,1SJ3,4PRF}.cif \
  | tee $P/research/exact_detector_validation.txt

echo "### 1. ingest the pool"
python3 $P/scripts/ingest_pool.py $P/pool $P/pool.tsv | tee $P/pool_ingest.log

echo "### 2. EXACT metrics (DSSR cWW / DSSR A-minor / measured catalytic H-bond). No proxies."
python3 $P/scripts/exact_metrics.py --pool $P/pool.tsv --out $P/exact_metrics.tsv

echo "### 3. supporting analyses"
python3 $P/scripts/covariation.py            | tee $P/research/covariation_full.txt
python3 $P/scripts/published_register.py     | tee $P/research/published_register.txt
python3 $P/scripts/p11_register_scan.py --pool $P/pool.tsv | tee $P/research/p11_register_scan.txt

echo "### 4. BASE — frozen policy, re0512 fleet ONLY (exact_balanced postdates the freeze)"
python3 $P/scripts/select_exact.py --base --pool $P/pool.tsv --exact $P/exact_metrics.tsv \
  --out $P/picks/base
python3 $P/scripts/finalize_bundle.py --bundle $P/picks/base --out $P/picks/base_final \
  --iters 20,40,60,80,100,500,2000 | tee $P/picks/base_finalize.log

echo "### 5. EXPERT — relax a SUPERSET, then select on the POST-RELAX exact metrics (INV-65/72)"
python3 $P/scripts/select_exact.py --stage --pool $P/pool.tsv --exact $P/exact_metrics.tsv \
  --out $P/picks/_exact_superset
python3 $P/scripts/finalize_bundle.py --bundle $P/picks/_exact_superset \
  --out $P/picks/_exact_superset_relaxed --iters 20,100,500,2000
python3 $P/scripts/select_exact.py --pick --relaxed $P/picks/_exact_superset_relaxed \
  --stage-src $P/picks/_exact_superset/source.tsv \
  --template $P/templates/multi_core.templates.csv --out $P/picks/expert | tee $P/selection.log
rm -rf $P/picks/expert_final && mkdir -p $P/picks/expert_final
cp $P/picks/expert/rank_*.pdb $P/picks/expert/manifest.tsv $P/picks/expert_final/

echo "### 6. audit every number in RESULT.md against the shipped files"
python3 $P/scripts/audit_claims.py

echo "### 7. deliverables"
python3 $P/scripts/build_viz.py
cp $REPO/scripts/verify_cxc.py $P/expert_review/viz/
python3 $REPO/scripts/verify_cxc.py $P/expert_review/viz
python3 $P/scripts/build_expert_review_html.py
python3 $P/scripts/build_expert_review_pdf.py

echo
echo "### 8. OST stereochemistry — SEPARATE ENV, run separately:"
echo "  mamba activate nucleo_ost"
echo "  for b in base_final expert_final; do ost $P/scripts/qc_bundle.py $P/picks/\$b; done"
