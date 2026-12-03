"""Stage the hedged top-5 raw PDBs for the build pipeline."""
import csv, os, shutil
ROOT = "$NUCLEO_REPO/projects/CAMPAIGN"
TOP5 = f"{ROOT}/strategy_posehedge/results/hedged_top5.tsv"
STG = f"{ROOT}/strategy_posehedge/staging"
os.makedirs(STG, exist_ok=True)
for r in csv.DictReader(open(TOP5), delimiter="\t"):
    dst = f"{STG}/rank_{int(r['rank']):02d}_raw.pdb"
    shutil.copy(r["path"], dst)
    print(f"rank {r['rank']} [{r['family']}] anchor {r['anchor']} -> {dst}")
