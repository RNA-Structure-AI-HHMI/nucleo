#!/usr/bin/env python3
"""BASE (frozen policy) top-5 selection: rank the frozen fleet_0424 pool by pLDDT and
apply a SINGLE deterministic ligand-validity gate -- min_lig_dist >= 1.5 A, rejecting
buried/threaded ligands the relax cannot fix. No templates, no graft, no hand-curation
(all frozen-legal). Writes base_top5/manifest.tsv + copies the 5 raw picks.

All 5 picks come from ckpt A2_complex_tpl purely because A2 pLDDT (~68-70) dominates A1
(~49-55); no per-checkpoint cap binds. The gate rejects several higher-pLDDT A2 samples
with buried ligands (e.g. plddt 70.3 / min_lig_dist 1.23) in favor of non-buried ones.

Captures an inline step of the M2415 BASE build. Reproduces base_top5/manifest.tsv.

Usage: select_base.py   (reads scores/fleet.csv, which records tag + ckpt + sample)
"""
import os, csv, glob, shutil

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = {"A2": "A2_complex_tpl", "A1": "A1_complex_no_tpl"}
MIN_LIG_DIST_GATE = 1.5

rows = list(csv.DictReader(open(f"{PROJ}/scores/fleet.csv")))
gated = [r for r in rows if float(r["min_lig_dist"]) >= MIN_LIG_DIST_GATE]
gated.sort(key=lambda r: -float(r["plddt"]))
picks = gated[:5]

os.makedirs(f"{PROJ}/base_top5", exist_ok=True)


def source_pdb(r):
    seed = r["tag"].replace("fleet_s", "")
    ckpt = CKPT_DIR[r["ckpt"]]
    direct = (f"{PROJ}/fleet_outputs_fleet_pool_s{seed}/M2415_smoke_contact/{ckpt}"
              f"/M2415/seed_{seed}/predictions/{r['sample']}")
    if os.path.exists(direct):
        return direct
    hits = glob.glob(f"{PROJ}/fleet_outputs_fleet_pool_s{seed}/**/{ckpt}/**/{r['sample']}", recursive=True)
    return hits[0] if hits else direct


with open(f"{PROJ}/base_top5/manifest.tsv", "w") as mf:
    mf.write("rank\tckpt\tplddt\tgpde\tmin_lig_dist\tr1\tsource\n")
    for i, r in enumerate(picks, 1):
        src = source_pdb(r)
        shutil.copy(src, f"{PROJ}/base_top5/rank_{i:02d}_pdb.pdb")
        mf.write(f"{i}\t{r['ckpt']}\t{r['plddt']}\t{r['gpde']}\t{r['min_lig_dist']}\t{r['r1']}\t{src}\n")
        print(f"rank{i}: {r['ckpt']} pLDDT {r['plddt']} min_lig_dist {r['min_lig_dist']}  {r['sample']}")
