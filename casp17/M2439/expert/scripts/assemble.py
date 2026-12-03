#!/usr/bin/env python
"""Assemble the iter04 review bundle + the CASP single-PDB from a list of picks.

Picks are given as (slot, source_path, chain_map). chain_map relabels our model chains to the
builder's expectation (A = RNA, B = protein); pass None if the file is already A/B.
Writes review_package/models/model_0N.pdb and stages work/casp_in/rank_0N.pdb for build_casp_m1439.py.
Every metric in metrics.tsv is recomputed HERE, on the exact files being shipped.
"""
import csv, json, os, shutil, subprocess, sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORER = f"{BASE}/work/score/score_expert_r2.py"
V1 = "$NUCLEO_REPO/projects/CAMPAIGN/expert_review/models"
REL = f"{BASE}/work/select/relaxed"


def stage(picks):
    md = f"{BASE}/review_package/models"
    cd = f"{BASE}/work/casp_in"
    for d in (md, cd):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
    for slot, src, cmap in picks:
        assert os.path.exists(src), f"missing {src}"
        out = f"{md}/model_{slot:02d}.pdb"
        with open(src) as fh, open(out, "w") as o:
            for l in fh:
                if l.startswith(("ATOM", "HETATM")) and cmap and l[21] in cmap:
                    l = l[:21] + cmap[l[21]] + l[22:]
                o.write(l)
        shutil.copy(out, f"{cd}/rank_{slot:02d}.pdb")
    return md, cd


def score(md, out_tsv):
    subprocess.run([sys.executable, SCORER, md, "--nproc", "6", "--tsv", out_tsv],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return list(csv.DictReader(open(out_tsv), delimiter="\t"))


if __name__ == "__main__":
    picks = json.load(open(sys.argv[1]))
    p = [(e["slot"], e["src"], e.get("cmap")) for e in picks]
    md, cd = stage(p)
    rows = score(md, f"{BASE}/review_package/metrics.tsv")
    print(f"staged {len(p)} models -> {md}")
    for r in sorted(rows, key=lambda x: x["model"]):
        def f(k, d=99.0):
            try:
                return float(r[k])
            except Exception:
                return d
        ex = "153|83.180" in (r.get("B_amini_calls") or "")
        print(f"  {r['model']}: A={r['A_pass']} stack={r['B_stack']} exact={ex} "
              f"core={f('C_core_rmsd'):.2f} P1={r['C_p1_intact']} "
              f"p91={f('D_p91_min_dist'):.2f} p61={f('D_p61_min_dist'):.2f} r261={f('D_r261_min_dist'):.1f}")
