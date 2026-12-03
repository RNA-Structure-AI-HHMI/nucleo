"""Unified master scoring for the pose-hedge re-rank (review item R9: one orchestrator).

Pools the original 150 single-stage AHS preds + the 160 new alternative-pose arms, and
for each computes -- with the SAME code path -- geometry (breaks/dock_sym/angle/anchor;
select_ahs.geom), confidence (gpde/iptm/pLDDT), and the validated affinity score
(basic-patch salt-bridge E + burial B). Writes master_scores.tsv. Threading is joined
separately (screen_posehedge_threading.py + the original pool_threading_screen.tsv).
"""
from __future__ import annotations
import glob, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, "$NUCLEO_REPO/projects/CAMPAIGN/scripts")
from select_ahs import geom            # noqa: reuse exact geometry metric
from affinity_score import score as affinity  # noqa

SRC = "$NUCLEO_REPO/projects/CAMPAIGN/fleet_outputs_ahs_prod"
NEW = "$NUCLEO_REPO/projects/CAMPAIGN/strategy_posehedge/fleet_outputs"
OUT = "$NUCLEO_REPO/projects/CAMPAIGN/strategy_posehedge/results/master_scores.tsv"


def label(p):
    if "/fleet_outputs_ahs_prod/" in p:
        cell = p.split("/fleet_outputs_ahs_prod/")[1].split("/")[0]  # a_msa0..b_msa1
        var = "cond_a" if cell.startswith("a") else "cond_b"
        return var + ("_msa" if cell.endswith("1") else ""), "single"
    arm = p.split("/fleet_outputs/")[1].split("/")[0]
    return arm, "arm"


def conf(p):
    jf = p.replace("_sample_", "_summary_confidence_sample_").replace(".pdb", ".json")
    try:
        j = json.load(open(jf))
        cpi = j.get("chain_pair_iptm")
        iptm = float(np.mean([v for row in cpi for v in row])) if isinstance(cpi, list) else float(j.get("iptm", "nan"))
        return float(j["plddt"]), float(j["gpde"]), iptm
    except Exception:
        return float("nan"), float("nan"), float("nan")


def one(p):
    src, kind = label(p)
    seed = re.search(r"seed_(\d+)", p).group(1)
    samp = re.search(r"sample_(\d+)\.pdb", p).group(1)
    plddt, gpde, iptm = conf(p)
    g = geom(p)
    a = affinity(p)
    return {"source": src, "kind": kind, "seed": seed, "sample": samp,
            "gpde": gpde, "iptm": iptm, "plddt": plddt,
            "breaks": g["breaks"], "dock_sym": g["dock_sym"], "angle": g["angle"],
            "anchor": g["anchor"], "E_A": a["E_A"], "E_B": a["E_B"],
            "E_biv": a["E_bivalent"], "B": a["B_total"], "path": p}


def main():
    preds = sorted(glob.glob(f"{SRC}/*/*/seed_*/predictions/*_sample_*.pdb")) + \
            sorted(glob.glob(f"{NEW}/*/*/seed_*/predictions/*_sample_*.pdb"))
    print(f"scoring {len(preds)} preds")
    with ProcessPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(one, preds))
    cols = ["source", "kind", "seed", "sample", "gpde", "iptm", "plddt", "breaks",
            "dock_sym", "angle", "anchor", "E_A", "E_B", "E_biv", "B", "path"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
    # quick per-source summary
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[r["source"]].append(r)
    print(f"\n{'source':14s}{'n':>4s}{'gpde':>7s}{'E_biv':>7s}{'anchor':>8s}{'dsym_ok':>8s}")
    for s, rs in sorted(agg.items()):
        gp = np.nanmean([r["gpde"] for r in rs])
        eb = np.nanmean([r["E_biv"] for r in rs])
        an = np.nanmedian([r["anchor"] for r in rs])
        dk = np.mean([(not np.isnan(r["dock_sym"]) and r["dock_sym"] <= 15 and 165 <= r["angle"] <= 195) for r in rs])
        print(f"{s:14s}{len(rs):4d}{gp:7.3f}{eb:7.2f}{an:8.2f}{dk:8.2f}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
