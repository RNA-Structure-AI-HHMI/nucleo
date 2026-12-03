"""Re-screen the gated-clean pool for arm-through-arm linking (the defect that put a
catenane in rank_03), then pick a clean D_epitope replacement keeping ranks 1,2,4,5.
"""
from __future__ import annotations
import csv, os, sys
import numpy as np
import gemmi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from threadlib import linking_number
from posehedge_rerank import load_threading, family, CELLMAP  # reuse joins

ROOT = "$NUCLEO_REPO/projects/CAMPAIGN"
MASTER = f"{ROOT}/strategy_posehedge/results/master_scores.tsv"
ARM1, ARM2 = (57, 79), (194, 216)


def arm_link(pdb):
    m = gemmi.read_structure(pdb)[0]
    c1 = {}
    a1h, a2h = [], []
    for ch in m:
        if ch.name != "C":
            continue
        for r in ch:
            for a in r:
                if a.element.is_hydrogen:
                    continue
                p = [a.pos.x, a.pos.y, a.pos.z]
                if ARM1[0] <= r.seqid.num <= ARM1[1]:
                    a1h.append(p)
                    if a.name == "C1'": c1.setdefault("1", []).append(p)
                elif ARM2[0] <= r.seqid.num <= ARM2[1]:
                    a2h.append(p)
                    if a.name == "C1'": c1.setdefault("2", []).append(p)
    t1 = np.array(c1["1"]); t2 = np.array(c1["2"])
    lk = abs(linking_number(np.vstack([t1, t1[0:1]]), np.vstack([t2, t2[0:1]])))
    A1, A2 = np.array(a1h), np.array(a2h)
    dmin = float(np.linalg.norm(A1[:, None] - A2[None], axis=-1).min())
    near = int((np.linalg.norm(A1[:, None] - A2[None], axis=-1) < 4.0).sum())
    return round(lk, 2), round(dmin, 2), near


def main():
    rows = list(csv.DictReader(open(MASTER), delimiter="\t"))
    thr = load_threading()
    pool = []
    for r in rows:
        r["verdict"] = thr.get((r["source"], r["seed"], r["sample"]), "?")
        if r["verdict"] != "CLEAN":
            continue
        if not (float(r["dock_sym"]) <= 15 and 165 <= float(r["angle"]) <= 195):
            continue
        pool.append(r)

    # how common is arm-linking across the clean pool?
    linked = 0; checked = 0
    cand = []
    for r in pool:
        try:
            lk, dmin, near = arm_link(r["path"])
        except Exception:
            continue
        checked += 1
        r["armLk"], r["armMin"], r["armNear"] = lk, dmin, near
        if lk >= 1:
            linked += 1
        if family(r) == "D_epitope":
            cand.append(r)
    print(f"arm-through-arm linking across clean pool: {linked}/{checked} models are LINKED "
          f"({100*linked/checked:.0f}%) -- a real prevalence, gate was missing it")

    # clean D_epitope replacements: unlinked, well-separated arms, ranked by gpde - 0.1*E_biv
    cur = ("epitope_d", "6003", "1")  # the catenane we are replacing
    ok = [r for r in cand if r["armLk"] == 0 and r["armMin"] >= 8
          and (r["source"], r["seed"], r["sample"]) != cur]
    ok.sort(key=lambda r: float(r["gpde"]) - 0.10 * float(r["E_biv"]))
    print(f"\nclean arm-unlinked D_epitope candidates (armMin>=8 A): {len(ok)}")
    print(f"{'source':12s}{'seed':6s}{'smp':4s}{'gpde':>6s}{'E_biv':>6s}{'anchor':>7s}"
          f"{'armLk':>6s}{'armMin':>8s}{'armNear':>8s}")
    for r in ok[:8]:
        print(f"{r['source']:12s}{r['seed']:6s}{r['sample']:4s}{float(r['gpde']):6.2f}"
              f"{float(r['E_biv']):6.1f}{float(r['anchor']):7.1f}{r['armLk']:6.1f}"
              f"{r['armMin']:8.1f}{r['armNear']:8d}")
    best = ok[0]
    print(f"\n==> replacement for rank_03: {best['source']} seed {best['seed']} sample {best['sample']}")
    print(f"    {best['path']}")
    open(f"{ROOT}/strategy_posehedge/results/rank03_replacement.txt", "w").write(best["path"] + "\n")


if __name__ == "__main__":
    main()
