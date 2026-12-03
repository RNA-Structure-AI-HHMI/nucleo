"""Finalize the 5 picks with the arm-through-arm linking gate added.
Keep ranks 1,2,4 (verified arm-unlinked). Replace rank_03 (D_epitope catenane) and
rank_05 (snug C_shift) with the best arm-unlinked (Lk=0, armMin>=8) picks of the same
family, excluding existing bundle members. Writes final_picks.tsv.
"""
from __future__ import annotations
import csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from repick_rank03 import arm_link
from posehedge_rerank import load_threading, family

ROOT = "$NUCLEO_REPO/projects/CAMPAIGN"
MASTER = f"{ROOT}/strategy_posehedge/results/master_scores.tsv"

# the current bundle picks (source, seed, sample) -> rank
KEEP = {"1": ("cond_b_msa", "505", "2"), "2": ("cond_b_msa", "404", "0"),
        "4": ("epitope_b", "6008", "1")}
DROP = {("epitope_d", "6003", "1"), ("shifted_reg", "6003", "1")}  # catenane + snug
EXCLUDE = set(KEEP.values()) | DROP


def best(rows, fams, used_seeds):
    cand = []
    for r in rows:
        key = (r["source"], r["seed"], r["sample"])
        if key in EXCLUDE or family(r) not in fams or r["seed"] in used_seeds:
            continue  # distinct-seed for pose diversity
        try:
            lk, dmin, near = arm_link(r["path"])
        except Exception:
            continue
        if lk == 0 and dmin >= 8.0:
            r["armMin"] = dmin
            cand.append(r)
    cand.sort(key=lambda r: float(r["gpde"]) - 0.10 * float(r["E_biv"]))
    return cand


def main():
    rows = list(csv.DictReader(open(MASTER), delimiter="\t"))
    thr = load_threading()
    pool = [r for r in rows
            if thr.get((r["source"], r["seed"], r["sample"]), "?") == "CLEAN"
            and float(r["dock_sym"]) <= 15 and 165 <= float(r["angle"]) <= 195]

    used = {s for _, s, _ in KEEP.values()}            # 505, 404, 6008
    r3 = best(pool, {"D_epitope"}, used)[0]
    used.add(r3["seed"])
    r5 = best(pool, {"C_shift"}, used)[0]

    picks = {"1": KEEP["1"], "2": KEEP["2"], "3": (r3["source"], r3["seed"], r3["sample"]),
             "4": KEEP["4"], "5": (r5["source"], r5["seed"], r5["sample"])}
    by = {(r["source"], r["seed"], r["sample"]): r for r in rows}
    op = f"{ROOT}/strategy_posehedge/results/final_picks.tsv"
    with open(op, "w") as f:
        f.write("rank\tfamily\tsource\tseed\tsample\tgpde\tE_biv\tanchor\tarmMin\tpath\n")
        print(f"{'rank':5s}{'family':11s}{'source':12s}{'seed':6s}{'smp':4s}{'gpde':>6s}"
              f"{'E_biv':>6s}{'anchor':>7s}{'armMin':>8s}  note")
        for rk in "12345":
            key = picks[rk]; r = by[key]
            am = arm_link(r["path"])[1]
            note = "REPLACED (was catenane)" if rk == "3" else ("REPLACED (was snug)" if rk == "5" else "kept")
            f.write(f"{rk}\t{family(r)}\t{r['source']}\t{r['seed']}\t{r['sample']}\t{r['gpde']}\t"
                    f"{r['E_biv']}\t{r['anchor']}\t{am:.1f}\t{r['path']}\n")
            print(f"{rk:5s}{family(r):11s}{r['source']:12s}{r['seed']:6s}{r['sample']:4s}"
                  f"{float(r['gpde']):6.2f}{float(r['E_biv']):6.1f}{float(r['anchor']):7.1f}{am:8.1f}  {note}")
    print(f"\nwrote {op}")


if __name__ == "__main__":
    main()
