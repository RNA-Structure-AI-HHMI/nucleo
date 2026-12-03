"""Closure-stable threading screen for the 160 new pose-hedge arm predictions.
Reuses screen_pool.screen_one (Gauss linking, both protein chains). Writes
strategy_posehedge/results/threading_new.tsv = arm,seed,sample,verdict.
"""
from __future__ import annotations
import glob, os, re, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from screen_pool import screen_one

ROOT = "$NUCLEO_REPO/projects/CAMPAIGN/strategy_posehedge"
ARMS = ["epitope_d", "epitope_b", "shifted_reg", "contact_free"]


def one(p):
    arm = p.split("/fleet_outputs/")[1].split("/")[0]
    seed = re.search(r"seed_(\d+)", p).group(1)
    samp = re.search(r"sample_(\d+)\.pdb", p).group(1)
    try:
        out = screen_one(p)
        res = out[1] if isinstance(out, tuple) else out
        thr = res["A"].get("threads") or res["B"].get("threads")
        v = "THREAD" if thr else "CLEAN"
    except Exception as e:
        v = f"ERR:{type(e).__name__}"
    return (arm, seed, samp, v)


def main():
    preds = []
    for arm in ARMS:
        preds += sorted(glob.glob(f"{ROOT}/fleet_outputs/{arm}/*/seed_*/predictions/*_sample_*.pdb"))
    print(f"screening {len(preds)} new preds")
    rows = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for r in ex.map(one, preds):
            rows.append(r)
    op = f"{ROOT}/results/threading_new.tsv"
    os.makedirs(os.path.dirname(op), exist_ok=True)
    with open(op, "w") as f:
        f.write("arm\tseed\tsample\tverdict\n")
        for r in sorted(rows):
            f.write("\t".join(r) + "\n")
    from collections import Counter
    for arm in ARMS:
        c = Counter(r[3] for r in rows if r[0] == arm)
        print(f"  {arm:13s} CLEAN={c.get('CLEAN',0)}/{sum(c.values())}  {dict(c)}")
    print(f"wrote {op}")


if __name__ == "__main__":
    main()
