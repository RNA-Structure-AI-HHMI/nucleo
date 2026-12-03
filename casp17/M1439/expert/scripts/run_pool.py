#!/usr/bin/env python
"""Run the VALIDATED iter04 scorer (score_expert_r2.py) over an explicit file list.

The scorer itself is imported unchanged so the numbers cannot drift. This adds only:
  * `tag`  -- a unique per-file id (basename collides across pool dirs)
  * `--d5` -- the CRIT-D 5.0 A ("contact", CASP ICS/IPS) columns that CRITERIA.md now makes
              primary; the validated scorer computes 4.0 A only, so the 4.0 A columns are
              relabelled `_strict` in the output and the 5.0 A ones are added alongside.
              Pure heavy-atom geometry, same load() as the scorer.

Usage: run_pool.py <filelist> --tsv out.tsv --json out.json [--nproc N] [--fast] [--d5]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import score_expert_r2 as S


def tag_of(path):
    p = os.path.abspath(path)
    for root, pre in ((("$NUCLEO_REPO/projects/"
                        "20260713_CASP17_M1439/fleet_outputs/"), "v1pool"),
                      (("$NUCLEO_REPO/projects/"
                        "20260723_CASP17_M1439_expert/iterations/"), "exp")):
        if p.startswith(root):
            rest = p[len(root):]
            break
    else:
        rest = p.lstrip("/")
        pre = "other"
    rest = rest.replace(".pdb", "")
    parts = [x for x in rest.split("/") if x not in ("pool", "predictions", "M1439")]
    return pre + ":" + "/".join(parts)


D5_COLS = ["D_p91_c5", "D_p61_c5", "D_both_c5", "D_r261_c5", "D_k269_c5",
           "D_k258_c5", "D_r265_c5", "D_p91_c5_nts", "D_p61_c5_nts",
           "D_r261_c5_nts", "D_k269_c5_nts"]


def d5(path):
    """CRIT-D at the 5.0 A CASP ICS/IPS heavy-atom cutoff (CRITERIA.md primary threshold)."""
    rna, resn, prot, prot_resn = S.load(path)
    xyz, own = [], []
    for r, at in rna.items():
        for v in at.values():
            xyz.append(v)
            own.append(r)
    xyz, own = np.array(xyz), np.array(own)
    pall = np.array([v for at in prot.values() for v in at.values()]) if prot else np.zeros((0, 3))
    out = {}

    def near(mask, patoms, cut=5.0):
        if len(patoms) == 0 or not mask.any():
            return []
        D = np.sqrt(((xyz[mask][:, None] - patoms[None]) ** 2).sum(-1))
        return sorted(set(own[mask][D.min(1) <= cut].tolist()))

    for key, rset in (("D_p91_c5", S.D_P91_RANGE), ("D_p61_c5", S.D_P61_RANGE)):
        nts = near(np.isin(own, list(rset)), pall)
        out[key] = bool(nts)
        out[key + "_nts"] = ",".join(map(str, nts))
    out["D_both_c5"] = bool(out["D_p91_c5"] and out["D_p61_c5"])
    allm = np.ones(len(own), bool)
    for key, (num, _w) in S.PROT_SITES.items():
        sc = [v for (ch, n), at in prot.items() if n == num
              for an, v in at.items() if an not in S.PROT_BB]
        nts = near(allm, np.array(sc) if sc else np.zeros((0, 3)))
        out[key + "_c5"] = bool(nts)
        if key in ("D_r261", "D_k269"):
            out[key + "_c5_nts"] = ",".join(map(str, nts))
    return out


def work(args):
    path, fast, want5 = args
    r = S._work((path, fast))
    r["tag"] = tag_of(path)
    if want5 and "error" not in r:
        try:
            r.update(d5(path))
        except Exception as e:
            r["error5"] = f"{type(e).__name__}: {e}"
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("filelist")
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--json")
    ap.add_argument("--nproc", type=int, default=12)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--d5", action="store_true")
    a = ap.parse_args()

    files = [l.strip() for l in open(a.filelist) if l.strip()]
    jobs = [(f, a.fast, a.d5) for f in files]
    with Pool(a.nproc) as pool:
        rows = pool.map(work, jobs, chunksize=4)

    cols = ["tag"] + S.COLS + (D5_COLS if a.d5 else []) + ["file", "error"]
    with open(a.tsv, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(S.fmt(r.get(c)) for c in cols) + "\n")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    bad = [r for r in rows if "error" in r]
    sys.stderr.write(f"scored {len(rows)}  errors {len(bad)}\n")
    for r in bad[:20]:
        sys.stderr.write(f"ERROR {r['tag']}: {r['error']}\n")


if __name__ == "__main__":
    main()
