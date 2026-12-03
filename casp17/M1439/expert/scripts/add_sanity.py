#!/usr/bin/env python
"""Add a physical-sanity gate to the shortlist.

Motivation (found 2026-07-27): the pool's ONLY B_pass model earns the DSSR tHS A153-C180
call from atoms that are 0.63 A apart -- a fused-atom artifact, not a base pair. Any
criterion satisfied by overlapping atoms is a scoring false positive, so every shortlist
row gets an explicit clash count.

Columns added (RNA heavy atoms only, residue index separation >= 2 so covalent/stacked
neighbours are excluded):
  clash_n_lt22  # nonbonded heavy-atom pairs < 2.2 A -- INFORMATIONAL ONLY. The pool is raw
                # un-relaxed diffusion output: the delivered (OpenMM-relaxed) v1 rank_01 scores
                # 0 here, every raw pool sample scores 24-169. It is not a discriminator; it is
                # the reason CRITERIA.md step 5 makes OpenMM relax mandatory before shipping.
  clash_min     # the single worst such distance (A)
  motif_min_B   # min heavy-atom distance A152/A153 <-> G83/C180  (must be >= ~2.4 A to be real)
  motif_min_A   # min heavy-atom distance LOOP <-> P7_HEADLINE
  sane          # MOTIF-LOCAL gate: 1 if motif_min_A >= 2.4 and motif_min_B >= 2.4, i.e. neither
                # criterion is being satisfied by atoms fused on top of each other.
"""
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import score_expert_r2 as S

SL = ("$NUCLEO_REPO/projects/CAMPAIGN/"
      "iterations/iter04_expert_r2/work/score/pool_shortlist.tsv")


def sanity(path):
    rna, resn, _p, _pr = S.load(path)
    xyz, own = [], []
    for r, at in rna.items():
        for v in at.values():
            xyz.append(v)
            own.append(r)
    xyz, own = np.array(xyz), np.array(own)
    pairs = cKDTree(xyz).query_pairs(2.2, output_type="ndarray")
    sep = np.abs(own[pairs[:, 0]] - own[pairs[:, 1]]) >= 2 if len(pairs) else np.zeros(0, bool)
    sel = pairs[sep] if len(pairs) else pairs
    d = (np.linalg.norm(xyz[sel[:, 0]] - xyz[sel[:, 1]], axis=1) if len(sel)
         else np.array([np.inf]))

    def mind(setA, setB):
        A = np.array([v for i in setA if i in rna for v in rna[i].values()])
        B = np.array([v for j in setB if j in rna for v in rna[j].values()])
        if not len(A) or not len(B):
            return float("nan")
        return float(np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)).min())

    mb = mind({152, 153}, set(S.B_TARGET))
    ma = mind(S.LOOP, S.P7_HEADLINE)
    return {"clash_n_lt22": int(len(sel)), "clash_min": float(d.min()),
            "motif_min_B": mb, "motif_min_A": ma,
            "sane": bool(mb >= 2.4 and ma >= 2.4)}


def work(r):
    try:
        r.update(sanity(r["file"]))
    except Exception as e:
        r["sane_err"] = f"{type(e).__name__}: {e}"
    return r


def main():
    rows = list(csv.DictReader(open(SL), delimiter="\t"))
    with Pool(16) as p:
        rows = p.map(work, rows, chunksize=8)
    cols = list(rows[0].keys())
    order = ["useful", "sane", "clash_n_lt22", "clash_min", "motif_min_A", "motif_min_B"]
    cols = order + [c for c in cols if c not in order]
    with open(SL, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(S.fmt(r.get(c)) for c in cols) + "\n")
    print("sane =", sum(1 for r in rows if r["sane"]), "/", len(rows))


if __name__ == "__main__":
    main()
