#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""assembly_metrics: compactness and inter-domain docking gate for multi-domain RNAs (GATE-05).

Nucleo folds domains but does not reliably dock them: a model can be two well-folded lobes on a linker, and
clash and stereochemistry gates are easier to pass the more extended it is. Per structure, over nucleotide C1'
atoms:

  n_nt, rg         nucleotide count and radius of gyration (A)
  rg_ratio         rg / (5.5 * n_nt^(1/3)), the compact-RNA expectation; PLAYBOOK GATE-05 band 0.82-1.01,
                   to be calibrated on an experimental member of the family where one exists
  straight_len     longest run of consecutive C1' (within one chain) whose end-to-end / contour length is
                   >= --straight (default 0.90), at least 8 nt (0: none); an extended rod no folded RNA adopts
  straight_from, straight_to, straight_r   that run's first and last residue and its ratio
  for every pair of --domain selections (d1, d2, ...):
  contacts_<i>_<j> C1'-C1' pairs within --contact (default 12 A) between the two domains
  min_<i>_<j>      closest C1'-C1' distance between them (A)
  sep_<i>_<j>      distance between the two domains' C1' centroids (A)

Domains are residue selections in the file's numbering (`A:17-101`, `A:133-198`, or a whole chain `B`).

Usage:
  python assembly_metrics.py model.pdb --domain A:17-101 --domain A:133-198 [--out assembly.tsv]
  python assembly_metrics.py --pool pool.tsv --domain A --domain B --out assembly.tsv
"""

from __future__ import annotations
import argparse, itertools, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _structure as S


def longest_straight(pts, minlen=8, thresh=0.90):
    """(length, start, end, ratio) of the longest run with end-to-end / contour >= thresh; O(n^2)."""
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(step)])
    best = (0, None, None, float("nan"))
    for i in range(len(pts) - minlen):
        r = np.linalg.norm(pts[i + minlen :] - pts[i], axis=1) / np.maximum(cum[i + minlen :] - cum[i], 1e-9)
        ok = np.nonzero(r >= thresh)[0]
        if len(ok) and minlen + ok[-1] + 1 > best[0]:
            k = ok[-1]
            best = (minlen + k + 1, i, i + minlen + k, float(r[k]))
    return best


def measure(path, domains=(), contact=12.0, straight=0.90):
    """The compactness and docking columns of one structure (n_nt, rg, rg_ratio, the longest straight run, and per
    domain pair the separation, closest approach and contact count).
    """
    res = S.read(path)
    P = S.c1([r for r in res if r.kind == "nuc"])
    if len(P) < 3:
        raise ValueError("fewer than 3 nucleotides with C1'")
    out = {
        "n_nt": len(P),
        "rg": S.rg(P),
        "rg_ratio": S.rg(P) / S.expected_rg(len(P)),
        "straight_len": 0,
        "straight_from": None,
        "straight_to": None,
        "straight_r": float("nan"),
    }
    for ch in S.chain_ids(res, ("nuc",)):
        rr = [r for r in S.chain_residues(res, ch) if "C1'" in r.atoms]
        L, i, j, ratio = longest_straight(S.c1(rr), thresh=straight)
        if L > out["straight_len"]:
            out.update(straight_len=L, straight_from=rr[i].label(), straight_to=rr[j].label(), straight_r=ratio)
    D = [S.c1(S.select(res, d, ("nuc",))) for d in domains]
    for (i, A), (j, B) in itertools.combinations(enumerate(D, 1), 2):
        out[f"contacts_{i}_{j}"] = S.n_pairs_within(A, B, contact)
        out[f"min_{i}_{j}"] = S.min_dist(A, B)[0]
        out[f"sep_{i}_{j}"] = float(np.linalg.norm(A.mean(0) - B.mean(0)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_io_args(ap)
    ap.add_argument(
        "--domain",
        action="append",
        default=[],
        help="residue selection of one domain; repeat (two or more for contact columns)",
    )
    ap.add_argument("--contact", type=float, default=12.0, help="C1'-C1' domain contact cutoff (A)")
    ap.add_argument("--straight", type=float, default=0.90, help="end-to-end / contour ratio of a straight run")
    a = ap.parse_args()
    if len(a.domain) == 1:
        sys.exit("ERROR: give two or more --domain selections, or none for Rg only")
    rows = S.run_all(measure, S.inputs(a), a.workers, domains=a.domain, contact=a.contact, straight=a.straight)
    S.write_tsv(rows, a.out)


if __name__ == "__main__":
    main()
