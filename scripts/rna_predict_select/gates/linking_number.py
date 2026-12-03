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

"""linking_number: topological threading between rings and arms (GATE-08).

A chain passing through the loop enclosed by another is a modelling artefact that pLDDT, compactness, pairing
and clash metrics cannot see: linked cycles cannot be assembled from strands that fold and then associate.
Each --ring selection is closed into a pseudo-cycle by joining its last C1' to its first (a hairpin closed by
its stem, a circular RNA, a protein-bound ring); each --arm stays an open C1' trace. The Gauss linking
integral between two curves,

    Lk = 1/(4 pi) sum_i sum_j (r_i - r_j) . (dr_i x dr_j) / |r_i - r_j|^3,

is an integer for two closed curves (0 unlinked, |Lk| >= 1 linked) and near-integral for pseudo-closed ones.
Read |Lk| > 0.5 as threaded and |Lk| < 0.25 as clean; between is borderline. For a ring against an open arm
the value is not quantised; treat it the same way, and compute on relaxed coordinates (GATE-08).

Per structure: max_abs_lk, verdict (threaded / borderline / clean), and lk per pair (`ring1~arm1:0.02`).

Usage:
  python linking_number.py model.pdb --ring A:1-25 --ring B:1-25
  python linking_number.py --pool pool.tsv --ring A --arm B:40-60 --out lk.tsv
"""

from __future__ import annotations
import argparse, itertools, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _structure as S


def gauss_lk(A, B, close_a=True, close_b=True):
    """Discrete Gauss linking integral between two polylines (closed when close_* is set)."""
    if close_a:
        A = np.vstack([A, A[:1]])
    if close_b:
        B = np.vstack([B, B[:1]])
    dA, dB = np.diff(A, axis=0), np.diff(B, axis=0)
    mA, mB = (A[1:] + A[:-1]) / 2, (B[1:] + B[:-1]) / 2
    r = mA[:, None, :] - mB[None, :, :]
    d3 = np.linalg.norm(r, axis=-1) ** 3
    cross = np.cross(dA[:, None, :], dB[None, :, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.einsum("ijk,ijk->ij", r, cross) / d3
    return float(np.nansum(terms) / (4 * np.pi))


def measure(path, rings=(), arms=()):
    """The Gauss linking number of every ring with every other curve: the largest |Lk|, the verdict and the
    per-pair values.
    """
    res = S.read(path)
    curves = []
    for kind, specs in (("ring", rings), ("arm", arms)):
        for i, spec in enumerate(specs, 1):
            P = S.c1(S.select(res, spec, ("nuc",)))
            if len(P) < 3:
                raise ValueError(f"{kind} {spec}: fewer than 3 C1' atoms")
            curves.append((f"{kind}{i}", kind == "ring", P))
    out, best = [], 0.0
    for (na, ca, A), (nb, cb, B) in itertools.combinations(curves, 2):
        if not (ca or cb):
            continue  # two open arms: no linking to measure
        lk = gauss_lk(A, B, ca, cb)
        best = max(best, abs(lk))
        out.append(f"{na}~{nb}:{lk:.3f}")
    verdict = "threaded" if best > 0.5 else ("clean" if best < 0.25 else "borderline")
    return {"max_abs_lk": best, "verdict": verdict, "lk": ";".join(out)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_io_args(ap)
    ap.add_argument("--ring", action="append", default=[], help="selection closed into a cycle; repeat")
    ap.add_argument("--arm", action="append", default=[], help="selection kept as an open trace; repeat")
    a = ap.parse_args()
    if not a.ring or len(a.ring) + len(a.arm) < 2:
        sys.exit("ERROR: give at least one --ring and one more --ring or --arm")
    rows = S.run_all(measure, S.inputs(a), a.workers, rings=a.ring, arms=a.arm)
    S.write_tsv(rows, a.out)


if __name__ == "__main__":
    main()
