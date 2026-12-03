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

"""stack_faces: tight-shell stacking partners on each face of a ligand or base.

A pocket that "surrounds" or "sandwiches" something is about stacking faces, not pairing edges. DSSR decides
what stacks (overlap-based); geometry assigns each partner to a face by the sign of its ring-centroid offset
along the target's ring normal. DSSR stack columns are long, so only members within --shell (default 7 A)
along the normal are kept, and a face counts as stacked when its nearest member's ring centroid is within
--near (default 4.6 A) of the target's.

The target is `CHAIN:NUM` or a residue name that occurs once. Its ring is --ring-atoms (required for a
ligand) or, for a nucleotide, the base ring. DSSR only annotates nucleotides and nucleotide-like ligands, and
leaves stacking inside stems out of its stack list: when DSSR does not mention the target at all the row is
NA (not 0), and a base inside a stem shows only its non-stem stacks.

Per structure: dssr_sees, above / below (partner:centroid distance, nearest first), n_above, n_below,
near_above, near_below (A), sandwich (both faces stacked; NA when DSSR does not see the target).

Usage:
  python stack_faces.py model.pdb --target GTP --ring-atoms N9,C8,N7,C5,C6,N1,C2,N3,C4
  python stack_faces.py --pool pool.tsv --target A:24 --out faces.tsv
"""

from __future__ import annotations
import argparse, os, re, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gates"))
import _structure as S


def measure(path, target="", ring_atoms=None, shell=7.0, near=4.6):
    """The stacking partners within the tight shell on each face of the target ring (above, below), with
    counts, near-contact counts and whether the ring is sandwiched; DSSR's view beside it.
    """
    res = S.read(path)
    t = S.pick_one(res, target)
    names = ring_atoms or (S.base_ring(t) if t.kind == "nuc" else None)
    if not names:
        raise ValueError(f"{t.label()} is not a nucleotide: give --ring-atoms")
    tc, tn = S.ring_plane(t.atoms, names)
    if tc is None:
        raise ValueError(f"{t.label()}: fewer than 3 of the ring atoms {names}")
    txt = S.run_dssr(path)
    na = {
        "dssr_sees": 0,
        "above": "NA",
        "below": "NA",
        "n_above": None,
        "n_below": None,
        "near_above": None,
        "near_below": None,
        "sandwich": None,
    }
    if not re.search(rf"(?<![\w.]){re.escape(t.chain)}\.{re.escape(t.name)}/?{t.num}(?![\d\w])", txt):
        return na
    by_key = {r.key: r for r in res}
    members = set()
    for col in S.dssr_stacks(txt):
        keys = [(c, n) for c, _, n in col]
        if t.key in keys:
            members.update(k for k in keys if k != t.key)
    faces = {"above": [], "below": []}
    for k in members:
        r = by_key.get(k)
        if r is None:
            continue
        c, _ = S.ring_plane(r.atoms, S.base_ring(r))
        if c is None:
            continue
        z = float(np.dot(c - tc, tn))
        if abs(z) > shell:
            continue
        faces["above" if z > 0 else "below"].append((float(np.linalg.norm(c - tc)), r.label()))
    out = {"dssr_sees": 1}
    for f, v in faces.items():
        v.sort()
        out[f] = ",".join(f"{lab}:{d:.1f}" for d, lab in v) or "-"
        out[f"n_{f}"] = len(v)
        out[f"near_{f}"] = v[0][0] if v else None
    out["sandwich"] = int(all(out[f"near_{f}"] is not None and out[f"near_{f}"] <= near for f in faces))
    return {**na, **out}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_io_args(ap)
    ap.add_argument("--target", required=True, help="CHAIN:NUM, or a residue name that occurs once")
    ap.add_argument("--ring-atoms", help="comma-separated ring atom names of the target (required for a ligand)")
    ap.add_argument("--shell", type=float, default=7.0, help="max offset along the ring normal (A)")
    ap.add_argument("--near", type=float, default=4.6, help="nearest-member distance for a stacked face (A)")
    a = ap.parse_args()
    ring = tuple(a.ring_atoms.split(",")) if a.ring_atoms else None
    rows = S.run_all(measure, S.inputs(a), a.workers, target=a.target, ring_atoms=ring, shell=a.shell, near=a.near)
    S.write_tsv(rows, a.out)


if __name__ == "__main__":
    main()
