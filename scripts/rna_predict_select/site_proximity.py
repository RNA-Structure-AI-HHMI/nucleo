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

"""site_proximity: closest approach between two residue sets (SCO-04).

Pair-only clauses cannot see whether two domains or sites actually pack. For each --pair NAME SEL_A SEL_B
(selections in the file's numbering, e.g. `A:30-34` and `A:150-153`; ligands included), per structure:

  <NAME>_min       closest heavy-atom distance between the two sets (A); under ~3 A is collapse
  <NAME>_closest   the residues that make it (`A:G31~A:A151`)
  <NAME>_n4        heavy-atom pairs within 4 A

Output joins the scored table by pred_id.

Usage:
  python site_proximity.py model.pdb --pair dock A:30-34 A:150-153
  python site_proximity.py --pool pool.tsv --pair dock A:30-34 A:150-153 --pair lid B A:5-9 --out prox.tsv
"""

from __future__ import annotations
import argparse, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gates"))
import _structure as S


def measure(path, pairs=()):
    """Per named pair of selections: the closest heavy-atom distance in A, the two closest residues, and the
    atom pairs within 4 A.
    """
    res = S.read(path)
    out = {}
    for name, sa, sb in pairs:
        A, B = S.select(res, sa), S.select(res, sb)
        if set(map(id, A)) & set(map(id, B)):
            raise ValueError(f"{name}: the two selections overlap")
        own_a = [r for r in A for _ in r.atoms]
        own_b = [r for r in B for _ in r.atoms]
        XA, XB = S.coords(A), S.coords(B)
        d, i, j = S.min_dist(XA, XB)
        out[f"{name}_min"] = d
        out[f"{name}_closest"] = f"{own_a[i].label()}~{own_b[j].label()}"
        out[f"{name}_n4"] = S.n_pairs_within(XA, XB, 4.0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_io_args(ap)
    ap.add_argument(
        "--pair",
        nargs=3,
        action="append",
        default=[],
        metavar=("NAME", "SEL_A", "SEL_B"),
        help="a named pair of residue selections; repeat",
    )
    a = ap.parse_args()
    if not a.pair:
        sys.exit("ERROR: give at least one --pair NAME SEL_A SEL_B")
    rows = S.run_all(measure, S.inputs(a), a.workers, pairs=[tuple(p) for p in a.pair])
    S.write_tsv(rows, a.out)


if __name__ == "__main__":
    main()
