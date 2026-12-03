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

"""helix_architecture: coaxial-stacking flag from DSSR helix counts (GATE-11, EXPERT-only flag, never a gate).

DSSR separates a STEM (a run of canonical pairs) from a HELIX (stems and pairs stacked end to end on one
axis). Folded RNA usually stacks its stems coaxially, so a compact single-domain fold whose pairs form many
disjoint helices may be fragmented. This heuristic has not been measured against accuracy; use it to point an
expert at a model, not to remove one.

Per structure (the whole file, every chain): n_helices, n_stems, n_coaxial (DSSR coaxial stacks), and
fragmented = 1 when n_helices > --max-helices (default 2).

Usage:
  python helix_architecture.py model_*.pdb [--out helices.tsv]
  python helix_architecture.py --pool pool.tsv --out helices.tsv
"""

from __future__ import annotations
import argparse, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _structure as S


def measure(path, max_helices=2):
    """DSSR helix, stem and coaxial-stack counts of one structure; `fragmented` is 1 above `max_helices` helices."""
    txt = S.run_dssr(path)
    h = S.dssr_count(txt, "heli")
    return {
        "n_helices": h,
        "n_stems": S.dssr_count(txt, "stem"),
        "n_coaxial": S.dssr_count(txt, "coaxial stack"),
        "fragmented": int(h > max_helices),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_io_args(ap)
    ap.add_argument("--max-helices", type=int, default=2)
    a = ap.parse_args()
    rows = S.run_all(measure, S.inputs(a), a.workers, max_helices=a.max_helices)
    S.write_tsv(rows, a.out)


if __name__ == "__main__":
    main()
