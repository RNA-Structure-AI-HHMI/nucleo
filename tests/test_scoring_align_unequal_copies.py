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

"""benchmark/scoring/align.py, the seeded geometric chain match above 8 chains (_seeded_assignments): with nine
identical chains whose reference copies are unequally resolved (one copy missing residues), the matcher must still
pair each model chain with the reference copy at its own position, whatever the file's chain labels.

A per-row tolerance of each row's best score would bar the short copy everywhere (it scores below every row's best, a
full copy), yet every assignment must use it; the search would then keep the sequence-only assignment (the file's
chain order). Hermetic: synthetic structures, no USalign or OST.
Run: PYTHONPATH=. python -m pytest tests/test_scoring_align_unequal_copies.py (or python tests/test_scoring_align_unequal_copies.py)
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmark"))
from scoring import align, prep  # noqa: E402
from scoring.selftest import _helix, _transform, _write  # noqa: E402

N_COPIES, N_RES, N_MISSING = 9, 30, 4
LABELS = "ABCDEFGHI"


def _rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


class TestUnequalCopies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(20261108)
        seq = "".join(rng.choice(list("ACGU"), N_RES))
        base = _helix(N_RES, seq)
        # nine placements of the same chain, well apart and each in its own orientation
        cls.place = [(_rotation(rng), np.array([60.0 * (k % 3), 60.0 * (k // 3), 15.0 * k])) for k in range(N_COPIES)]
        cls.short = 4  # reference copy E lacks its last N_MISSING residues (the same helix, built shorter)
        short = _helix(N_RES - N_MISSING, seq[: N_RES - N_MISSING])
        copies = [
            _transform(short if k == cls.short else base, R, t, cid=LABELS[k]) for k, (R, t) in enumerate(cls.place)
        ]
        cls.tmp = Path(tempfile.mkdtemp(prefix="align_unequal_copies_"))
        cls.ref = prep.load(_write(copies, cls.tmp / "ref.cif"), is_reference=True)
        cls.base = base

    def model(self, order):
        """The nine full copies, written in `order` (the copy at file position i is placement order[i]) and labelled
        A..I by file position, so the labels say nothing about which reference copy a chain is."""
        chains = [_transform(self.base, *self.place[k], cid=LABELS[i]) for i, k in enumerate(order)]
        return prep.load(_write(chains, self.tmp / f"model_{''.join(map(str, order))}.cif"), is_reference=False)

    def test_short_copy_admissible(self):
        mdl = self.model(list(range(N_COPIES)))
        score = np.array(
            [
                [2.0 * len(align._align_pair(mc, rc)[0]) / (len(mc) + len(rc)) for rc in self.ref.chains]
                for mc in mdl.chains
            ]
        )
        self.assertTrue(score[:, self.short].max() < score.max() - align.AMBIGUITY_EPS)  # outside a per-row tolerance
        r, c = align.linear_sum_assignment(-score)
        ok = align._admissible(score, score[r, c].sum())
        self.assertTrue(ok.all(), "every pair of identical chains is in some best assignment")

    def test_geometric_map_independent_of_labels(self):
        for seed in range(4):
            order = list(np.random.default_rng(seed).permutation(N_COPIES)) if seed else list(range(N_COPIES))[::-1]
            corr = align.correspond(self.model(order), self.ref)
            want = {LABELS[i]: LABELS[k] for i, k in enumerate(order)}
            got = dict(corr.chain_map())
            self.assertEqual(got, want, f"order {order}: {corr.flags} {corr.chain_map_source}")
            self.assertEqual(corr.chain_map_source, "hungarian-nw+geometry-seeded")
            self.assertEqual(corr.identity, 1.0)
            self.assertEqual(corr.n_matched, N_COPIES * N_RES - N_MISSING)


if __name__ == "__main__":
    unittest.main()
