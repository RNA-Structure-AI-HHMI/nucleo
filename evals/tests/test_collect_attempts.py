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

"""collect's attempt choice (data-free): of a (part, seed)'s run dirs the one with the most samples is read, and only
its checkpoint_meta.json is checked. An attempt that failed before predicting (inference_rna.py makes its run dir before
loading the checkpoint, so it has no meta) does not block a successful retry; the attempt that is read must still
carry meta naming the card's weights."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from evals.scoring import pipeline as PL

CARD = SimpleNamespace(sha256="ab" * 32, step=2999, raw={"ema": None})
META = {"sha256": CARD.sha256, "step": 2999, "ema": None}


def attempt(root, name, n_samples, meta=None):
    run = Path(root) / name
    pred = run / "predictions/eval_internal/step_0_eval_internal_t1/seed_101/predictions"
    pred.mkdir(parents=True)
    for i in range(n_samples):
        (pred / f"t1_seed_101_sample_{i}.cif").write_text("")
    if meta is not None:
        (run / PL.META).write_text(json.dumps(meta))
    return str(run)


class TestUsedAttempt(unittest.TestCase):
    def test_failed_attempt_beside_a_good_retry(self):
        with tempfile.TemporaryDirectory() as d:
            runs = [attempt(d, "internal_s101_2", 5, META), attempt(d, "internal_s101_1", 0)]
            self.assertEqual(len(PL.used_attempt(CARD, runs)), 5)
            runs = [attempt(d, "internal_s101_4", 0), attempt(d, "internal_s101_3", 5, META)]
            self.assertEqual(len(PL.used_attempt(CARD, runs)), 5)

    def test_used_attempt_needs_its_meta(self):
        with tempfile.TemporaryDirectory() as d:
            runs = [attempt(d, "internal_s101_2", 5), attempt(d, "internal_s101_1", 3, META)]
            with self.assertRaisesRegex(SystemExit, "no checkpoint_meta.json"):
                PL.used_attempt(CARD, runs)
            runs = [attempt(d, "internal_s101_3", 5, {**META, "step": 1499})]
            with self.assertRaisesRegex(SystemExit, "!= the card's"):
                PL.used_attempt(CARD, runs)

    def test_no_samples(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(PL.used_attempt(CARD, [attempt(d, "internal_s101_1", 0)]), [])
            self.assertEqual(PL.used_attempt(CARD, []), [])


if __name__ == "__main__":
    unittest.main()
