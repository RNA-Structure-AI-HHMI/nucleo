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

"""TMScoreMetrics.aggregate treats the -1.0 sentinel as missing data.

A failed sample may be recorded as -1.0. Reduced with mean / min / median unfiltered, one failed sample would pull
the mean down by ~0.37 in a 5-sample batch.
"""

from unittest.mock import MagicMock

import math
import pytest
import torch

from nucleo.metrics.tmscore_metrics import TMScoreMetrics


def _make_metrics():
    configs = MagicMock()
    configs.metrics.get = lambda k, default=None: default
    return TMScoreMetrics(configs)


def test_aggregate_treats_minus_one_as_missing():
    """A single failed sample (-1.0) must not drag mean / worst / median."""
    m = _make_metrics()
    vals = torch.tensor([0.85, 0.82, 0.83, 0.84, -1.0], dtype=torch.float32)
    scores, _ = m.aggregate(vals)
    assert pytest.approx(scores["mean"].item(), abs=1e-4) == 0.835  # 0.468 with the sentinel
    assert pytest.approx(scores["best"].item(), abs=1e-4) == 0.85
    assert pytest.approx(scores["worst"].item(), abs=1e-4) == 0.82  # -1.0 with the sentinel
    assert pytest.approx(scores["median"].item(), abs=1e-4) == 0.83


def test_aggregate_all_failed_returns_nan():
    """If every sample failed, reductions return nan (not -1, not 0)."""
    m = _make_metrics()
    vals = torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float32)
    scores, _ = m.aggregate(vals)
    for key in ("best", "worst", "mean", "median"):
        assert math.isnan(scores[key].item()), f"{key} should be nan, got {scores[key]}"


def test_aggregate_no_failures_matches_naive_reduction():
    """With no -1 sentinels, results match plain torch reductions."""
    m = _make_metrics()
    vals = torch.tensor([0.7, 0.8, 0.9, 0.6, 0.85], dtype=torch.float32)
    scores, _ = m.aggregate(vals)
    assert pytest.approx(scores["mean"].item(), abs=1e-4) == vals.mean().item()
    assert pytest.approx(scores["best"].item(), abs=1e-4) == vals.max().item()
    assert pytest.approx(scores["worst"].item(), abs=1e-4) == vals.min().item()


def test_aggregate_batched_independent_per_row():
    """nan-masking must be per-row when reducing along a sample axis."""
    m = _make_metrics()
    # 3 targets × 4 samples. Row 1 has one failure; row 2 has all failures.
    vals = torch.tensor(
        [
            [0.80, 0.85, 0.83, 0.81],  # no failure
            [0.70, -1.0, 0.72, 0.75],  # one failure  -> mean ≈ 0.7233
            [-1.0, -1.0, -1.0, -1.0],  # all failed   -> mean nan
        ],
        dtype=torch.float32,
    )
    scores, _ = m.aggregate(vals, dim=-1)
    assert torch.allclose(scores["best"][:2], torch.tensor([0.85, 0.75]), atol=1e-4)
    assert math.isnan(scores["best"][2].item())
    assert pytest.approx(scores["mean"][0].item(), abs=1e-4) == 0.8225
    assert pytest.approx(scores["mean"][1].item(), abs=1e-4) == (0.70 + 0.72 + 0.75) / 3
    assert math.isnan(scores["mean"][2].item())
