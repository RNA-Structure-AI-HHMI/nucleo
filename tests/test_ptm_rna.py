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

"""Inference-only RNA pTM outputs: calculate_ptm's default (protein d0) is unchanged, the RNA d0 follows
US-align, a token mask restricts the pTM, and _token_is_rna maps atom-level is_rna to tokens.
Run: PYTHONPATH=. python tests/test_ptm_rna.py
"""

import math

import torch

from nucleo.model.nucleo import _token_is_rna
from nucleo.model.sample_confidence import calculate_normalization, calculate_normalization_rna, calculate_ptm

MIN_BIN, MAX_BIN, NO_BINS = 0.0, 32.0, 64


def centers():
    w = (MAX_BIN - MIN_BIN) / NO_BINS
    return torch.arange(MIN_BIN + w / 2, MAX_BIN, w)


def test_rna_d0():
    assert [calculate_normalization_rna(n) for n in (5, 12, 16, 20, 24, 29)] == [0.3, 0.4, 0.5, 0.6, 0.7, 0.7]
    assert abs(calculate_normalization_rna(100) - (0.6 * math.sqrt(99.5) - 2.5)) < 1e-12


def test_default_is_protein_and_rna_d0_applies():
    torch.manual_seed(0)
    n = 40
    p = torch.softmax(torch.randn(1, n, n, NO_BINS), -1)
    hf = torch.ones(n, dtype=torch.bool)
    c = centers()
    for d0, norm in (("protein", calculate_normalization(n)), ("rna", calculate_normalization_rna(n))):
        expect = (p * (1 / (1 + (c / norm) ** 2))).sum(-1).mean(-1).max(-1).values
        got = calculate_ptm(p, hf, MIN_BIN, MAX_BIN, NO_BINS, d0=d0)
        assert torch.allclose(got, expect), (d0, got, expect)
    assert torch.equal(
        calculate_ptm(p, hf, MIN_BIN, MAX_BIN, NO_BINS), calculate_ptm(p, hf, MIN_BIN, MAX_BIN, NO_BINS, d0="protein")
    )


def test_token_mask():
    torch.manual_seed(1)
    n, k = 30, 18
    p = torch.softmax(torch.randn(1, n, n, NO_BINS), -1)
    hf = torch.ones(n, dtype=torch.bool)
    m = torch.zeros(n, dtype=torch.bool)
    m[:k] = True
    sub = calculate_ptm(p[:, :k, :k], hf[:k], MIN_BIN, MAX_BIN, NO_BINS, d0="rna")
    assert torch.allclose(calculate_ptm(p, hf, MIN_BIN, MAX_BIN, NO_BINS, token_mask=m, d0="rna"), sub)


def test_token_is_rna():
    f = {
        "is_rna": torch.tensor([1, 1, 1, 0, 0, 1]),
        "atom_to_token_idx": torch.tensor([0, 0, 1, 2, 2, 3]),
        "has_frame": torch.ones(4),
    }
    assert _token_is_rna(f).tolist() == [True, True, False, True]
    assert _token_is_rna({"atom_to_token_idx": torch.tensor([0])}) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
