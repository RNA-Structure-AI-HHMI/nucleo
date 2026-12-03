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

"""PairformerBlock's in-place branch (inference, no_grad) vs its out-of-place branch, random live weights, on GPU:
  1. eval mode: in-place == out-of-place (inference without dropout unchanged);
  2. train mode (= predict_rna's inference_dropout), same RNG seed: in-place == out-of-place, i.e. the same dropout;
     and != eval mode (dropout applied).
Both triangle kernels: the torch kernel's in-place path writes its update into z, so the train-mode branch must keep
the residual for it as well. Skipped without a GPU.
Run on a GPU node: PYTHONPATH=. python tests/test_inference_dropout_inplace.py"""

import unittest

import torch

from nucleo.model.modules.pairformer import PairformerBlock


def test_inplace_matches_out_of_place():
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs a GPU: the in-place branch runs the CUDA triangle kernels")
    torch.manual_seed(0)
    blk = PairformerBlock(c_z=128, c_s=384).cuda()
    with torch.no_grad():
        for p in blk.parameters():
            p.copy_(torch.randn_like(p) * 0.05 + (1.0 if p.dim() == 1 else 0.0))
    s0 = torch.randn(1, 48, 384, device="cuda")
    z0 = torch.randn(1, 48, 48, 128, device="cuda")

    def run(train, inplace, seed=1, kernel="cuequivariance"):
        blk.train(train)
        torch.manual_seed(seed)
        with torch.no_grad():
            s, z = blk(
                s0.clone(),
                z0.clone(),
                pair_mask=None,
                triangle_multiplicative=kernel,
                triangle_attention=kernel,
                inplace_safe=inplace,
                chunk_size=None,
            )
        return s, z

    failed = []
    for k in ("cuequivariance", "torch"):
        for name, cond in [
            (
                "1. eval: in-place == out-of-place",
                torch.allclose(run(False, True, kernel=k)[1], run(False, False, kernel=k)[1], atol=2e-3),
            ),
            (
                "2. train, same seed: in-place == out-of-place (same dropout)",
                torch.allclose(run(True, True, kernel=k)[1], run(True, False, kernel=k)[1], atol=2e-3),
            ),
            (
                "2. train in-place != eval in-place (dropout applied)",
                not torch.allclose(run(True, True, kernel=k)[1], run(False, True, kernel=k)[1], atol=2e-3),
            ),
            (
                "2. train in-place, two seeds differ",
                not torch.allclose(run(True, True, 1, k)[1], run(True, True, 2, k)[1], atol=2e-3),
            ),
        ]:
            print(("PASS " if cond else "FAIL ") + f"[{k}] " + name, flush=True)
            if not cond:
                failed.append(f"[{k}] {name}")
        d = (run(True, True, kernel=k)[1] - run(True, False, kernel=k)[1]).abs().max().item()
        print(f"[{k}] max |in-place - out-of-place| in train mode: {d:.2e}")
    assert not failed, failed


if __name__ == "__main__":
    test_inplace_matches_out_of_place()
    print("ALL PASS")
