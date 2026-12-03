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

"""nucleo/model/triangular/layers.py Attention.forward applies the short-Q fallback before it decides apply_scale.

The cuequivariance kernel scales q itself, so apply_scale is False for it. For Q <= 16 the layer
re-routes it to the torch path, `_attention(q, k, v)`, which does not scale; an apply_scale decided from the
configured kernel name would leave q unscaled there, and the softmax would see logits sqrt(c_hidden) times larger.
Two configurations must then give identical outputs:

  (a) configured "torch", Q = 8: apply_scale True, runs _attention
  (b) configured "cuequivariance", Q = 8: re-routed to the torch path

With apply_scale decided first, (b) differs from (a) by ~0.3.
"""

import math
import pytest
import torch
import torch.nn as nn


# --- CPU model of Attention.forward ------------------------------------------
# Mirrors nucleo/model/triangular/layers.py Attention.forward and _attention, so both orders run without the CUDA
# layer norm extension.


def _attention(q, k, v):
    a = torch.matmul(q, k.transpose(-1, -2))
    a = torch.softmax(a, dim=-1)
    return torch.matmul(a, v)


class _MiniAttention(nn.Module):
    def __init__(self, c=32, h=4):
        super().__init__()
        self.c_hidden, self.no_heads = c, h
        self.lq = nn.Linear(c, c * h, bias=False)
        self.lk = nn.Linear(c, c * h, bias=False)
        self.lv = nn.Linear(c, c * h, bias=False)
        self.lo = nn.Linear(c * h, c, bias=False)

    def _prep(self, x, apply_scale):
        q = self.lq(x).view(x.shape[:-1] + (self.no_heads, -1)).transpose(-2, -3)
        k = self.lk(x).view(x.shape[:-1] + (self.no_heads, -1)).transpose(-2, -3)
        v = self.lv(x).view(x.shape[:-1] + (self.no_heads, -1)).transpose(-2, -3)
        if apply_scale:
            q = q / math.sqrt(self.c_hidden)
        return q, k, v

    def forward_buggy(self, x, kernel):
        """apply_scale decided before the short-Q fallback."""
        q, k, v = self._prep(x, apply_scale=kernel in ["torch", "triattention"])
        if q.shape[-2] <= 16:
            kernel = "torch"
        if kernel != "torch":
            raise NotImplementedError("Only torch path modeled on CPU")
        o = _attention(q, k, v).transpose(-2, -3)
        return self.lo(o.reshape(o.shape[:-2] + (-1,)))

    def forward_fixed(self, x, kernel):
        """The short-Q fallback applied before apply_scale (the order of layers.py)."""
        if x.shape[-2] <= 16:
            kernel = "torch"
        q, k, v = self._prep(x, apply_scale=kernel in ["torch", "triattention"])
        if kernel != "torch":
            raise NotImplementedError("Only torch path modeled on CPU")
        o = _attention(q, k, v).transpose(-2, -3)
        return self.lo(o.reshape(o.shape[:-2] + (-1,)))


@pytest.mark.parametrize("n_token", [8, 16])
def test_b5_cpu_reproduction_fix_eliminates_divergence(n_token):
    """With apply_scale decided first, cuequivariance + short Q falls back to torch with unscaled q and diverges from
    the torch reference by ~0.3-0.45; with the fallback first the outputs are identical."""
    torch.manual_seed(0)
    m = _MiniAttention().eval()
    torch.manual_seed(42)
    x = torch.randn(1, n_token, 32)
    with torch.no_grad():
        ref_torch = m.forward_buggy(x, "torch")  # for torch both orders agree
        buggy_cu = m.forward_buggy(x, "cuequivariance")  # falls back unscaled
        fixed_cu = m.forward_fixed(x, "cuequivariance")  # falls back scaled
    # the scale-first order diverges
    assert (
        (ref_torch - buggy_cu).abs().max().item() > 0.1
    ), f"expected divergence > 0.1 in buggy path, got {(ref_torch - buggy_cu).abs().max().item():.4f}"
    # the fallback-first order matches
    assert torch.allclose(
        ref_torch, fixed_cu, atol=1e-6
    ), f"fixed path still diverges by {(ref_torch - fixed_cu).abs().max().item():.4f}"


# --- The real Attention module (skipped when the layers import fails) ----------


@pytest.fixture(scope="module")
def attn():
    """Build the real Attention module. May skip if the CUDA-only LayerNorm
    JIT-extension can't be compiled in the test environment."""
    try:
        from nucleo.model.triangular.layers import Attention
    except (ImportError, RuntimeError) as e:
        pytest.skip(f"nucleo.model.triangular.layers import failed (build env): {e}")
    torch.manual_seed(0)
    a = Attention(c_q=32, c_k=32, c_v=32, c_hidden=32, no_heads=4, gating=False)
    a.eval()
    return a


def _forward(attn, x, kernel):
    with torch.no_grad():
        return attn(q_x=x, kv_x=x, biases=None, triangle_attention=kernel)


@pytest.mark.parametrize("n_token", [8, 16])
def test_short_seq_cuequivariance_matches_torch_path(attn, n_token):
    """For Q <= 16, configured cuequivariance must produce the same output as configured torch: both run the torch
    path with scaling."""
    torch.manual_seed(42)
    x = torch.randn(1, n_token, 32, dtype=torch.float32)
    o_torch = _forward(attn, x, "torch")
    o_cuequiv = _forward(attn, x, "cuequivariance")
    assert torch.allclose(o_torch, o_cuequiv, atol=1e-5), (
        f"N={n_token}: cuequivariance fallback diverges from torch path by "
        f"max {(o_torch - o_cuequiv).abs().max().item():.4f}"
    )


def test_long_seq_torch_path_uses_scale(attn):
    """For Q > 16 with kernel 'torch', the output agrees with a hand-rolled scaled-q computation."""
    n_token = 32
    torch.manual_seed(42)
    x = torch.randn(1, n_token, 32, dtype=torch.float32)
    o = _forward(attn, x, "torch")
    # Hand-rolled scaled-q reference
    with torch.no_grad():
        q = attn.linear_q(x).view(1, n_token, 4, 32).transpose(-2, -3)
        k = attn.linear_k(x).view(1, n_token, 4, 32).transpose(-2, -3)
        v = attn.linear_v(x).view(1, n_token, 4, 32).transpose(-2, -3)
        q = q / math.sqrt(32)
        a = torch.matmul(q, k.transpose(-1, -2))
        a = torch.softmax(a, dim=-1)
        ref = torch.matmul(a, v)
        ref = ref.transpose(-2, -3).reshape(1, n_token, -1)
        ref = attn.linear_o(ref)
    assert torch.allclose(o, ref, atol=1e-5), (
        f"torch-kernel path diverges from scaled-q reference by " f"max {(o - ref).abs().max().item():.4f}"
    )
