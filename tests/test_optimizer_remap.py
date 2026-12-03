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

"""remap_optimizer_state_by_name: a checkpoint's Adam state onto a model with an inserted new module."""

import copy

import torch
from torch import nn

from nucleo.utils.training import remap_optimizer_state_by_name


class Old(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 5)
        self.c = nn.Linear(5, 3)


class New(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 5)
        self.contact_map_module = nn.Linear(5, 5)  # inserted between the old parameters
        self.c = nn.Linear(5, 3)


def _train(model, opt, x, steps):
    for _ in range(steps):
        opt.zero_grad()
        model.c(model.a(x)).pow(2).sum().backward()
        opt.step()


def test_remap_carries_state_and_continues_identically():
    torch.manual_seed(0)
    x = torch.randn(7, 4)
    old = Old()
    opt_old = torch.optim.Adam(old.parameters(), lr=1e-2)
    _train(old, opt_old, x, 3)
    new = New()
    new.load_state_dict(old.state_dict(), strict=False)
    opt_new = torch.optim.Adam(new.parameters(), lr=1e-2)
    # deepcopy = a checkpoint read from disk (state_dict() returns the live moment tensors, which load_state_dict
    # would otherwise share between the two optimizers)
    sd, carried = remap_optimizer_state_by_name(copy.deepcopy(opt_old.state_dict()), list(new.named_parameters()))
    opt_new.load_state_dict(sd)
    assert carried == 4
    for n, p in new.named_parameters():
        assert (len(opt_new.state[p]) == 0) == n.startswith("contact_map_module."), n
    # one more identical step: the carried parameters move exactly as the old model's would
    _train(old, opt_old, x, 1)
    _train(new, opt_new, x, 1)
    for n, p in old.named_parameters():
        assert torch.allclose(p, dict(new.named_parameters())[n], atol=1e-7), n


def test_remap_rejects_mismatch():
    old = Old()
    opt_old = torch.optim.Adam(old.parameters(), lr=1e-2)
    _train(old, opt_old, torch.randn(2, 4), 1)
    sd = opt_old.state_dict()
    try:  # one parameter too many (not under a new-module prefix)
        remap_optimizer_state_by_name(sd, list(New().named_parameters()), new_prefixes=("nothing.",))
        raise AssertionError("count mismatch not caught")
    except ValueError:
        pass
    swapped = [(n, p) for n, p in reversed(list(Old().named_parameters()))]  # same count, wrong order
    try:
        remap_optimizer_state_by_name(sd, swapped)
        raise AssertionError("shape mismatch not caught")
    except ValueError:
        pass


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)}/{len(tests)} passed")
