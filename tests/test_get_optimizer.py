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

"""get_optimizer (nucleo/utils/training.py) builds and steps with adam.use_adamw true and false, on the real config
defaults as train_rna.py parses them."""

import pytest
import torch
from torch import nn

from configs.configs_base import configs as configs_base
from nucleo.config import parse_configs
from nucleo.utils.training import get_optimizer


def _model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8), nn.Linear(8, 2))


@pytest.mark.parametrize("use_adamw", [True, False])
def test_get_optimizer_builds_and_steps(use_adamw):
    configs = parse_configs(configs_base, f"--adam.use_adamw {str(use_adamw).lower()}", fill_required_with_null=True)
    assert configs.adam.use_adamw is use_adamw
    model = _model()
    opt = get_optimizer(configs, model)
    if use_adamw:
        assert type(opt) is torch.optim.AdamW
        decay, nodecay = opt.param_groups
        assert len(decay["params"]) == 2 and decay["weight_decay"] == configs.adam.weight_decay
        assert len(nodecay["params"]) == 4 and nodecay["weight_decay"] == 0.0
    else:
        assert type(opt) is torch.optim.Adam
    assert all(g["lr"] == configs.adam.lr == configs.lr for g in opt.param_groups)
    before = [p.detach().clone() for p in model.parameters()]
    model(torch.randn(5, 4)).pow(2).sum().backward()
    opt.step()
    assert all(not torch.equal(b, p) for b, p in zip(before, model.parameters()))
