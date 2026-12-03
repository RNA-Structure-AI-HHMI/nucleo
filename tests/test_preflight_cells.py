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

"""scripts/preflight_cells.py: its default train_sets and its CELLS name cells of this release's data configs, so the
bare command reaches the dataset build (get_dataloaders refuses a name with no cell before building anything)."""

from configs.configs_data import data_configs
from scripts import preflight_cells as P


def test_defaults_name_release_cells():
    args = dict(zip(P.DEFAULTS[::2], P.DEFAULTS[1::2]))
    sets = args["--data.train_sets"].split(",")
    weights = args["--data.train_sampler.train_sample_weights"].split(",")
    assert len(sets) == len(weights)
    assert [n for n in sets + list(P.CELLS) if n not in data_configs] == []
    configs, _ = P.parse([])
    assert list(configs.data.train_sets) == sets
