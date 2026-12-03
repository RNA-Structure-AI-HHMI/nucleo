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

"""The eval's rank-1 confidence rankers: pTM replaces ranking_score; a missing key is skipped."""

import torch

from configs.configs_base import configs as base_configs
from nucleo.metrics.lddt_metrics import add_diff_metrics, get_complex_level_rankers


def test_default_keys():
    keys = base_configs["metrics"]["complex_ranker_keys"].value
    assert keys == ["plddt", "gpde", "ptm"], keys


def test_ptm_ranks_descending_and_gpde_ascending():
    vals = torch.tensor([0.25, 0.75, 0.5])
    scores = {
        "plddt": torch.tensor([50.0, 60.0, 70.0]),
        "gpde": torch.tensor([3.0, 1.0, 2.0]),
        "ptm": torch.tensor([0.2, 0.8, 0.4]),
    }
    r = get_complex_level_rankers(scores, ["plddt", "gpde", "ptm"])
    assert float(r["plddt.rank1"](vals)) == 0.5  # highest pLDDT -> sample 2
    assert float(r["gpde.rank1"](vals)) == 0.75  # lowest gPDE -> sample 1
    assert float(r["ptm.rank1"](vals)) == 0.75  # highest pTM -> sample 1


def test_missing_key_is_skipped():
    vals = torch.tensor([0.25, 0.75])
    r = get_complex_level_rankers({"plddt": torch.tensor([1.0, 2.0])}, ["plddt", "gpde", "ptm"])
    assert set(r) == {"plddt.rank1"}
    agg = {
        "best": vals.max(),
        "worst": vals.min(),
        "random": vals[0],
        "median": vals.median(),
        "plddt.rank1": r["plddt.rank1"](vals),
    }
    out = add_diff_metrics(agg, ["plddt", "gpde", "ptm"])
    assert "diff/best_plddt" in out and "diff/best_ptm" not in out


if __name__ == "__main__":
    for f in (test_default_keys, test_ptm_ranks_descending_and_gpde_ascending, test_missing_key_is_skipped):
        f()
        print("ok", f.__name__)
