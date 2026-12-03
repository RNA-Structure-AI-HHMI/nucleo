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

"""One rule names the chains of an input: the asym_id-th chain is A..Z, then chain_26, chain_27, ...

`nucleo.data.conditioning.chain_letter` is the rule. Two drivers restate it so that they start without torch
(`fleet_predict.py`, which finds the per-chain MSA and template files, and
`scripts/conditioning/contact_satisfaction.py`). This test holds the restatements to the rule.
"""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # the module's dataclasses look themselves up in sys.modules
    spec.loader.exec_module(mod)
    return mod


def test_the_drivers_name_chains_as_the_conditioning_package_does():
    from nucleo.data.conditioning import chain_letter

    fleet = _load("fleet_predict_chain_letter", REPO / "fleet_predict.py")
    satisfaction = _load("contact_satisfaction_chain_letter", REPO / "scripts/conditioning/contact_satisfaction.py")
    assert [chain_letter(i) for i in (0, 1, 25, 26, 27)] == ["A", "B", "Z", "chain_26", "chain_27"]
    for asym_id in range(80):
        assert fleet._letter_for_asym_id(asym_id) == chain_letter(asym_id)
        assert satisfaction.chain_letter(asym_id) == chain_letter(asym_id)
