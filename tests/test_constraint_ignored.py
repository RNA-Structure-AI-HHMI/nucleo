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

"""A "constraint" block in a predict_rna input JSON is accepted and ignored: one warning in the log, and the features
are those of the same JSON without the block (no "constraint_feature" entry, no atom-level tokens for a contact).
Run (on LSF, a minute): PYTHONPATH=. python -m pytest tests/test_constraint_ignored.py"""

import copy
import random

import numpy as np
import pytest
import torch

from nucleo.data.inference import json_to_feature
from nucleo.data.inference.json_parser import add_entity_atom_array

JOB = {"name": "t", "sequences": [{"rnaSequence": {"sequence": "GGACGAUACCGCAGCGUAUCC", "count": 1}}]}
CONSTRAINT = {
    "contact": [
        {"entity1": 1, "copy1": 1, "position1": 2, "atom1": "N1", "entity2": 1, "copy2": 1, "position2": 20,
         "atom2": "N3", "max_distance": 6, "min_distance": 0}
    ]
}


def build(job):
    random.seed(0), np.random.seed(0), torch.manual_seed(0)  # the reference conformers are randomly posed
    feat, _, token_array = json_to_feature.SampleDictToFeatures(add_entity_atom_array(job)).get_feature_dict()
    return feat, token_array


@pytest.mark.data("ccd")
def test_constraint_block_is_ignored_with_a_warning(monkeypatch):
    warnings = []
    monkeypatch.setattr(json_to_feature.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    plain, plain_tokens = build(copy.deepcopy(JOB))
    assert warnings == [] and "constraint_feature" not in plain
    feat, tokens = build({**copy.deepcopy(JOB), "constraint": CONSTRAINT})
    assert len(warnings) == 1 and "constraint" in warnings[0]
    assert len(tokens) == len(plain_tokens) == len(JOB["sequences"][0]["rnaSequence"]["sequence"])
    assert feat.keys() == plain.keys()
    for k, v in plain.items():
        assert torch.equal(torch.as_tensor(v), torch.as_tensor(feat[k])), k
