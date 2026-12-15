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

"""runner/ckpt_config.match_module_prefix: the trainer loads a weights file whichever way it was saved.

Multi-GPU training wraps the model, so its weight names start with `module.`; a release weights file and a single-GPU
checkpoint have none. Before this function the trainer only stripped the prefix, so multi-GPU training from a release
file matched no weight name (`--load_strict true`: every key missing; `--load_strict false`: nothing loaded).
Run: PYTHONPATH=. python -m pytest tests/test_checkpoint_module_prefix.py   (CPU, seconds)
"""

import pytest

from runner.ckpt_config import match_module_prefix

PLAIN = {"trunk.w": 1, "confidence_head.b": 2}
WRAPPED = {"module.trunk.w": 1, "module.confidence_head.b": 2}


def test_release_file_under_multi_gpu_gets_the_prefix():
    assert match_module_prefix(PLAIN, ddp=True) == WRAPPED


def test_multi_gpu_checkpoint_on_one_gpu_loses_the_prefix():
    assert match_module_prefix(WRAPPED, ddp=False) == PLAIN


def test_matching_files_are_returned_as_they_are():
    assert match_module_prefix(PLAIN, ddp=False) is PLAIN
    assert match_module_prefix(WRAPPED, ddp=True) is WRAPPED


def test_values_and_order_are_kept():
    out = match_module_prefix({"b": "x", "a": "y"}, ddp=True)
    assert list(out.items()) == [("module.b", "x"), ("module.a", "y")]


def test_a_file_with_no_weights_is_refused():
    with pytest.raises(RuntimeError, match="no weights"):
        match_module_prefix({}, ddp=True, source="empty.pt")


def test_a_file_with_the_prefix_on_some_names_is_refused():
    with pytest.raises(RuntimeError, match="1 of 2 weight names"):
        match_module_prefix({"module.trunk.w": 1, "confidence_head.b": 2}, ddp=False, source="mixed.pt")
