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

"""lib/preflight.py on CPU without weights: a fleet card whose release files are missing fails cleanly with its JSON
written; the checkpoint card's two runner paths resolve to configs (fleet_predict.py's predict_rna flags, the eval
path's config) without touching the weights."""

import json

import pytest

from evals.lib import preflight as PF
from evals.lib.card import load
from evals.lib.protocol import Protocol
from evals.lib.util import EVALS, REPO


def test_fleet_missing_weights(tmp_path):
    card = EVALS / "cards/nucleo_casp_fleet.yaml"
    if all((REPO / m["weights"]["path"]).is_file() for m in load(card).raw["members"].values()):
        pytest.skip("the release files are present")
    out = tmp_path / "preflight.json"
    assert PF.main([str(card), "structure_external", str(out)]) == 1
    rec = json.loads(out.read_text())
    assert rec["ok"] is False and len(rec["weights"]["problems"]) == 5


def test_checkpoint_paths_resolve():
    c = load(EVALS / "cards/nucleo_post_casp.yaml")
    args = PF.fleet_path_args(c)
    last = len(args) - 1 - args[::-1].index("--load_strict")  # the card's extra_args come last and win
    assert args[last + 1] == "true"
    assert not any(a in args for a in PF.FLEET_IO)
    _, part = Protocol().part("structure_external")
    cfg = PF.build_config("inference_rna", c.inference_rna_args(Protocol(), part, 101, "x", "/tmp/x", "mmseqs"))
    assert list(getattr(cfg.data.test_sets, "value", cfg.data.test_sets)) == ["eval_external"]
    assert bool(cfg.model.contact_map_module.enable) is True
