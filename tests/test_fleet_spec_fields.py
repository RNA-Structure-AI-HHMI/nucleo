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

"""Fleet-spec member entries (fleet_predict.Checkpoint.from_dict), CPU only: a field the code does not have is refused
with a message naming the field and the spec, and every fleet spec the release ships holds known fields only."""

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
ENTRY = {"id": "m1", "ckpt_dir": "release_data/checkpoints", "model_name": "m", "use_msa": True,
         "use_template": False, "rnaonly": False}


@pytest.fixture(scope="module")
def fp():
    spec = importlib.util.spec_from_file_location("fleet_predict_fields", str(REPO / "fleet_predict.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fleet_predict_fields"] = mod  # the module's dataclasses look themselves up in sys.modules
    spec.loader.exec_module(mod)
    return mod


def test_known_fields_load(fp):
    c = fp.Checkpoint.from_dict({**ENTRY, "use_contact": True, "rank_by": "gpde", "template_gate": "eval",
                                 "extra_args": "--model.N_cycle 4", "runner": "runner/predict_rna.py"})
    assert (c.id, c.use_contact, c.rank_by, c.template_gate, c.extra_args) == ("m1", True, "gpde", "eval",
                                                                                 ("--model.N_cycle", "4"))


@pytest.mark.parametrize("extra", [{"use_atom_template": True}, {"no_such_field": 1},
                                   {"use_atom_template": False, "no_such_field": 1}])
def test_unknown_field_refused(fp, extra):
    with pytest.raises(ValueError) as e:
        fp.Checkpoint.from_dict({**ENTRY, **extra}, spec="specs/my_fleet.yaml")
    msg = str(e.value)
    assert "specs/my_fleet.yaml" in msg and "'m1'" in msg and all(k in msg for k in extra), msg


def test_load_fleet_spec_names_the_file(fp, tmp_path):
    path = tmp_path / "fleet.yaml"
    path.write_text(yaml.safe_dump({"checkpoints": [{**ENTRY, "use_atom_template": True}]}))
    with pytest.raises(ValueError) as e:
        fp.load_fleet_spec(path)
    assert str(path) in str(e.value) and "use_atom_template" in str(e.value)


def test_shipped_specs_hold_known_fields(fp):
    specs = sorted((REPO / "fleet_specs").glob("*.yaml"))
    assert len(specs) >= 9
    for path in specs:
        for entry in yaml.safe_load(path.read_text())["checkpoints"]:
            fp.Checkpoint.from_dict(entry, spec=str(path))  # raises on an unknown field
