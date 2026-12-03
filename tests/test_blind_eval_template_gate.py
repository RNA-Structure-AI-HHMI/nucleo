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

"""blind_eval template gate (Phase 6 B2), CPU only: a target staged with an MMseqs2 template folder (CSVs plus the
search's conditioning.json, which names template_gate eval) gives every CASP fleet member an input without a template
gate (the members' spec gate is none) and Nucleo post-CASP the eval gate. A supplied template CIF
(templates_user/conditioning.json with template_cif) is still merged into the arm's input."""

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CSV = "ID,resname,resid,x_1,y_1,z_1,local_identity_1,n_aligned_1\n" + "".join(
    f"{i},G,{i},{i}.0,0.0,0.0,0.95,30\n" for i in range(1, 31)
)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # the module's dataclasses look themselves up in sys.modules
    spec.loader.exec_module(mod)
    return mod


def _members(spec):
    # Checkpoint.from_dict without validate(): no weights needed
    return [fp().Checkpoint.from_dict(c) for c in yaml.safe_load(open(REPO / spec))["checkpoints"]]


_FP = {}


def fp():
    if not _FP:
        _FP["m"] = _load("fleet_predict", REPO / "fleet_predict.py")
    return _FP["m"]


def stage():
    return _load("blind_eval_stage", REPO / "blind_eval/stage.py")


def staged_target(tmp_path):
    d = tmp_path / "inputs" / "T1"
    td = d / "templates_mmseqs"
    td.mkdir(parents=True)
    seq = "G" * 30
    (d / "input.json").write_text(
        json.dumps([{"name": "T1", "sequences": [{"rnaSequence": {"sequence": seq, "count": 1}}]}])
    )
    with gzip.open(td / "A.templates.csv.gz", "wt") as f:
        f.write(CSV)
    # as scripts/templates/mmseqs_one.py writes it
    cond = {"template_csv_files": {"A": str(td / "A.templates.csv.gz")}, "template_max_slots": 4,
            "template_gate": "eval"}
    (td / "conditioning.json").write_text(json.dumps(cond))
    return d, td


def variant_inputs(d, td, spec):
    """What fleet_predict.py writes to _inputs/<member>.json for this arm (the template part)."""
    out = d / "out"
    out.mkdir(exist_ok=True)
    inp = stage().arm_input(d / "input.json", td, out / "_input.json")
    data = json.loads(Path(inp).read_text())
    m = fp()
    tpl = m.discover_rna_paths(m.extract_rna_chain_letters(data), m.extract_target_name(data), td, "template")
    assert any(m.template_has_coords(p) for p in tpl.values())
    res = {}
    for c in _members(spec):
        v = m.build_variant_json(data, c, {}, tpl)
        res[c.id] = (c, v[0].get("conditioning") or {})
    return inp, res


def test_mmseqs_folder_not_merged(tmp_path):
    d, td = staged_target(tmp_path)
    assert stage().arm_input(d / "input.json", td, d / "_input.json") == d / "input.json"
    assert not (d / "_input.json").exists()


def test_fleet_members_get_no_gate(tmp_path):
    d, td = staged_target(tmp_path)
    inp, res = variant_inputs(d, td, "fleet_specs/nucleo_casp_fleet.yaml")
    assert Path(inp) == d / "input.json"
    assert len(res) == 5
    for cid, (c, cond) in res.items():
        assert "template_gate" not in cond, cid
        if c.use_template:
            assert cond["template_csv_files"] == {"A": str((td / "A.templates.csv.gz").resolve())}, cid
        else:
            assert "template_csv_files" not in cond, cid


def test_post_casp_gets_eval_gate(tmp_path):
    d, td = staged_target(tmp_path)
    _, res = variant_inputs(d, td, "fleet_specs/nucleo_post_casp.yaml")
    assert [cond.get("template_gate") for _, cond in res.values()] == ["eval"]


def test_input_gate_dropped_for_gate_none_member(tmp_path):
    """An input JSON that already carries template_gate (for example a merged block) does not pass it on to a member
    whose spec gate is none."""
    d, td = staged_target(tmp_path)
    blocks = json.loads((d / "input.json").read_text())
    blocks[0]["conditioning"] = json.loads((td / "conditioning.json").read_text())
    m = fp()
    tpl = m.discover_rna_paths(["A"], "T1", td, "template")
    for c in _members("fleet_specs/nucleo_casp_fleet.yaml"):
        cond = m.build_variant_json(blocks, c, {}, tpl)[0]["conditioning"]
        if c.use_template:
            assert "template_gate" not in cond, c.id


def test_supplied_cif_merged(tmp_path):
    d, _ = staged_target(tmp_path)
    u = d / "templates_user"
    u.mkdir()
    cif = {"template_cif": str(u / "template.cif"), "template_chain_mapping": {"A": "A"}}
    (u / "conditioning.json").write_text(json.dumps(cif))
    inp = stage().arm_input(d / "input.json", u, d / "_input.json")
    assert inp == d / "_input.json"
    cond = json.loads(inp.read_text())[0]["conditioning"]
    assert cond["template_cif"] == cif["template_cif"] and cond["template_chain_mapping"] == {"A": "A"}
