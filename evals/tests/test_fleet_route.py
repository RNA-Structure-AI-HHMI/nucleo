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

"""The fleet route (evals/scoring/fleet.py), data-free: one fleet_predict.py task per target with an input folder
(missing_inputs() lists the others), each attempt in its own folder; collect reads every member's samples of the used
attempt from fleet_predict.py's output layout under the members' release names and marks the fleet's shipped five
(one per member)."""

import json
from pathlib import Path

import pytest

from evals.lib.card import load
from evals.lib.context import Ctx
from evals.lib.protocol import Protocol
from evals.lib.util import EVALS
from evals.scoring import fleet as F
from evals.scoring import pipeline as PL


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setenv("NUCLEO_EVALS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("NUCLEO_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.delenv("NUCLEO_INTERNAL_EVAL_DIR", raising=False)
    return Ctx("structure_external", load(EVALS / "cards/nucleo_casp_fleet.yaml"), Protocol(), "local")


def test_tasks(ctx, tmp_path):
    for t in ("9cfn", "9e74"):
        d = tmp_path / "data/eval_external/fleet_inputs" / t
        d.mkdir(parents=True)
        (d / "input.json").write_text(json.dumps([{"name": t.upper(), "sequences": []}]))
    ts = F.tasks(ctx.card, ctx.protocol, ctx)
    assert [t.id for t in ts] == ["external_9cfn", "external_9e74"]
    t = ts[0]
    assert t.cmd[:2] == ["python", "fleet_predict.py"] and t.cmd[t.cmd.index("--seeds") + 1] == "101,102,103"
    assert "--max_per_ckpt" in t.cmd and t.env["OUTPUT_DIR"] == "{attempt_dir}" and t.attempts.endswith("external/9cfn")
    assert (
        t.env["INPUT_MSA_DIR"] == t.env["INPUT_TEMPLATES_DIR"] == str(tmp_path / "data/eval_external/fleet_inputs/9cfn")
    )
    miss = F.missing_inputs(ctx)
    assert len(miss) == 25 and "9cfn" not in miss and not ctx.run_dir.exists()


def write_attempt(ctx, n, members_done=None, text=""):
    members = ctx.card.fleet_members()
    base = ctx.run_dir / "external" / "9cfn" / f"attempt_{n}"
    for k, sid in enumerate(members):
        if members_done is not None and k not in members_done:
            continue
        for seed in (101, 102, 103):
            d = base / sid / "9CFN" / f"seed_{seed}" / "predictions"
            d.mkdir(parents=True)
            for s in range(5):
                (d / f"9CFN_sample_{s}.cif").write_text(text)
                (d / f"9CFN_summary_confidence_sample_{s}.json").write_text(
                    json.dumps({"plddt": 50 + k * 10 + s + seed / 1000, "ptm": 0.5, "gpde": 1.0, "ptm_rna": 0.4})
                )


def test_collect(ctx):
    members = ctx.card.fleet_members()
    write_attempt(ctx, 1)
    df = PL.collect(ctx.card, ctx.protocol, ctx)
    assert len(df) == 75 and set(df.member) == {m["model_name"] for m in members.values()}
    ship = df[df.shipped]
    assert len(ship) == 5 and ship.member.nunique() == 5
    assert set(ship["sample"]) == {4} and set(ship.seed) == {103}


def test_used_attempt(ctx):
    write_attempt(ctx, 1, members_done={0, 1}, text="a1")
    write_attempt(ctx, 2, text="a2")
    write_attempt(ctx, 3, members_done=set())  # refused before predicting: no structures
    df = PL.collect(ctx.card, ctx.protocol, ctx)
    assert len(df) == 75 and {Path(m).parts[-6] for m in df.model} == {"attempt_2"}
    assert {Path(m).read_text() for m in df.model} == {"a2"}


def test_fleet_attempt_folders(ctx, tmp_path):
    from evals.lib import lsf

    root = tmp_path / "t"
    assert lsf.new_attempt(root).name == "attempt_1" and lsf.new_attempt(root).name == "attempt_2"
    (root / "_task").mkdir()
    assert [d.name for d in lsf.attempt_dirs(root)] == ["attempt_1", "attempt_2"]


def test_input_msa_paths_relative_to_json(tmp_path, monkeypatch):
    """A staged input folder names its protein MSA relative to input.json: fleet_predict.py reads it from that folder,
    whatever the working directory; absolute paths stay as given."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("fleet_predict", EVALS.parent / "fleet_predict.py")
    fp = importlib.util.module_from_spec(spec)
    # registered before exec: the module's dataclasses look themselves up in sys.modules (Python 3.11)
    monkeypatch.setitem(sys.modules, "fleet_predict", fp)
    spec.loader.exec_module(fp)
    d = tmp_path / "fleet_inputs" / "9liq"
    d.mkdir(parents=True)
    data = [
        {
            "name": "9LIQ",
            "sequences": [
                {"rnaSequence": {"sequence": "GGCC", "count": 1}},
                {
                    "proteinChain": {
                        "sequence": "MAV",
                        "count": 1,
                        "unpairedMsaPath": "protein_1/non_pairing.a3m",
                        "pairedMsaPath": "/abs/pairing.a3m",
                    }
                },
            ],
        }
    ]
    assert fp.resolve_msa_paths(data, d) == 1
    c = data[0]["sequences"][1]["proteinChain"]
    assert (
        c["unpairedMsaPath"] == str((d / "protein_1/non_pairing.a3m").resolve())
        and c["pairedMsaPath"] == "/abs/pairing.a3m"
    )
    assert "unpairedMsaPath" not in data[0]["sequences"][0]["rnaSequence"]
