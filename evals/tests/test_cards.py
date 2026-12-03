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

"""Cards and protocol: both release cards load; the checkpoint card's inference_rna flags carry the protocol's base
flags, the part's test set and the forced flags in order; the fleet card keys its members by the spec's model names;
the protocol's eval sha ignores the executor and path blocks."""

import copy
import shlex

import pytest
import yaml

from evals.lib.card import load
from evals.lib.protocol import Protocol
from evals.lib.util import EVALS

P = Protocol()


def test_post_casp_flags():
    c = load(EVALS / "cards/nucleo_post_casp.yaml")
    _, part = P.part("structure_external")
    argv = c.inference_rna_args(
        P, part, 101, "external_s101", "/tmp/x", c.template_source(P.eval("structure_external"))
    )
    s = shlex.join(argv)
    assert argv[:2] == ["--model_name", "protenix_base_default_v1.0.0"]
    assert "--load_checkpoint_path" in argv and argv[argv.index("--load_params_only") + 1] == "true"
    assert P["inference_rna"]["base_args"].split()[0] in argv
    assert argv[argv.index("--data.test_sets") + 1] == "eval_external"
    assert argv[-4:] == ["--seed", "101", "--load_strict", "true"]
    assert "--model.contact_map_module.enable true" in s and "--data.msa.enable true" in s


def test_john_tbm_overrides_internal_only(monkeypatch):
    monkeypatch.setenv("NUCLEO_DATA_ROOT", "/data")
    c = load(EVALS / "cards/nucleo_post_casp.yaml")
    _, pi = P.part("structure_internal")
    _, pe = P.part("structure_external")
    p = Protocol()
    _, pi = p.part("structure_internal")
    a = c.template_args(pi, "john_tbm")
    assert "--data.eval_internal.base_info.template_homolog_fallback.enabled" in a
    assert (
        a[a.index("--data.eval_internal.base_info.templates_dir_mmseqs") + 1] == "/data/eval_internal/templates_johntbm"
    )
    with pytest.raises(ValueError):
        c.template_args(pe, "john_tbm")


def test_fleet_card():
    c = load(EVALS / "cards/nucleo_casp_fleet.yaml")
    names = [m["model_name"] for m in c.fleet_members().values()]
    assert sorted(names) == sorted(["PDB-1", "PDB-2", "Distilled-1", "Distilled-2", "Distilled-3"])
    assert c.template_source({}) == "john_tbm"
    argv = c.fleet_predict_args("spec.yaml", "in.json", [101, 102, 103], 5)
    assert argv[:1] == ["fleet_predict.py"] and argv[argv.index("--seeds") + 1] == "101,102,103"


def test_template_card_refused():
    with pytest.raises(ValueError, match="TODO"):
        load(EVALS / "cards/_template.yaml")


def test_eval_sha_ignores_executors(tmp_path):
    raw = copy.deepcopy(P.raw)
    raw["executors"]["lsf"]["gpu_queue"] = "another_queue"
    raw["paths"]["runs_root"] = "/elsewhere"
    p = tmp_path / "protocol.yaml"
    p.write_text(yaml.safe_dump(raw))
    q = Protocol(p)
    assert all(q.eval_sha(e) == P.eval_sha(e) for e in P.evals)
    raw["bootstrap"]["n"] = 100
    p.write_text(yaml.safe_dump(raw))
    assert Protocol(p).eval_sha("structure_internal") != P.eval_sha("structure_internal")
    assert P["bootstrap"]["unit"] == "target"


def test_queues(monkeypatch):
    monkeypatch.delenv("NUCLEO_GPU_QUEUE", raising=False)
    with pytest.raises(ValueError, match="NUCLEO_GPU_QUEUE"):
        P.check_queue(P.executor("lsf")["gpu_queue"])
    monkeypatch.setenv("NUCLEO_GPU_QUEUE", "gpuq")
    assert P.check_queue(P.executor("lsf")["gpu_queue"]) == "gpuq"
