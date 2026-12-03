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

"""The start-up check of option values (runner/option_check.py), on a CPU host.

An option value the model or the relax code refuses must stop a runner before a checkpoint is loaded or a target is
read, with one message and exit status 2. In predict_rna.py the refusal inside the forward pass is caught per target:
without the start-up check the run ends with exit status 0 and no structure."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml
from ml_collections.config_dict import ConfigDict

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from runner import option_check  # noqa: E402


def _cfg(**over):
    cfg = {
        "triangle_attention": "cuequivariance",
        "data": {"template": {"atom_template_inject_mode": "input"}},
        "postprocess": {"recipe": "none", "model_family": "auto"},
    }
    for key, value in over.items():
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return ConfigDict(cfg)


def test_supported_values_pass():
    for over in ({}, {"data.template.atom_template_inject_mode": "both"}, {"triangle_attention": "torch"},
                 {"triangle_attention": "triattention"},
                 {"postprocess.recipe": "openmm", "postprocess.model_family": "v1"}):
        option_check.require_supported_options("predict_rna.py", _cfg(**over))


@pytest.mark.parametrize("key, value", [
    ("data.template.atom_template_inject_mode", "none"),
    ("data.template.atom_template_inject_mode", "diffusion_cache"),
    ("triangle_attention", "deepspeed"),
    ("postprocess.recipe", "arena+openmm"),
    ("postprocess.model_family", "v0"),
])
def test_unsupported_value_stops_with_one_message(key, value, capsys):
    with pytest.raises(SystemExit) as e:
        option_check.require_supported_options("predict_rna.py", _cfg(**{key: value}))
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("[options] predict_rna.py:") and f"--{key} {value!r} is not supported" in err


def test_absent_key_is_skipped():
    cfg = _cfg()
    del cfg["postprocess"]  # the trainer and the evaluation runner have no relax options
    option_check.require_supported_options("train_rna.py", cfg)


def test_member_flags_are_checked(capsys):
    option_check.require_supported_flags("fleet_predict.py", "m1", {"model.N_cycle": 10})
    with pytest.raises(SystemExit) as e:
        option_check.require_supported_flags("fleet_predict.py", "m1", {"triangle_attention": "deepspeed"})
    assert e.value.code == 2 and "member m1" in capsys.readouterr().err


# A runner started with an unsupported value. The CCD check is switched off so that the test needs no CCD files; the
# checkpoint folder does not exist, so reaching the model would fail differently.
CHILD = textwrap.dedent(
    """
    import runpy, sys
    sys.path.insert(0, sys.argv[1])
    import runner.ccd_check
    runner.ccd_check.require_ccd_files = lambda *a, **k: None
    script = sys.argv[2]
    sys.argv = [script] + sys.argv[3:]
    runpy.run_path(script, run_name="__main__")
    """
)


def _run_child(script, *args, env_extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("NUCLEO_")}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO), **(env_extra or {}))
    return subprocess.run([sys.executable, "-c", CHILD, str(REPO), str(REPO / script), *args], cwd=str(REPO),
                          env=env, capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("key, value", [
    ("data.template.atom_template_inject_mode", "none"),
    ("data.template.atom_template_inject_mode", "diffusion_cache"),
    ("triangle_attention", "deepspeed"),
])
def test_predict_rna_stops_at_start(tmp_path, key, value):
    p = _run_child("runner/predict_rna.py", "--input_json_path", str(tmp_path / "in.json"), "--dump_dir",
                   str(tmp_path / "out"), "--load_checkpoint_dir", str(tmp_path / "no_ckpt"), "--model_name", "x",
                   f"--{key}", value)
    assert p.returncode == 2, p.stdout[-2000:] + p.stderr[-2000:]
    assert "[options] predict_rna.py:" in p.stderr and f"--{key} {value!r} is not supported" in p.stderr
    assert "Loading from" not in p.stdout + p.stderr and "Checkpoint not found" not in p.stdout + p.stderr
    assert not (tmp_path / "out").exists()  # nothing written: no ERR/ either


def test_fleet_predict_stops_before_any_member(tmp_path):
    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt" / "m.pt").write_bytes(b"")  # the spec check needs the file; it carries no config
    spec = {"checkpoints": [{"id": "m1", "ckpt_dir": str(tmp_path / "ckpt"), "model_name": "m", "use_msa": False,
                             "use_template": False, "rnaonly": True,
                             "extra_args": "--data.template.atom_template_inject_mode none"}]}
    (tmp_path / "spec.yaml").write_text(yaml.safe_dump(spec))
    p = _run_child("fleet_predict.py", "--input_json", str(tmp_path / "in.json"), "--fleet_spec",
                   str(tmp_path / "spec.yaml"), env_extra={"OUTPUT_DIR": str(tmp_path / "out")})
    assert p.returncode == 2, p.stdout[-2000:] + p.stderr[-2000:]
    assert "[options] fleet_predict.py: member m1" in p.stderr and "atom_template_inject_mode" in p.stderr
    assert "launching predict_rna.py" not in p.stdout + p.stderr
