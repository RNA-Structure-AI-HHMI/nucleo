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

"""The CCD start-up check (runner/ccd_check.py) and the tutorial runner's exit status, on a CPU host.

Without the CCD files the runners used to load the checkpoint, fail every target while featurizing and exit 0. Now
predict_rna.py and fleet_predict.py stop before any checkpoint is read, with one message naming the paths searched,
exit 2; inference_rna.py and train_rna.py do the same.
tutorial/scripts/run_tutorial.sh passes a failed prediction on: predict_rna.py's status, or 1 when no structure was
written."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from runner import ccd_check  # noqa: E402


def _configs(tmp_path, cif=True, pkl=True, cluster=True):
    d = tmp_path / "ccd_cache"
    d.mkdir(exist_ok=True)
    paths = {
        "ccd_components_file": d / "components.v20240608.cif",
        "ccd_components_rdkit_mol_file": d / "components.v20240608.cif.rdkit_mol.pkl",
        "pdb_cluster_file": d / "clusters-by-entity-40.txt",
    }
    for key, want in zip(paths, (cif, pkl, cluster)):
        if want:
            paths[key].write_text("x")
    return {k: str(v) for k, v in paths.items()}


def test_complete_set_passes(tmp_path):
    cfg = _configs(tmp_path)
    assert ccd_check.missing_ccd_files(data_configs=cfg) == []
    ccd_check.require_ccd_files("predict_rna.py", data_configs=cfg)


def test_missing_files_stop_with_one_message(tmp_path, capsys):
    cfg = _configs(tmp_path, cif=False, pkl=False)
    with pytest.raises(SystemExit) as e:
        ccd_check.require_ccd_files("predict_rna.py", data_configs=cfg)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("[ccd] predict_rna.py:")
    for key in ("ccd_components_file", "ccd_components_rdkit_mol_file"):
        assert cfg[key] in err
    assert "docs/install.md, section 4" in err and "NUCLEO_DATA_ROOT" in err
    for _, d, _ in ccd_check.search_dirs():  # every folder configs_data.py searches is named
        assert d in err
    assert str(REPO / "release_data/ccd_cache") in err


# A runner started with the CCD paths pointed at files that do not exist: it must stop before the checkpoint.
CHILD = textwrap.dedent(
    """
    import runpy, sys
    sys.path.insert(0, sys.argv[1])
    import configs.configs_data as c
    for k in ("ccd_components_file", "ccd_components_rdkit_mol_file", "pdb_cluster_file"):
        c.data_configs[k] = "/nonexistent/ccd_cache/" + k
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


def test_predict_rna_stops_before_the_checkpoint(tmp_path):
    p = _run_child("runner/predict_rna.py", "--input_json_path", str(tmp_path / "in.json"), "--dump_dir",
                   str(tmp_path / "out"), "--load_checkpoint_dir", str(tmp_path / "no_ckpt"), "--model_name", "x")
    assert p.returncode == 2, p.stdout[-2000:] + p.stderr[-2000:]
    assert "[ccd] predict_rna.py:" in p.stderr and "/nonexistent/ccd_cache/ccd_components_file" in p.stderr
    assert "docs/install.md, section 4" in p.stderr
    assert "Loading from" not in p.stdout + p.stderr and "Checkpoint not found" not in p.stdout + p.stderr
    assert not (tmp_path / "out").exists()  # nothing written: no ERR/ either


def test_fleet_predict_stops_before_any_member(tmp_path):
    p = _run_child("fleet_predict.py", "--input_json", str(tmp_path / "in.json"), "--fleet_spec",
                   str(REPO / "fleet_specs/nucleo_casp_fleet.yaml"), env_extra={"OUTPUT_DIR": str(tmp_path / "out")})
    assert p.returncode == 2, p.stdout[-2000:] + p.stderr[-2000:]
    assert "[ccd] fleet_predict.py:" in p.stderr
    assert "launching predict_rna.py" not in p.stdout + p.stderr


# run_tutorial.sh against a stub repo whose runner/predict_rna.py does what each case needs.
STUB = {
    "fails": "import sys; print('[ccd] stub', file=sys.stderr); sys.exit(2)",
    "writes_nothing": textwrap.dedent(
        """
        import os, sys
        d = sys.argv[sys.argv.index('--dump_dir') + 1]
        os.makedirs(os.path.join(d, 'ERR'), exist_ok=True)
        open(os.path.join(d, 'ERR', 'T.txt'), 'a').write('FileNotFoundError: no structure for T\\n')
        """
    ),
    "writes_one": textwrap.dedent(
        """
        import os, sys
        d = os.path.join(sys.argv[sys.argv.index('--dump_dir') + 1], 'T', 'seed_101', 'predictions')
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, 'T_seed_101_sample_0.cif'), 'w').write('data_T\\n')
        """
    ),
}


def _stub_repo(tmp_path, case):
    repo = tmp_path / "repo"
    (repo / "runner").mkdir(parents=True)
    (repo / "runner/predict_rna.py").write_text(STUB[case])
    (repo / "tutorial/examples/EX").mkdir(parents=True)
    (repo / "tutorial/examples/EX/input_v.json").write_text("[]")
    (repo / "tutorial/launchers").mkdir(parents=True)
    (repo / "tutorial/launchers/nucleo_env.sh").write_text("CONDA_DEFAULT_ENV=nucleo\n")
    return repo


def _run_tutorial(tmp_path, repo):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    if not (bindir / "python").exists():
        (bindir / "python").symlink_to(sys.executable)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NUCLEO_", "CONDA"))}
    path = f"{bindir}:{os.environ.get('PATH', '/usr/bin:/bin')}"
    env.update(NUCLEO_REPO=str(repo), PATH=path, CUDA_VISIBLE_DEVICES="")
    return subprocess.run(["bash", str(REPO / "tutorial/scripts/run_tutorial.sh"), "EX", "v"], env=env,
                          capture_output=True, text=True, timeout=300)


@pytest.mark.parametrize("case,want_rc", [("fails", 2), ("writes_nothing", 1), ("writes_one", 0)])
def test_run_tutorial_exit_status(tmp_path, case, want_rc):
    repo = _stub_repo(tmp_path, case)
    p = _run_tutorial(tmp_path, repo)
    assert p.returncode == want_rc, p.stdout + p.stderr
    assert not (repo / "tutorial/outputs/EX/v/.run_tutorial_start").exists()
    if case == "writes_nothing":
        assert "wrote no structure" in p.stderr and "no structure for T" in p.stderr
    if case == "writes_one":
        assert "1 structures written" in p.stdout


def test_run_tutorial_ignores_an_earlier_runs_structures(tmp_path):
    """A structure left by an earlier run does not make a failed run count as done."""
    repo = _stub_repo(tmp_path, "writes_nothing")
    old = repo / "tutorial/outputs/EX/v/T/seed_101/predictions/T_seed_101_sample_0.cif"
    old.parent.mkdir(parents=True)
    old.write_text("data_T\n")
    os.utime(old, (1, 1))
    p = _run_tutorial(tmp_path, repo)
    assert p.returncode == 1, p.stdout + p.stderr
