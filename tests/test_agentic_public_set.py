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

"""Reproduction mode of the Agentic Folding benchmark (agentic/benchmark/README.md), on a CPU host.

targets_public.tsv names the 32 public evaluation targets and the evaluation-input files of their staged inputs;
stage_public.py builds the staged set from the evaluation inputs and checks it against the paper cells' inputs.
new_campaign.sh links the source checkout's CCD files and prebuilt layer-norm kernel into the campaign checkout, and
stops when no CCD is available."""

import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "agentic/benchmark"
ROWS = list(csv.DictReader(open(BENCH / "targets_public.tsv"), delimiter="\t"))
sys.path.insert(0, str(BENCH))
import stage_public  # noqa: E402


def test_targets_public_rows():
    ext = [r["target"].upper() for r in csv.DictReader(open(REPO / "evals/structure_external/targets.tsv"),
                                                        delimiter="\t")]
    intl = [r["target"].upper() for r in csv.DictReader(open(REPO / "evals/structure_internal/targets.tsv"),
                                                         delimiter="\t") if r["reference"]]
    assert [r["target"] for r in ROWS] == ext + intl and len(ROWS) == 32
    for r in ROWS:
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", r["cutoff"]) and r["description"].strip()
        assert r["part"] == ("external" if r["target"] in ext else "internal")
        assert re.fullmatch(r"[0-9a-f]{64}", r["inputs_sha256"])
        j = json.loads((REPO / r["input_json"]).read_text())
        assert j[0]["name"] == r["target"]
        cell = "eval_external/" if r["part"] == "external" else "eval_internal/"
        files = stage_public.staged_files(r)
        assert all(src.startswith(cell) for base, src in (s for _, s in files) if base == "data")
        mm = [rel for rel, _ in files if rel.startswith("templates_mmseqs/")]
        assert mm and len([x for x in mm if x.endswith(".hits.tsv")]) == len(mm) // 2
        assert any(rel.startswith("msa/") and ".protein." not in rel for rel, _ in files)


def _fake_data_root(root):
    for r in ROWS:
        for _, (base, src) in stage_public.staged_files(r):
            if base == "data":
                (root / src).parent.mkdir(parents=True, exist_ok=True)
                (root / src).write_text("x\n")


def test_stage_layout_and_identity_check(tmp_path, capsys):
    data = tmp_path / "data"
    _fake_data_root(data)
    out = tmp_path / "set"
    rc = stage_public.main(["--data-root", str(data), "--out", str(out), "--targets", "9nbh,mol11bamhidimer,23vw"])
    assert rc == 1  # dummy bytes: the identity check must flag every target
    err = capsys.readouterr().err
    assert err.count("differ from the paper's") == 3
    rows = list(csv.DictReader(open(out / "targets.tsv"), delimiter="\t"))
    assert [r["target"] for r in rows] == ["23VW", "9NBH", "MOL11BAMHIDIMER"]
    assert list(rows[0]) == ["target", "part", "cutoff", "description"]
    for t, letters in (("9NBH", "ABCD"), ("MOL11BAMHIDIMER", "AB"), ("23VW", "A")):
        for L in letters:
            for rel in (f"msa/{L}.a3m", f"templates_johntbm/{L}.templates.csv",
                        f"templates_mmseqs/{L}.templates.csv.gz", f"templates_mmseqs/{L}.hits.tsv"):
                assert (out / t / rel).is_file(), (t, rel)
        assert (out / t / "input.json").read_bytes() == (BENCH / f"inputs_public/{t}/input.json").read_bytes()
    assert (out / "23VW/msa/D.protein.unpaired.a3m").is_file()
    assert stage_public.main(["--data-root", str(data), "--out", str(out)]) == 2  # refuses a non-empty folder


def test_stage_reports_missing_files(tmp_path, capsys):
    rc = stage_public.main(["--data-root", str(tmp_path / "empty"), "--out", str(tmp_path / "set"), "--targets", "9CFN"])
    assert rc == 1 and "missing 9CFN:" in capsys.readouterr().err


@pytest.mark.data
def test_stage_from_the_data_release_matches_the_paper(tmp_path):
    root = Path(os.environ["NUCLEO_DATA_ROOT"])
    need = [root / src for r in ROWS for _, (base, src) in stage_public.staged_files(r) if base == "data"]
    if not all(p.is_file() for p in need):
        pytest.skip("the data root does not hold the evaluation inputs (eval_*/ with hit tables)")
    assert stage_public.main(["--data-root", str(root), "--out", str(tmp_path / "set")]) == 0


# new_campaign.sh on a dummy target, in a throwaway repository that carries the harness of this checkout.
def _git(cwd, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t")
    subprocess.run(["git", "-C", str(cwd), *args], check=True, env=env, capture_output=True)


def _source_repo(tmp_path, with_ccd=True):
    src = tmp_path / "src"
    shutil.copytree(BENCH / "harness", src / "agentic/benchmark/harness")
    (src / "agentic/skills/predict-and-select").mkdir(parents=True)
    (src / "agentic/skills/predict-and-select/SKILL.md").write_text("---\nname: predict-and-select\n---\n")
    w = src / "release_data/checkpoints"
    w.mkdir(parents=True)
    (src / "nucleo/model/layer_norm").mkdir(parents=True)
    (src / "nucleo/model/layer_norm/__init__.py").write_text("")
    (w / "dummy.pt").write_bytes(b"weights")  # untracked, as the release weights are
    subprocess.run(["sha256sum", "dummy.pt"], cwd=str(w), check=True, stdout=open(w / "SHA256SUMS", "w"))
    _git(src, "init", "-q")
    _git(src, "add", "agentic", "nucleo", "release_data/checkpoints/SHA256SUMS")
    _git(src, "commit", "-q", "-m", "init")
    if with_ccd:
        c = src / "release_data/ccd_cache"
        c.mkdir()
        (c / "components.v20240608.cif").write_text("data_X\n")
        (c / "components.v20240608.cif.rdkit_mol.pkl").write_bytes(b"pkl")
    (src / "nucleo/model/layer_norm/fast_layer_norm_cuda_v2.so").write_bytes(b"\x7fELF")
    inputs = tmp_path / "inputs"
    (inputs / "DUMMY").mkdir(parents=True)
    (inputs / "DUMMY/input.json").write_text('[{"name": "DUMMY", "sequences": []}]')
    (inputs / "targets.tsv").write_text("target\tcutoff\tdescription\nDUMMY\t2025-06-30\ta dummy RNA\n")
    return src


def _new_campaign(tmp_path, src, name, data_root=None):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    if not (bindir / "python3").exists():
        (bindir / "python3").symlink_to(sys.executable)
    env = {k: v for k, v in os.environ.items() if not k.startswith("NUCLEO_")}
    env.update(PATH=f"{bindir}:/usr/bin:/bin", NUCLEO_AGENTIC_ROOT=str(tmp_path / "root"),
               NUCLEO_AGENTIC_INPUTS=str(tmp_path / "inputs"))
    if data_root:
        env["NUCLEO_DATA_ROOT"] = str(data_root)
    (tmp_path / "root").mkdir(exist_ok=True)
    return subprocess.run(["bash", "agentic/benchmark/harness/new_campaign.sh", "claude", "medium", "--name", name],
                          cwd=str(src), env=env, capture_output=True, text=True, timeout=300)


def test_new_campaign_links_ccd_and_kernel(tmp_path):
    src = _source_repo(tmp_path)
    p = _new_campaign(tmp_path, src, "t1")
    assert p.returncode == 0, p.stdout + p.stderr
    co = tmp_path / "root/t1/checkout"
    for f in ("components.v20240608.cif", "components.v20240608.cif.rdkit_mol.pkl"):
        link = co / "release_data/ccd_cache" / f
        assert link.is_symlink() and link.resolve() == (src / "release_data/ccd_cache" / f).resolve()
    so = co / "nucleo/model/layer_norm/fast_layer_norm_cuda_v2.so"
    assert so.is_symlink() and so.read_bytes() == b"\x7fELF"
    assert (co / "release_data/checkpoints/dummy.pt").is_symlink()
    assert (tmp_path / "root/t1/inputs/DUMMY/input.json").is_file()
    assert "INPUTS_SHA256=" in (tmp_path / "root/t1/config/campaign.env").read_text()


def test_new_campaign_without_ccd_stops(tmp_path):
    src = _source_repo(tmp_path, with_ccd=False)
    p = _new_campaign(tmp_path, src, "t2")
    assert p.returncode == 2, p.stdout + p.stderr
    assert "no CCD for the campaign" in p.stdout + p.stderr and "docs/install.md, section 4" in p.stdout + p.stderr
    assert not (tmp_path / "root/t2").exists()


def test_new_campaign_with_data_root_ccd(tmp_path):
    src = _source_repo(tmp_path, with_ccd=False)
    c = tmp_path / "data/ccd_cache"
    c.mkdir(parents=True)
    for f in ("components.v20240608.cif", "components.v20240608.cif.rdkit_mol.pkl", "clusters-by-entity-40.txt"):
        (c / f).write_text("x")
    p = _new_campaign(tmp_path, src, "t3", data_root=tmp_path / "data")
    assert p.returncode == 0, p.stdout + p.stderr
    assert not (tmp_path / "root/t3/checkout/release_data/ccd_cache").exists()
