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

"""scripts/fetch_weights.sh and scripts/fetch_eval_data.sh against local stand-ins of the model repository and the
nucleo-eval dataset repository.

The endpoint is a file:// folder laid out as <endpoint>/<repo>/resolve/<revision>/<path> (datasets/<repo>/... for a
dataset), the files are a few bytes each and the digest lists are temporary, so the tests run offline on a CPU host."""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEIGHTS = REPO / "scripts/fetch_weights.sh"
EVAL = REPO / "scripts/fetch_eval_data.sh"
HF_REPO, REV = "owner/nucleo", "v-test"
FILES = ["nucleo_post_casp.pt", "casp_fleet/PDB-1.pt"]
KERNEL = "kernels/torch2.7.1_cu128/fast_layer_norm_cuda_v2.so"
BASE = "protenix_base_20250630_v1.0.0.pt"
CCD = ["ccd_cache/components.v20240608.cif", "ccd_cache/components.v20240608.cif.rdkit_mol.pkl"]

pytestmark = pytest.mark.skipif(shutil.which("curl") is None, reason="curl not installed")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def mirror(tmp_path):
    """A stand-in repository with two checkpoints, the kernel and the CCD, its digest list, and the Protenix base digest."""
    root = tmp_path / "endpoint" / HF_REPO / "resolve" / REV
    content = {f: (f * 50).encode() for f in FILES + [KERNEL] + CCD}
    for f, data in content.items():
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_bytes(data)
    base = b"protenix base stand-in"
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(
        "# test digests\n" + "".join(f"{_sha(d)}  {f}\n" for f, d in content.items()) + f"{_sha(base)}  {BASE}\n"
    )
    return {"tmp": tmp_path, "root": root, "content": content, "sums": sums, "base": base}


def _env(m, **extra):
    env = dict(os.environ)
    env.pop("NUCLEO_WEIGHTS_SOURCE", None)
    env.update(
        NUCLEO_HF_ENDPOINT=f"file://{m['tmp'] / 'endpoint'}",
        NUCLEO_HF_REPO=HF_REPO,
        NUCLEO_HF_REVISION=REV,
        NUCLEO_WEIGHTS_FILES=" ".join(FILES),
        NUCLEO_WEIGHTS_SUMS=str(m["sums"]),
        NUCLEO_WEIGHTS_KERNEL_DIR=str(m["tmp"] / "kernel_dest"),
        NUCLEO_WEIGHTS_CCD_DIR=str(m["tmp"] / "ccd_dest"),
    )
    env.update(extra)
    return env


def _run(script, args, env):
    return subprocess.run(["bash", str(script), *args], env=env, capture_output=True, text=True)


def test_download_places_every_file_after_the_check(mirror):
    dest = mirror["tmp"] / "dest"
    r = _run(WEIGHTS, ["--dest", str(dest)], _env(mirror))
    assert r.returncode == 0, r.stderr
    for f in FILES:
        assert (dest / f).read_bytes() == mirror["content"][f] and not (dest / f).is_symlink()
    assert (mirror["tmp"] / "kernel_dest" / Path(KERNEL).name).read_bytes() == mirror["content"][KERNEL]
    for f in CCD:
        assert (mirror["tmp"] / "ccd_dest" / Path(f).name).read_bytes() == mirror["content"][f]
        assert not (dest / f).exists()
    assert not (dest / ".download").exists()
    assert f"note: {BASE} is not here" in r.stdout and "--with-base" in r.stdout
    assert not (dest / BASE).exists()


def test_ccd_already_in_place_is_kept_and_no_ccd_skips_it(mirror):
    dest, ccd = mirror["tmp"] / "dest", mirror["tmp"] / "ccd_dest"
    ccd.mkdir()
    for f in CCD:
        (ccd / Path(f).name).write_bytes(mirror["content"][f])
        (mirror["root"] / f).write_bytes(b"would fail the digest check if downloaded")
    r = _run(WEIGHTS, ["--dest", str(dest)], _env(mirror))
    assert r.returncode == 0, r.stderr
    assert all(f"have {f} in {ccd}" in r.stdout for f in CCD)
    assert all((ccd / Path(f).name).read_bytes() == mirror["content"][f] for f in CCD)
    r = _run(WEIGHTS, ["--dest", str(mirror["tmp"] / "dest2"), "--no-ccd"], _env(mirror, NUCLEO_WEIGHTS_CCD_DIR=str(mirror["tmp"] / "ccd2")))
    assert r.returncode == 0, r.stderr
    assert "CCD not placed (--no-ccd)" in r.stdout and not (mirror["tmp"] / "ccd2").exists()


def test_a_wrong_ccd_digest_places_nothing(mirror):
    (mirror["root"] / CCD[1]).write_bytes(b"tampered")
    r = _run(WEIGHTS, ["--dest", str(mirror["tmp"] / "dest")], _env(mirror))
    assert r.returncode == 1 and f"FAILED {CCD[1]}" in r.stderr
    assert not (mirror["tmp"] / "ccd_dest").exists() and not (mirror["tmp"] / "dest" / FILES[0]).exists()


def test_with_base_downloads_the_protenix_base(mirror):
    (mirror["root"] / BASE).write_bytes(mirror["base"])
    dest = mirror["tmp"] / "dest"
    r = _run(WEIGHTS, ["--dest", str(dest), "--with-base"], _env(mirror))
    assert r.returncode == 0, r.stderr
    assert (dest / BASE).read_bytes() == mirror["base"] and f"OK {BASE}" in r.stdout


def test_a_wrong_digest_places_nothing(mirror):
    (mirror["root"] / FILES[1]).write_bytes(b"tampered")
    dest = mirror["tmp"] / "dest"
    r = _run(WEIGHTS, ["--dest", str(dest)], _env(mirror))
    assert r.returncode == 1
    assert f"FAILED {FILES[1]}" in r.stderr and "nothing placed" in r.stderr
    assert not any((dest / f).exists() for f in FILES)


def test_a_partial_download_resumes(mirror):
    dest = mirror["tmp"] / "dest"
    part = dest / ".download" / FILES[0]
    part.parent.mkdir(parents=True)
    part.write_bytes(mirror["content"][FILES[0]][:17])
    r = _run(WEIGHTS, ["--dest", str(dest)], _env(mirror))
    assert r.returncode == 0, r.stderr
    assert (dest / FILES[0]).read_bytes() == mirror["content"][FILES[0]]


def test_source_folder_links_as_before_and_checks_the_base(mirror):
    dest = mirror["tmp"] / "dest"
    (mirror["root"] / BASE).write_bytes(mirror["base"])
    r = _run(WEIGHTS, ["--source", str(mirror["root"]), "--dest", str(dest)], _env(mirror))
    assert r.returncode == 0, r.stderr
    for f in FILES + [BASE]:
        assert (dest / f).is_symlink() and (dest / f).resolve() == (mirror["root"] / f).resolve()
    for f in CCD:
        link = mirror["tmp"] / "ccd_dest" / Path(f).name
        assert link.is_symlink() and link.resolve() == (mirror["root"] / f).resolve()
    assert f"OK {BASE}" in r.stdout
    (mirror["root"] / BASE).write_bytes(b"another base")
    r = _run(WEIGHTS, ["--source", str(mirror["root"]), "--dest", str(mirror["tmp"] / "dest2")], _env(mirror))
    assert r.returncode == 1 and f"FAILED {BASE}" in r.stderr


def test_eval_inputs_download_and_check(mirror):
    """The inputs come from the data/ folder of <owner>/nucleo-eval, a dataset repository of the model's owner."""
    data = {"README.md": b"inputs\n", "eval_external/test_processed/x.pkl.gz": b"\x1f\x8b stand-in"}
    root = mirror["tmp"] / "endpoint" / "datasets" / "owner" / "nucleo-eval" / "resolve" / REV
    for f, d in data.items():
        p = root / "data" / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(d)
    sums = mirror["tmp"] / "eval.SHA256SUMS"
    sums.write_text("".join(f"{_sha(d)}  {f}\n" for f, d in data.items()))
    dest = mirror["tmp"] / "data_root"
    r = _run(EVAL, ["--dest", str(dest)], _env(mirror, NUCLEO_EVAL_SUMS=str(sums)))
    assert r.returncode == 0, r.stderr
    for f, d in data.items():
        assert (dest / f).read_bytes() == d
    (root / "data" / "README.md").write_bytes(b"changed\n")
    r = _run(EVAL, ["--dest", str(mirror["tmp"] / "other")], _env(mirror, NUCLEO_EVAL_SUMS=str(sums)))
    assert r.returncode == 1 and "FAILED README.md" in r.stderr


def test_a_download_run_requests_config_json_once(mirror, tmp_path):
    """The Hub counts a model download by a request for config.json: a download run makes exactly one, a run from a
    source folder makes none, and a mirror without the file still succeeds."""
    shim, log = tmp_path / "bin", tmp_path / "curl.log"
    shim.mkdir()
    (shim / "curl").write_text(f'#!/bin/bash\necho "$@" >> {log}\nexec {shutil.which("curl")} "$@"\n')
    (shim / "curl").chmod(0o755)
    env = _env(mirror, PATH=f"{shim}:{os.environ['PATH']}")
    r = _run(WEIGHTS, ["--dest", str(tmp_path / "dest")], env)
    assert r.returncode == 0, r.stderr
    assert sum("/config.json" in line for line in log.read_text().splitlines()) == 1
    log.unlink()
    r = _run(WEIGHTS, ["--source", str(mirror["root"]), "--dest", str(tmp_path / "dest2")], env)
    assert r.returncode == 0, r.stderr
    assert not log.exists() or "/config.json" not in log.read_text()
