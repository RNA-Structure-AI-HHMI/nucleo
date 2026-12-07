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

"""Shared pytest setup: the test markers and the guards that let the suite run on a CPU host without data.

  gpu           needs a CUDA device; skipped when torch sees none (also with CUDA_VISIBLE_DEVICES="")
  data          needs the data root ($NUCLEO_DATA_ROOT); skipped when it is not a directory
  data("ccd")   needs the CCD cache (components*.cif and its .rdkit_mol.pkl; docs/install.md)
                in release_data/ccd_cache/ or $NUCLEO_DATA_ROOT/ccd_cache/; data("root", "ccd") needs both
  data("train_pdb")  any other need is a path under the data root (a cell); skipped when it does not exist, so a
                data root that holds only the evaluation inputs runs the tests it can
  slow          takes minutes; deselect with -m "not slow"

On a CPU host without data, `python -m pytest tests` runs the CPU tier and reports the rest as skipped.
"""

import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MARKERS = (
    "gpu: needs a CUDA device (skipped without one)",
    "data(*needs): needs downloaded data, 'root' ($NUCLEO_DATA_ROOT, the default), 'ccd' or a path under the data root"
    " (skipped without it)",
    "slow: takes minutes (deselect with -m 'not slow')",
)


def pytest_configure(config):
    for line in MARKERS:
        config.addinivalue_line("markers", line)


def _data_root():
    root = os.environ.get("NUCLEO_DATA_ROOT")
    return Path(root) if root and os.path.isdir(root) else None


def _have_ccd():
    dirs = [REPO / "release_data" / "ccd_cache"] + ([_data_root() / "ccd_cache"] if _data_root() else [])
    return any(Path(f"{cif}.rdkit_mol.pkl").is_file() for d in dirs for cif in d.glob("components*.cif"))


def _missing(need):
    if need == "root":
        return None if _data_root() else "data root not found (set NUCLEO_DATA_ROOT)"
    if need == "ccd":
        return None if _have_ccd() else "CCD cache not found (docs/install.md)"
    if not _data_root():
        return "data root not found (set NUCLEO_DATA_ROOT)"
    return None if (_data_root() / need).exists() else f"{need} not found under the data root"


def pytest_collection_modifyitems(config, items):
    cuda = None
    for item in items:
        if item.get_closest_marker("gpu"):
            if cuda is None:
                import torch

                cuda = torch.cuda.is_available()
            if not cuda:
                item.add_marker(pytest.mark.skip(reason="needs a CUDA device"))
        for m in item.iter_markers("data"):
            reasons = [r for r in (_missing(n) for n in (m.args or ("root",))) if r]
            if reasons:
                item.add_marker(pytest.mark.skip(reason="; ".join(reasons)))
                break


def _torch_determinism(torch):
    return torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark


@pytest.fixture(autouse=True)
def _restore_torch_determinism():
    """seed_everything(..., deterministic=True) turns on deterministic algorithms for the whole process, and a later
    test whose kernel has no deterministic version (cuEquivariance's cuBLAS calls) then fails. Restore after each test."""
    torch = sys.modules.get("torch")
    before = _torch_determinism(torch) if torch else (False, False, False)
    yield
    torch = sys.modules.get("torch")
    if torch and _torch_determinism(torch) != before:
        torch.use_deterministic_algorithms(before[0])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = before[1], before[2]
