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

"""Start-up check for the chemical component dictionary (CCD) files the runners read.

configs/configs_data.py picks the CCD cache at import (docs/install.md, section 4): $NUCLEO_DATA_ROOT/ccd_cache/ when
it holds a components file, its rdkit pickle and clusters-by-entity-40.txt, else release_data/ccd_cache/ in the code
directory. Without these files every target would fail while featurizing. The runners call require_ccd_files() before
they build the model or load a checkpoint: a missing file stops the run with one message naming the paths searched,
exit status 2.
"""

import os
import sys
from typing import Iterable, Optional

from configs import configs_data

CCD_NAMES = ("components.cif", "components.v20240608.cif")
CLUSTER_NAME = "clusters-by-entity-40.txt"
INSTALL_DOC = "docs/install.md, section 4"


def search_dirs() -> list:
    """(label, directory, needs the cluster file to be chosen) in the order configs_data.py tries them."""
    root = configs_data.DATA_ROOT_DIR
    first = (
        f"$NUCLEO_DATA_ROOT/ccd_cache, NUCLEO_DATA_ROOT={root}"
        if root
        else "NUCLEO_DATA_ROOT unset: ccd_cache/ in the working directory"
    )
    return [
        (first, os.path.abspath(os.path.join(root, "ccd_cache")), True),
        (
            "release_data/ccd_cache in the code directory",
            os.path.join(configs_data.REPO_ROOT, "release_data/ccd_cache"),
            False,
        ),
    ]


def missing_ccd_files(data_configs: Optional[dict] = None) -> list:
    """The resolved CCD paths (components file, its rdkit pickle) that do not exist."""
    d = data_configs if data_configs is not None else configs_data.data_configs
    keys = ["ccd_components_file", "ccd_components_rdkit_mol_file"]
    return [os.path.abspath(d[k]) for k in keys if not os.path.isfile(d[k])]


def ccd_error_message(missing: Iterable[str], runner: str) -> str:
    """The one message require_ccd_files prints: the missing paths, every folder searched in order, and the fix."""
    lines = [
        f"[ccd] {runner}: chemical component dictionary (CCD) files missing; nothing was run. Missing:",
        *(f"  {p}" for p in missing),
        "Searched, in this order (configs/configs_data.py; the first folder with a complete set is used):",
    ]
    for label, d, with_cluster in search_dirs():
        want = " or ".join(CCD_NAMES) + " (each with its .rdkit_mol.pkl)"
        extra = f", plus {CLUSTER_NAME}" if with_cluster else ""
        lines.append(f"  {d}  [{label}]: {want}{extra}")
    lines += [
        f"Install the CCD into release_data/ccd_cache ({INSTALL_DOC}).",
    ]
    return "\n".join(lines)


def require_ccd_files(runner: str, data_configs: Optional[dict] = None) -> None:
    """Stop the process (exit 2) with one clear message when a CCD file the run needs is missing."""
    missing = missing_ccd_files(data_configs)
    if missing:
        print(ccd_error_message(missing, runner), file=sys.stderr, flush=True)
        raise SystemExit(2)
