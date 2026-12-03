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

"""Pure-stdlib parser for atlas-distillation PDB files.

The atlas pipeline emits `*.relaxed.pdb.gz` with:
  - ATOM records only (RNA-only, no HETATM, no proteins).
  - One residue per resnum, no insertion codes.
  - B-factor column populated with per-atom pLDDT (restored after the OpenMM relax).

It matches the `cpdb.parse(...)` output on `(atom_name, x, y, z)` and also
returns the per-atom B-factor (which cpdb.parse drops in some configurations),
without depending on biopandas / cpdb.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Optional, Union


def parse_atlas_pdb_gz(
    pdb_path: Union[str, Path],
) -> Optional[list[dict]]:
    """Read a (gzipped or plain) PDB file emitted by the atlas pipeline.

    Returns a list of per-residue dicts, sorted by residue number:
        [
            {
                "resnum": int,
                "atoms": {atom_name: (x, y, z, b_factor), ...},
            },
            ...
        ]

    Returns None if the file is missing or contains no ATOM records.

    Strict PDB column slicing per the v3.30 spec:
        cols 0:6   record name
        cols 6:11  serial
        cols 12:16 atom name
        cols 16    altLoc
        cols 17:20 residue name
        cols 21    chain
        cols 22:26 resseq (residue number)
        cols 26    icode
        cols 30:38 x
        cols 38:46 y
        cols 46:54 z
        cols 54:60 occupancy
        cols 60:66 tempFactor (B-factor; atlas: pLDDT)
        cols 76:78 element
    """
    path = Path(pdb_path)
    if not path.exists():
        return None
    opener = gzip.open if str(path).endswith(".gz") else open
    by_res: dict[int, dict[str, tuple[float, float, float, float]]] = {}
    try:
        with opener(path, "rt") as f:
            for ln in f:
                if not ln.startswith("ATOM"):
                    continue
                # Skip altloc != ' ' or 'A' (mirror cpdb default: keep blank/first)
                altloc = ln[16] if len(ln) > 16 else " "
                if altloc not in (" ", "A"):
                    continue
                try:
                    atom_name = ln[12:16].strip()
                    resnum = int(ln[22:26])
                    x = float(ln[30:38])
                    y = float(ln[38:46])
                    z = float(ln[46:54])
                    # B-factor column may be empty/whitespace in some files
                    b_str = ln[60:66].strip()
                    b = float(b_str) if b_str else 0.0
                except (ValueError, IndexError):
                    # Malformed line: skip silently (matches cpdb behavior).
                    continue
                by_res.setdefault(resnum, {})[atom_name] = (x, y, z, b)
    except OSError:
        return None
    if not by_res:
        return None
    return [{"resnum": rn, "atoms": atoms} for rn, atoms in sorted(by_res.items())]
