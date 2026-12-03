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

"""mmCIF struct_conn 'metalc' records must not become bonds.

parser.py builds a PDBX_COVALENT_TYPES shim when biotite lacks it; 'metalc' must leave both the shim and
PDBX_BOND_TYPE_ID_TO_TYPE, the map biotite >= 1.4 filters by. Coordination bonds merge metal-bridged chains into one
molecule and fail entries such as 2NUG / 4M2Z / 4M30 / 6QN3 / 8RDU on an assertion in find_equiv_mol_and_assign_ids.
"""

import os
from pathlib import Path

import biotite.structure.io.pdbx as pdbx
import pytest
from biotite.structure import BondType
from biotite.structure.io.pdbx import convert as pdbx_convert

import nucleo.data.core.parser  # noqa: F401 (the import removes 'metalc' from biotite's bond maps)

PDB_DIR = Path(os.environ.get("NUCLEO_PDB_MMCIF_DIR", ""))
METALC_CIF = PDB_DIR / "300D.cif"  # 2 metalc records: MN 42 - A12 OP1, MN 42 - G13 N7

needs_mirror = pytest.mark.skipif(
    not METALC_CIF.exists(), reason="PDB mmCIF mirror not found (set NUCLEO_PDB_MMCIF_DIR)"
)


def _n_coordination(path) -> int:
    atom_array = pdbx.get_structure(pdbx.CIFFile.read(str(path)), model=1, include_bonds=True)
    return int((atom_array.bonds.as_array()[:, 2] == BondType.COORDINATION).sum())


def test_metalc_removed_from_biotite_bond_maps():
    assert "metalc" not in pdbx_convert.PDBX_BOND_TYPE_ID_TO_TYPE
    assert "metalc" not in pdbx_convert.PDBX_COVALENT_TYPES


@needs_mirror
def test_control_metalc_cif_has_coordination_bonds_when_mapped(monkeypatch):
    monkeypatch.setitem(pdbx_convert.PDBX_BOND_TYPE_ID_TO_TYPE, "metalc", BondType.COORDINATION)
    assert _n_coordination(METALC_CIF) == 2


@needs_mirror
def test_metalc_cif_parses_without_metal_bonds():
    assert _n_coordination(METALC_CIF) == 0
