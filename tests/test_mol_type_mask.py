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

"""AddAtomArrayAnnot.add_atom_mol_type_mask: the chain label is the most frequent per-atom mol_type in the chain.

The least frequent type would label a 5'-GTP-capped RNA chain and an ACE-capped protein chain as ligand. Ties go to
the alphabetically first type name.
"""

import numpy as np
from biotite.structure import AtomArray

from nucleo.data.core.parser import AddAtomArrayAnnot

# (chain_id, [(mol_type, n_atoms), ...]) in atom order; one residue per block.
CHAINS = [
    ("A", [("ligand", 5), ("rna", 30)]),  # 5'-GTP-capped RNA
    ("B", [("ligand", 3), ("protein", 20), ("ligand", 1)]),  # ACE / NH2 caps
    ("C", [("rna", 12), ("dna", 4)]),  # RNA with DNA residues
    ("D", [("dna", 10)]),
    ("E", [("ligand", 6)]),
    ("F", [("rna", 4), ("dna", 4)]),  # tie
    ("G", [("dna", 4), ("rna", 4)]),  # tie, other atom order
]
EXPECTED = {"A": "rna", "B": "protein", "C": "rna", "D": "dna", "E": "ligand", "F": "dna", "G": "dna"}


def _build_atom_array() -> AtomArray:
    chain_ids, res_ids, mol_types = [], [], []
    for chain_id, blocks in CHAINS:
        for res_id, (mol_type, n) in enumerate(blocks, start=1):
            chain_ids += [chain_id] * n
            res_ids += [res_id] * n
            mol_types += [mol_type] * n
    atom_array = AtomArray(len(chain_ids))
    atom_array.chain_id = np.array(chain_ids)
    atom_array.res_id = np.array(res_ids)
    atom_array.set_annotation("mol_type", np.array(mol_types, dtype="U7"))
    return atom_array


def test_chain_mol_type_is_most_frequent_atom_type():
    atom_array = AddAtomArrayAnnot.add_atom_mol_type_mask(_build_atom_array())
    for chain_id, expected in EXPECTED.items():
        m = atom_array.chain_id == chain_id
        assert set(atom_array.chain_mol_type[m]) == {
            expected
        }, f"chain {chain_id}: got {set(atom_array.chain_mol_type[m])}, expected {expected}"
        for t in ("ligand", "dna", "rna", "protein"):
            want = int(t == expected)
            assert (atom_array._annot[f"is_{t}"][m] == want).all(), (chain_id, t)
