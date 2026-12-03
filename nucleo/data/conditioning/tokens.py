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

"""The query as conditioning sees it: one entry per token."""

from dataclasses import dataclass
from functools import cached_property
from typing import Literal, Mapping, Optional

import numpy as np
import torch
from biotite.structure import AtomArray

# The per-atom molecule-type flags of the model features, in the order they are read: where an atom carries more than
# one flag, the later one names its token.
_MOL_TYPE_FLAGS = (("is_rna", "rna"), ("is_dna", "dna"), ("is_protein", "protein"), ("is_ligand", "ligand"))


def chain_letter(asym_id: int) -> str:
    """The chain name a user writes for the `asym_id`-th chain (0-based) of an input: A..Z, then chain_26, ..."""
    asym_id = int(asym_id)
    return chr(ord("A") + asym_id) if asym_id < 26 else f"chain_{asym_id}"


@dataclass(frozen=True)
class QueryTokens:
    """The query as conditioning sees it: one entry per token.

    Built once per sample and passed to every source. Token i belongs to `chain[i]` at residue `res_id[i]`. A
    nucleotide or an amino acid is one token; a ligand, an ion or a modified residue is one token per atom, so several
    tokens can share a residue.
    """

    chain: np.ndarray  # [N_token] str, the chain a user or a template file names
    auth_chain: np.ndarray  # [N_token] str, the author chain id; the copies of a chain in an assembly share it
    res_id: np.ndarray  # [N_token] int, residue number within the chain (1-based on the predict path)
    mol_type: np.ndarray  # [N_token] str: rna, dna, protein, ligand or unknown
    centre_atom: np.ndarray  # [N_token] int, index of the token's centre atom (C1' of a nucleotide)
    atom_name: np.ndarray  # [N_token] str, name of that atom; the atom itself for a per-atom token
    atom_token: np.ndarray  # [N_atom] int, the token of every atom

    @classmethod
    def from_features(cls, features: Mapping[str, torch.Tensor], atom_array: AtomArray) -> "QueryTokens":
        """The tokens of a query built from an input JSON (prediction and inference-time training).

        Chains are `chain_letter(asym_id)`. The molecule type comes from the per-atom is_rna / is_dna / is_protein /
        is_ligand features, read in that order.
        """
        atom_token = features["atom_to_token_idx"].numpy()
        n_tokens = int(features["asym_id"].shape[0])
        mol_type = np.full(n_tokens, "unknown", dtype=object)
        for flag, name in _MOL_TYPE_FLAGS:
            if flag in features:
                mol_type[atom_token[features[flag].numpy().astype(bool)]] = name
        centre_atom = np.flatnonzero(np.asarray(atom_array.centre_atom_mask) == 1)
        chain = np.array([chain_letter(a) for a in features["asym_id"].numpy()], dtype=object)
        return cls(
            chain=chain,
            auth_chain=chain,
            res_id=features["residue_index"].numpy().astype(int),
            mol_type=mol_type,
            centre_atom=centre_atom,
            atom_name=np.asarray(atom_array.atom_name)[centre_atom].astype(object),
            atom_token=atom_token,
        )

    @classmethod
    def from_token_array(cls, token_array, atom_array: AtomArray) -> "QueryTokens":
        """The tokens of an entry of a training or evaluation set.

        Chains are label chain ids, so the copies of a chain in an assembly (A, A.1) are chains of their own;
        `auth_chain` is the author chain id they share, which names the chain's template file. The chain, the residue
        number and the molecule type of a token are those of its first atom.
        """
        first_atom = np.array([token.atom_indices[0] for token in token_array], dtype=int)
        centre_atom = np.asarray(token_array.get_annotation("centre_atom_index"), dtype=int)
        atom_token = np.full(len(atom_array), -1, dtype=int)
        for index, token in enumerate(token_array):
            atom_token[token.atom_indices] = index
        return cls(
            chain=_strings(atom_array.chain_id[first_atom]),
            auth_chain=_strings(atom_array.auth_asym_id[first_atom]),
            res_id=np.asarray(atom_array.res_id[first_atom]).astype(int),
            mol_type=_strings(atom_array.mol_type[first_atom]),
            centre_atom=centre_atom,
            atom_name=_strings(atom_array.atom_name[centre_atom]),
            atom_token=atom_token,
        )

    def __len__(self) -> int:
        return len(self.chain)

    @cached_property
    def is_ligand(self) -> np.ndarray:
        """[N_token] bool: the token is one atom of a ligand."""
        return self.mol_type == "ligand"

    def tokens_of_chain(self, chain: str) -> np.ndarray:
        """Token indices of one chain, in order."""
        return np.flatnonzero(self.chain == chain)

    def token_of(self, chain: str, res_id: int, *, pick: Literal["first", "last"]) -> Optional[int]:
        """The token of a residue, or None when the query has no such residue.

        A per-atom residue has several tokens: `pick` says which one a caller without an atom name gets.
        """
        return (self._first_token if pick == "first" else self._last_token).get((chain, int(res_id)))

    def token_of_atom(self, chain: str, res_id: int, atom_name: str) -> Optional[int]:
        """The token whose centre atom is `atom_name` of that residue (how one atom of a ligand is addressed)."""
        return self._token_of_atom.get((chain, int(res_id), atom_name))

    def atoms_of(self, chain: str, res_id: int) -> np.ndarray:
        """Atom indices of one residue, in order; empty when the query has no such residue."""
        return self._atoms_of_residue.get((chain, int(res_id)), _NO_ATOMS)

    @cached_property
    def _last_token(self) -> dict:
        return {(c, int(r)): t for t, (c, r) in enumerate(zip(self.chain, self.res_id))}

    @cached_property
    def _first_token(self) -> dict:
        first: dict = {}
        for t, (c, r) in enumerate(zip(self.chain, self.res_id)):
            first.setdefault((c, int(r)), t)
        return first

    @cached_property
    def _token_of_atom(self) -> dict:
        return {(c, int(r), str(a)): t for t, (c, r, a) in enumerate(zip(self.chain, self.res_id, self.atom_name))}

    @cached_property
    def _atoms_of_residue(self) -> dict:
        atoms: dict = {}
        for atom, token in enumerate(self.atom_token):
            atoms.setdefault((self.chain[token], int(self.res_id[token])), []).append(atom)
        return {residue: np.asarray(indices, dtype=int) for residue, indices in atoms.items()}


def _strings(values) -> np.ndarray:
    """An object array of Python strings (a numpy string array compares as one, but pads and truncates)."""
    return np.array([str(value) for value in values], dtype=object)


_NO_ATOMS = np.zeros(0, dtype=int)
