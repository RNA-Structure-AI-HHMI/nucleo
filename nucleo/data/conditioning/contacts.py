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

"""Contacts a user lists (`contact_pairs`) or draws as a secondary structure (`secondary_structure`).

They are the input of the contact map module (Supplementary Algorithm 4).
"""

import logging
from typing import Mapping, Sequence

import numpy as np

from nucleo.data.conditioning.spec import ContactPair
from nucleo.data.conditioning.tokens import QueryTokens, chain_letter

logger = logging.getLogger(__name__)

_DBN_OPEN = {"(": ")", "[": "]", "{": "}", "<": ">"}
_DBN_CLOSE = {close: open_ for open_, close in _DBN_OPEN.items()}


def contact_map_from_pairs(pairs: Sequence[ContactPair], tokens: QueryTokens) -> dict:
    """The contact map of listed pairs.

    Returns contact_map [N_token, N_token] float32, the pair's weight in both orders (> 0 in contact, < 0 far apart,
    0 known to be neither), and contact_map_mask [N_token, N_token] int32, 1 where a pair was listed.

    A side with an atom name is the token whose centre atom has that name: how one atom of a ligand is addressed,
    since a ligand residue is one token per atom. A side without one is the residue's token, which for such a residue
    is its last atom. A pair with a side that is not in the query is logged and left out.
    """
    n_tokens = len(tokens)
    contact_map = np.zeros((n_tokens, n_tokens), dtype=np.float32)
    contact_map_mask = np.zeros((n_tokens, n_tokens), dtype=np.int32)
    n_mapped = n_unmapped = 0

    def token(chain, res_id, atom_name):
        if atom_name is not None:
            return tokens.token_of_atom(chain, res_id, atom_name)
        return tokens.token_of(chain, res_id, pick="last")

    for pair in pairs:
        i = token(pair.chain_i, pair.res_i, pair.atom_i)
        j = token(pair.chain_j, pair.res_j, pair.atom_j)
        if i is None or j is None:
            n_unmapped += 1
            atom_i = f".{pair.atom_i}" if pair.atom_i else ""
            atom_j = f".{pair.atom_j}" if pair.atom_j else ""
            logger.warning(
                f"[Nucleo Inference] Contact pair ({pair.chain_i}:{pair.res_i}{atom_i}, "
                f"{pair.chain_j}:{pair.res_j}{atom_j}) could not be mapped to tokens "
                f"(tok_i={i}, tok_j={j}); dropped."
            )
            continue
        contact_map[i, j] = contact_map[j, i] = pair.weight
        contact_map_mask[i, j] = contact_map_mask[j, i] = 1
        n_mapped += 1

    if n_unmapped > 0:
        logger.warning(
            f"[Nucleo Inference] {n_unmapped}/{n_mapped + n_unmapped} contact pairs "
            f"could not be mapped to tokens"
        )
    n_contacts = int((contact_map > 0).sum()) // 2
    n_far = int((contact_map < 0).sum()) // 2
    logger.info(
        f"[Nucleo Inference] Contact map: {n_contacts} in-contact, "
        f"{n_far} far-apart, from {len(pairs)} pairs "
        f"({n_mapped} mapped, {n_unmapped} unmapped)"
    )
    return {"contact_map": contact_map, "contact_map_mask": contact_map_mask}


def pairs_from_dot_bracket(secondary_structure: Mapping[str, str], tokens: QueryTokens) -> list:
    """The base pairs of dot-bracket strings, {chain: string}, as in-contact pairs.

    Character k of a chain's string is the chain's k-th residue in residue-number order. Pseudoknot brackets
    [] {} <> and letter pairs (A with a, B with b, ...) are read; . - , : _ mark unpaired residues. The model reads
    the pairs as the "ss" contacts of training (canonical base pairs).

    Raises ValueError when a string's length is not the chain's residue count, on an unknown character and on
    unbalanced brackets.
    """
    pairs = []
    for chain, dot_bracket in secondary_structure.items():
        residues = sorted({int(r) for r in tokens.res_id[tokens.tokens_of_chain(_chain_named(chain))]})
        if len(residues) != len(dot_bracket):
            raise ValueError(
                f"secondary_structure chain {chain}: {len(dot_bracket)} characters for {len(residues)} residues"
            )
        open_positions: dict = {}
        for k, char in enumerate(dot_bracket):
            if char in _DBN_OPEN or (char.isalpha() and char.isupper()):
                open_positions.setdefault(char, []).append(k)
            elif char in _DBN_CLOSE or (char.isalpha() and char.islower()):
                opener = char.upper() if char.isalpha() else _DBN_CLOSE[char]
                if not open_positions.get(opener):
                    raise ValueError(f"secondary_structure chain {chain}: unbalanced {char!r} at {k + 1}")
                i = open_positions[opener].pop()
                pairs.append(ContactPair(chain, residues[i], None, chain, residues[k], None, 1.0))
            elif char not in ".-,:_":
                raise ValueError(f"secondary_structure chain {chain}: unknown character {char!r}")
        if any(open_positions.values()):
            raise ValueError(f"secondary_structure chain {chain}: unbalanced brackets")
    return pairs


def _chain_named(name: str) -> str:
    """The query chain a `secondary_structure` key names: a letter, or chain_<n> for the n-th chain (0-based)."""
    return chain_letter(ord(name) - ord("A") if len(name) == 1 else int(str(name).replace("chain_", "")))
