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

"""Training: the query's own structure as its token-level template (Supplementary Methods, Template rules in
training).
"""

from typing import Collection

import numpy as np
from biotite.structure import AtomArray

from nucleo.data.conditioning.slots import TemplateSlots
from nucleo.data.conditioning.template_csv import INVALID_COORDINATE
from nucleo.data.conditioning.tokens import QueryTokens


def ground_truth_template_slots(
    tokens: QueryTokens,
    atom_array: AtomArray,
    mol_types: Collection[str],
    n_slots: int,
    *,
    noise_std: float,
    dropout: float,
) -> TemplateSlots:
    """The true centre-atom positions as template slots, noised and thinned.

    One slot per author chain of a molecule type in `mol_types`, in sorted chain order, up to `n_slots`: the copies
    of a chain share a slot, so the distances between them are the true ones. Every ligand token is in every slot.
    Tokens without a resolved position are left out. The slots are not compacted: a slot that the dropout emptied
    stays in place.

    Random draws from `numpy.random`, per slot in order and only for a slot with a position: `normal` over its
    positions ([n, 3]; when noise_std > 0), then `random` over its positions ([n]; when dropout > 0).
    """
    positions = atom_array.coord[tokens.centre_atom]  # [N_token, 3]
    resolved = ~np.any(positions < INVALID_COORDINATE + 1.0, axis=-1)
    templated = np.array([mol_type in mol_types for mol_type in tokens.mol_type], dtype=bool)
    chains = sorted(set(tokens.auth_chain[templated]))

    slots = TemplateSlots.empty(n_slots, len(tokens))
    for slot, chain in enumerate(chains[:n_slots]):
        members = np.flatnonzero((((tokens.auth_chain == chain) & templated) | tokens.is_ligand) & resolved)
        if len(members) == 0:
            continue
        slots.fill(slot, members, positions[members])
        if noise_std > 0:
            slots.coords[slot, members] += np.random.normal(0, noise_std, (len(members), 3)).astype(np.float32)
        if dropout > 0:
            slots.clear(slot, members[np.random.random(len(members)) < dropout])
    return slots
