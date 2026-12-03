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

"""Token-level 3D templates from one structure file (`template_cif`).

The slots are read by the RNA template module (Supplementary Algorithm 3).
"""

import logging
import os

import biotite.structure.io.pdbx as pdbx
import numpy as np

from nucleo.data.conditioning.slots import MAX_TEMPLATE_SLOTS, TemplateSlots
from nucleo.data.conditioning.spec import ConditioningSpec
from nucleo.data.conditioning.tokens import QueryTokens

logger = logging.getLogger(__name__)


def template_slots_from_cif(spec: ConditioningSpec, tokens: QueryTokens) -> TemplateSlots:
    """The template slots that `template_cif` gives a query.

    A polymer token takes the C1' position of its file residue: the query residue minus the chain's
    `template_residue_offset`, or its entry in `template_residue_map` when the chain has a map (residues absent from
    the map get no position). A ligand token, one per atom, takes the file atom of the same name in the chain its
    ligand key maps to. The slots are returned as placed (`_slot_plan`), not compacted.

    Raises ValueError on a malformed `template_slot_groups`.
    """
    c1_positions, atom_positions = _read_template_positions(spec.template_cif)
    mapping = spec.template_chain_mapping
    chain_slots, ligand_slots = _slot_plan(spec, sorted(key for key in mapping if not _is_ligand_key(key)))
    slots = TemplateSlots.empty(MAX_TEMPLATE_SLOTS, len(tokens))

    for chain, slot, ranges in chain_slots:
        offset = spec.template_residue_offset.get(chain, 0)
        residue_map = (spec.template_residue_map or {}).get(chain)
        for token in tokens.tokens_of_chain(chain):
            res_id = int(tokens.res_id[token])
            if ranges is not None and not any(lo <= res_id <= hi for lo, hi in ranges):
                continue
            file_res = res_id - offset if residue_map is None else residue_map.get(res_id)
            position = c1_positions.get((mapping[chain], file_res))
            if position is not None:
                slots.fill(slot, token, position)

    ligand_keys = [key for key in mapping if _is_ligand_key(key)]
    for slot in ligand_slots:
        for token in np.flatnonzero(tokens.is_ligand):
            for key in ligand_keys:
                file_res = int(tokens.res_id[token]) - spec.template_residue_offset.get(key, 0)
                position = atom_positions.get((mapping[key], file_res, tokens.atom_name[token]))
                if position is not None:
                    slots.fill(slot, token, position)
                    break

    if slots.n_filled == 0:
        logger.warning(
            f"Template CIF {spec.template_cif} produced 0 valid template slots. "
            f"Check chain_mapping={dict(mapping)}, residue_offset={dict(spec.template_residue_offset)}"
        )
    else:
        logger.info(
            f"[Nucleo Inference] Template from {os.path.basename(spec.template_cif)}: "
            f"{slots.n_filled} slot(s), {slots.mask.sum()} mapped tokens"
        )
    return slots


def _read_template_positions(cif_path: str) -> tuple:
    """C1' positions by (chain, residue) and every atom's position by (chain, residue, atom name).

    Both are filled for every residue, so that a residue with a C1' atom (a nucleotide ligand such as AMP) can be
    matched as a polymer residue or as a ligand.
    """
    template = pdbx.get_structure(pdbx.CIFFile.read(cif_path), model=1)
    c1_positions: dict = {}
    atom_positions: dict = {}
    for chain in set(template.chain_id):
        chain_atoms = template[template.chain_id == chain]
        for res_id in np.unique(chain_atoms.res_id):
            residue = chain_atoms[chain_atoms.res_id == res_id]
            c1 = residue.atom_name == "C1'"
            if np.any(c1):
                c1_positions[(chain, int(res_id))] = residue.coord[c1][0]
            for atom in residue:
                atom_positions[(chain, int(res_id), atom.atom_name)] = atom.coord
    return c1_positions, atom_positions


def _is_ligand_key(key: str) -> bool:
    """A `template_chain_mapping` key that starts with L ("L1") names a ligand; any other key is a query chain."""
    return key.startswith("L")


def _slot_plan(spec: ConditioningSpec, polymer_chains: list) -> tuple:
    """Which slot each mapped chain goes to, and which slots carry the ligand.

    Returns ([(query chain, slot, residue ranges or None)], ligand slots). Three modes, in this order:

    - `template_slot_groups`: one group per slot. An entry is "CHAIN" (the whole chain), ["CHAIN", [[lo, hi], ...]]
      (the chain's residues in those inclusive ranges) or a ligand key. Chains in one group see each other, so a
      group asserts their relative arrangement; the ligand goes only into the groups that name it.
    - `template_unified_slot`: every mapped chain in slot 0.
    - otherwise one slot per mapped chain, in sorted order.

    Without groups the ligand goes into every slot that holds a chain, which is right only when all slots share one
    coordinate frame.
    """
    groups = spec.template_slot_groups
    if not groups:
        if spec.template_unified_slot:
            chain_slots = [(chain, 0, None) for chain in polymer_chains]
        else:
            chain_slots = [(chain, slot, None) for slot, chain in enumerate(polymer_chains[:MAX_TEMPLATE_SLOTS])]
        return chain_slots, sorted({slot for _, slot, _ in chain_slots})

    chain_slots, ligand_slots = [], set()
    for slot, group in enumerate(groups[:MAX_TEMPLATE_SLOTS]):
        if not isinstance(group, (list, tuple)):
            raise ValueError(
                f"template_slot_groups[{slot}] must be a list of entries, got "
                f'{group!r}. A whole-chain slot is ["B","C"]; a residue-restricted '
                f'slot is [["A",[[1,291]]]] (note the extra nesting).'
            )
        for entry in group:
            chain, ranges = _group_entry(entry)
            if chain in polymer_chains:
                chain_slots.append((chain, slot, ranges))
            elif _is_ligand_key(chain):
                if chain not in spec.template_chain_mapping:
                    raise ValueError(
                        f"template_slot_groups[{slot}] names ligand key {chain!r}, which is "
                        f"absent from template_chain_mapping (have: {sorted(spec.template_chain_mapping)}). "
                        "A mistyped ligand key would otherwise silently mean 'no ligand'."
                    )
                ligand_slots.add(slot)
    return chain_slots, sorted(ligand_slots)


def _group_entry(entry) -> tuple:
    """One entry of a slot group as (chain or ligand key, inclusive residue ranges or None)."""
    if isinstance(entry, str):
        return entry, None
    if not (
        isinstance(entry, (list, tuple))
        and len(entry) == 2
        and isinstance(entry[0], str)
        and isinstance(entry[1], (list, tuple))
    ):
        raise ValueError(
            f'template_slot_groups: bad entry {entry!r}; expected "CHAIN" or '
            f'["CHAIN",[[lo,hi],...]].'
        )
    chain = entry[0]
    try:
        ranges = [(int(lo), int(hi)) for lo, hi in entry[1]]
    except (TypeError, ValueError) as e:
        raise ValueError(
            f"template_slot_groups: bad residue ranges {entry[1]!r} for chain "
            f"{chain!r}; expected [[lo,hi],...]."
        ) from e
    if not ranges:
        raise ValueError(
            f"template_slot_groups: empty residue-range list for chain {chain!r}; "
            f"omit the chain instead of giving it []."
        )
    return chain, ranges
