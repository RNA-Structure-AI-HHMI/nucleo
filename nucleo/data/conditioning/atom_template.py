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

"""Atom-level templates: from structure files (`atom_template_cif`), and in training from the true structure.

They are the input of the atom-template embedding (Supplementary Algorithm 7; Supplementary Methods, Atom-level
templates).
"""

import logging
import os
from dataclasses import dataclass
from typing import Sequence

import biotite.structure.io.pdbx as pdbx
import numpy as np
from biotite.structure import AtomArray
from scipy.spatial.distance import cdist

from nucleo.data.conditioning.spec import AtomTemplateSource
from nucleo.data.conditioning.template_csv import INVALID_COORDINATE
from nucleo.data.conditioning.tokens import QueryTokens

logger = logging.getLogger(__name__)

# The base of a nucleotide (RNA and DNA residue names), and the atoms that transfer between residues of different
# base: ring atoms of the same name sit elsewhere in another base.
_BASE = {"A": "A", "G": "G", "C": "C", "U": "U", "DA": "A", "DG": "G", "DC": "C", "DT": "T"}
_SUGAR_PHOSPHATE = {"P", "OP1", "OP2", "OP3", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"}


def atom_template_from_cifs(
    sources: Sequence[AtomTemplateSource],
    tokens: QueryTokens,
    atom_array: AtomArray,
    max_atom_templates: int,
) -> dict:
    """Atom-level templates: positions for the atoms of the mapped query residues, one slot per source.

    Returns atom_template_coords [T, N_atom, 3] float32 and atom_template_mask [T, N_atom] int32, with
    T = max_atom_templates, or {} when no atom matched. A slot is one coordinate frame, so sources in different
    slots are not placed relative to each other. Sources beyond T are logged and dropped.

    A mapping {template_chain, template_res, query_chain, query_res} gives every atom of the query residue the
    position of the file atom of the same name. When the two residues are nucleotides of different base, only the
    sugar-phosphate atoms are taken.
    """
    n_slots = max(1, int(max_atom_templates))
    if len(sources) > n_slots:
        logger.warning(
            f"[Atom template] {len(sources)} template slots requested but max_atom_templates={n_slots}; "
            f"the extra {len(sources) - n_slots} dropped."
        )
    coords = np.zeros((n_slots, len(atom_array), 3), dtype=np.float32)
    mask = np.zeros((n_slots, len(atom_array)), dtype=np.int32)

    n_matched_total = 0
    for slot, (cif_path, mappings) in enumerate(sources[:n_slots]):
        positions, res_names = {}, {}
        for atom in pdbx.get_structure(pdbx.CIFFile.read(cif_path), model=1):
            positions[(atom.chain_id, int(atom.res_id), atom.atom_name)] = atom.coord.copy()
            res_names.setdefault((atom.chain_id, int(atom.res_id)), str(atom.res_name))
        n_matched = n_other_base = 0
        for mapping in mappings:
            file_chain, file_res = mapping["template_chain"], int(mapping["template_res"])
            query_atoms = tokens.atoms_of(mapping["query_chain"], int(mapping["query_res"]))
            query_base = _BASE.get(str(atom_array.res_name[query_atoms[0]])) if len(query_atoms) else None
            file_base = _BASE.get(res_names.get((file_chain, file_res)))
            other_base = query_base is not None and file_base is not None and query_base != file_base
            n_other_base += other_base
            for atom in query_atoms:
                name = atom_array.atom_name[atom]
                if other_base and name not in _SUGAR_PHOSPHATE:
                    continue
                position = positions.get((file_chain, file_res, name))
                if position is not None:
                    coords[slot, atom] = position
                    mask[slot, atom] = 1
                    n_matched += 1
        n_matched_total += n_matched
        logger.info(
            f"[Nucleo Inference] Atom template slot {slot} from {os.path.basename(cif_path)}: "
            f"{n_matched} atoms matched across {len(mappings)} residue mappings"
            + (f" ({n_other_base} of another base type: sugar-phosphate atoms only)" if n_other_base else "")
        )

    if n_matched_total == 0:
        logger.warning("Atom template produced 0 matched atoms across all slots. Check mappings and CIF atom names.")
        return {}
    return {"atom_template_coords": coords, "atom_template_mask": mask}


@dataclass(frozen=True)
class AtomTemplateSlotSettings:
    """How the training atom template cuts the true structure into slots."""

    max_slots: int  # the model's number of atom-template slots
    min_slot_atoms: int  # a pocket, an interface or a window holds a number of atoms drawn between these two
    max_slot_atoms: int
    pocket_threshold: float  # angstrom: atoms this close to a ligand are its pocket
    interface_threshold: float  # angstrom: atoms this close to another chain are its interface


def atom_template_from_structure(
    tokens: QueryTokens,
    atom_array: AtomArray,
    settings: AtomTemplateSlotSettings,
    *,
    noise_std: float,
) -> dict:
    """Training: parts of the true structure as atom-level templates.

    Returns atom_template_coords [T, N_atom, 3] float32, atom_template_mask [T, N_atom] int32 and n_atom_templates
    (the slots filled), with T = settings.max_slots. The slots, in this order until T are filled:

    - every ligand with its pocket (the atoms within `pocket_threshold` of it);
    - without a ligand and with several chains, the interface of every pair of chains;
    - windows of consecutive residues of one chain, over atoms no earlier slot holds.

    A pocket, an interface or a window is cut to a number of atoms drawn between `min_slot_atoms` and
    `max_slot_atoms`. All slots share one frame, the structure centred on its resolved atoms, so they keep their
    places relative to one another. Unresolved atoms are never shown.

    Random draws from `numpy.random`, in order:
    - ligands: `choice` (which ligands; when there are more than T), then per ligand with other atoms around
      `randint` (the pocket size) and `randint` (the start of the cut; when the pocket is larger);
    - interfaces: per pair of chains with an interface `randint` (its size) and `randint` (the start of the cut; when
      it is larger), then `choice` (which interfaces; when there are more than T);
    - windows: `randint` (how many), then per window `choice` (the chain), `randint` (the size), `randint` (the first
      residue);
    - `normal` over the positions of each slot (when noise_std > 0).
    """
    all_coords = atom_array.coord  # (N_atom, 3)
    n_atoms = len(atom_array)
    atom_mol_types = np.array([str(a.mol_type) for a in atom_array])
    # Label chain ids (the copies A and A.1 of a chain are chains of their own), as in `tokens.chain`.
    atom_chain_ids = np.array([str(a.chain_id) for a in atom_array])
    atom_res_ids = np.array([int(a.res_id) for a in atom_array])
    atom_is_resolved = atom_array.is_resolved.astype(bool)
    unique_chains = set(tokens.chain)
    has_ligand = bool(tokens.is_ligand.any())
    is_multimer = len(unique_chains) > 1
    T = max(1, int(settings.max_slots))

    coords_T = np.zeros((T, n_atoms, 3), dtype=np.float32)
    mask_T = np.zeros((T, n_atoms), dtype=np.int32)

    def features(n_filled: int) -> dict:
        return {
            "atom_template_coords": coords_T,
            "atom_template_mask": mask_T,
            "n_atom_templates": np.int32(n_filled),
        }

    def is_valid_idx(i: int) -> bool:
        return bool(atom_is_resolved[i]) and bool(np.all(all_coords[i] > INVALID_COORDINATE + 1.0))

    # The shared frame: the centroid of the resolved atoms (an unresolved atom carries a sentinel position).
    valid_all = np.array([i for i in range(n_atoms) if is_valid_idx(i)], dtype=np.int64)
    if len(valid_all) == 0:
        return features(0)
    global_centroid = all_coords[valid_all].mean(axis=0).astype(np.float32)

    lo = int(settings.min_slot_atoms)
    hi = int(settings.max_slot_atoms)

    def sample_target() -> int:
        return int(np.random.randint(lo, hi + 1))

    def crop_contiguous(indices: list, target: int) -> list:
        """At most `target` atoms: a run of the atoms sorted by (chain, residue, atom)."""
        if len(indices) <= target:
            return indices
        srt = sorted(indices, key=lambda i: (str(atom_chain_ids[i]), int(atom_res_ids[i]), int(i)))
        start = int(np.random.randint(0, max(1, len(srt) - target + 1)))
        return srt[start : start + target]

    slots: list = []
    used_atoms: set = set()

    # 1. One slot per ligand with its pocket.
    if has_ligand:
        ligand_mask_arr = atom_mol_types == "ligand"
        ligand_instances: dict = {}  # (chain, residue) -> its resolved atoms
        for i in np.where(ligand_mask_arr)[0]:
            if not is_valid_idx(int(i)):
                continue
            key = (str(atom_chain_ids[i]), int(atom_res_ids[i]))
            ligand_instances.setdefault(key, []).append(int(i))
        instance_keys = sorted(ligand_instances.keys())
        if len(instance_keys) > T:
            sel = np.random.choice(len(instance_keys), size=T, replace=False)
            instance_keys = [instance_keys[i] for i in sorted(sel)]

        non_ligand_indices = [int(i) for i in np.where(~ligand_mask_arr)[0] if is_valid_idx(int(i))]
        nl_arr = np.array(non_ligand_indices, dtype=np.int64) if non_ligand_indices else np.array([], dtype=np.int64)

        for key in instance_keys:
            if len(slots) >= T:
                break
            lig_inst = ligand_instances[key]
            pocket_indices: list = []
            if len(nl_arr) > 0:
                lig_coords = all_coords[np.array(lig_inst)]
                dists = cdist(all_coords[nl_arr], lig_coords).min(axis=1)
                pocket_indices = nl_arr[dists < settings.pocket_threshold].tolist()
                pocket_indices = crop_contiguous(pocket_indices, sample_target())
            slot = np.array(sorted(set(lig_inst + pocket_indices)), dtype=np.int64)
            if len(slot) > 0:
                slots.append(slot)
                used_atoms.update(slot.tolist())

    # 2. Several chains and no ligand: one slot per interface of two chains.
    if is_multimer and not has_ligand:
        pair_slots: list = []
        chains_list = sorted(str(c) for c in unique_chains)
        for ai, chain_a in enumerate(chains_list):
            for chain_b in chains_list[ai + 1 :]:
                idx_a = np.array([i for i in np.where(atom_chain_ids == chain_a)[0] if is_valid_idx(int(i))])
                idx_b = np.array([i for i in np.where(atom_chain_ids == chain_b)[0] if is_valid_idx(int(i))])
                if len(idx_a) == 0 or len(idx_b) == 0:
                    continue
                d_ab = cdist(all_coords[idx_a], all_coords[idx_b])
                iface_a = idx_a[d_ab.min(axis=1) < settings.interface_threshold]
                iface_b = idx_b[d_ab.min(axis=0) < settings.interface_threshold]
                iface_all = sorted(set(iface_a.tolist()) | set(iface_b.tolist()))
                if not iface_all:
                    continue
                iface_all = crop_contiguous(iface_all, sample_target())
                pair_slots.append(np.array(iface_all, dtype=np.int64))
        if len(pair_slots) > T:
            sel_idx = np.random.choice(len(pair_slots), size=T, replace=False)
            pair_slots = [pair_slots[i] for i in sorted(sel_idx)]
        for sl in pair_slots:
            slots.append(sl)
            used_atoms.update(sl.tolist())

    # 3. The remaining slots: windows of consecutive residues.
    remaining = T - len(slots)
    if not slots:
        n_windows = int(np.random.randint(1, T + 1))
    else:
        n_windows = int(np.random.randint(0, remaining + 1))
    n_windows = max(0, min(n_windows, remaining))

    if n_windows > 0 and len(unique_chains) > 0:
        chain_res_atoms: dict = {}
        for i in range(n_atoms):
            if i in used_atoms or not is_valid_idx(i):
                continue
            chain_res_atoms.setdefault(str(atom_chain_ids[i]), {}).setdefault(int(atom_res_ids[i]), []).append(i)
        available_chains = [c for c in sorted(chain_res_atoms.keys()) if chain_res_atoms[c]]
        for _ in range(n_windows):
            if not available_chains:
                break
            chain = str(np.random.choice(available_chains))
            res_to_atoms = chain_res_atoms[chain]
            sorted_res = sorted(res_to_atoms.keys())
            if not sorted_res:
                continue
            target = sample_target()
            start_j = int(np.random.randint(0, len(sorted_res)))
            window_atoms: list = []
            prev_rid = None
            for j in range(start_j, len(sorted_res)):
                rid = sorted_res[j]
                if prev_rid is not None and rid != prev_rid + 1:
                    break  # a gap in the residue numbers ends the window
                next_block = res_to_atoms[rid]
                if window_atoms and len(window_atoms) + len(next_block) > target:
                    break
                window_atoms.extend(next_block)
                prev_rid = rid
            if not window_atoms:
                continue
            slots.append(np.array(window_atoms, dtype=np.int64))
            used_atoms.update(window_atoms)
            for i in window_atoms:
                rid = int(atom_res_ids[i])
                if rid in res_to_atoms:
                    del res_to_atoms[rid]
            if not res_to_atoms:
                available_chains.remove(chain)

    T_actual = min(len(slots), T)
    if T_actual == 0:
        return features(0)

    for t, slot_indices_arr in enumerate(slots[:T_actual]):
        sc = all_coords[slot_indices_arr].astype(np.float32, copy=True)
        if noise_std > 0:
            sc += np.random.normal(0, noise_std, sc.shape).astype(np.float32)
        sc -= global_centroid
        coords_T[t, slot_indices_arr] = sc
        mask_T[t, slot_indices_arr] = 1
    return features(T_actual)
