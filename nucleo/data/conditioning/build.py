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

"""One conditioning block as model features.

Token-level templates and distance maps feed the RNA template module (Supplementary Algorithms 2 and 3), contacts the
contact map module (Supplementary Algorithm 4), atom-level templates the atom-template embedding (Supplementary
Algorithm 7).
"""

import logging
import os
from typing import Literal, Sequence

import numpy as np
from biotite.structure import AtomArray

from nucleo.data.conditioning.atom_template import atom_template_from_cifs
from nucleo.data.conditioning.contacts import contact_map_from_pairs, pairs_from_dot_bracket
from nucleo.data.conditioning.distogram import distogram_from_npz, distogram_from_slots
from nucleo.data.conditioning.slots import TemplateSlots
from nucleo.data.conditioning.spec import ConditioningSpec, ContactPair
from nucleo.data.conditioning.template_cif import template_slots_from_cif
from nucleo.data.conditioning.template_csv import TemplateGate, template_slots_from_csv_files
from nucleo.data.conditioning.tokens import QueryTokens

logger = logging.getLogger(__name__)


def build_conditioning(
    spec: ConditioningSpec,
    tokens: QueryTokens,
    atom_array: AtomArray,
    *,
    max_atom_templates: int,
    unmapped: Literal["warn", "raise"],
) -> dict:
    """The model features of one conditioning block, as numpy arrays.

    The inputs are built in this order: token-level templates (one structure file, else per-chain CSV files),
    contacts (listed pairs, then the pairs of the secondary structure), atom-level templates, a distance-map file,
    and the template slots as one distance map. It is also the order of the random draws, from `numpy.random`:
    `template_dropout` (one draw per filled slot, over its tokens), then `contact_dropout` (one draw over all pairs).

    `unmapped` says what happens to an input that reaches no token or atom of the query: "warn" logs it and leaves
    it out (prediction); "raise" is a ValueError (inference-time training, which must not train toward other
    restraints than the ones asked for).
    """
    features: dict = {}

    if spec.template_cif is not None:
        if spec.template_csv_files:
            logger.warning(
                "[Nucleo Inference] Both template_cif and template_csv_files "
                "were supplied in conditioning; using template_cif and ignoring "
                "template_csv_files. Remove one field to silence this warning."
            )
        features.update(_cif_template_features(spec, tokens, unmapped))
    elif spec.template_csv_files:
        features.update(_csv_template_features(spec, tokens))

    pairs = spec.contact_pairs
    if spec.secondary_structure:
        base_pairs = pairs_from_dot_bracket(spec.secondary_structure, tokens)
        logger.info(f"[Nucleo Inference] secondary_structure: {len(base_pairs)} base pairs as contacts")
        pairs = pairs + tuple(base_pairs)
    if pairs:
        features.update(_contact_features(pairs, spec.contact_dropout, tokens, unmapped))

    if spec.atom_templates is not None:
        atom_template = atom_template_from_cifs(spec.atom_templates, tokens, atom_array, max_atom_templates)
        if not atom_template and unmapped == "raise":
            raise ValueError("atom_template_cif mapped ZERO atoms.")
        features.update(atom_template)

    if spec.custom_distogram_npz is not None:
        if spec.template_block_diagonal:
            raise ValueError(
                "custom_distogram_npz and template_block_diagonal both set; they write the same "
                "three features. Choose one."
            )
        features.update(_distance_map_file_features(spec.custom_distogram_npz, len(tokens), unmapped))
    if spec.template_block_diagonal:
        features.update(_block_diagonal_features(features))
    return features


def _cif_template_features(spec: ConditioningSpec, tokens: QueryTokens, unmapped: str) -> dict:
    """`template_cif` as template slots, after `template_dropout` and the residue filters."""
    slots = template_slots_from_cif(spec, tokens).compacted()
    n_templates = slots.n_filled
    if n_templates == 0:
        if unmapped == "raise":
            raise ValueError(
                f"template_cif {spec.template_cif} mapped ZERO tokens. A template "
                f"that maps nothing is indistinguishable from no template at all."
            )
        return {}

    if spec.template_dropout > 0:
        n_filled = n_dropped = 0
        for slot in range(len(slots.mask)):
            filled = np.flatnonzero(slots.mask[slot] > 0)
            if len(filled) == 0:
                continue
            drop = np.random.random(len(filled)) < spec.template_dropout
            slots.clear(slot, filled[drop])
            n_filled += len(filled)
            n_dropped += int(drop.sum())
        logger.info(
            f"[Nucleo Inference] Template dropout={spec.template_dropout:.0%}: dropped {n_dropped}/{n_filled} tokens"
        )

    residues = list(zip(tokens.chain, tokens.res_id.tolist()))
    keep = spec.template_include_residues
    if keep is not None:
        n_before = int(slots.mask.sum())
        slots.clear_tokens([token for token, residue in enumerate(residues) if residue not in keep])
        logger.info(
            f"[Nucleo Inference] Template include filter: {int(slots.mask.sum())}/{n_before} tokens kept "
            f"({len(keep)} residues in whitelist)"
        )
    remove = spec.template_exclude_residues
    if remove is not None:
        n_before = int(slots.mask.sum())
        slots.clear_tokens([token for token, residue in enumerate(residues) if residue in remove])
        logger.info(
            f"[Nucleo Inference] Template exclude filter: {int(slots.mask.sum())}/{n_before} tokens kept "
            f"(excluded {len(remove)} residues)"
        )

    # The slots were counted before the dropout and the filters: a slot they emptied stays counted and in place.
    return slots.as_features(n_templates=n_templates)


def _csv_template_features(spec: ConditioningSpec, tokens: QueryTokens) -> dict:
    """`template_csv_files` as template slots: one chain per slot, the chains taking turns.

    Ungated by default: the first `template_max_slots` templates of each file are fed whatever their identity.
    `template_gate` "eval" applies the template gate of the evaluation sets (EVAL_TEMPLATE_GATE in
    configs/configs_data.py). It needs MMseqs-format CSVs: a CSV without their columns gets no template, and one
    without the copy columns only skips the removal of identical copies.
    """
    if spec.template_gate not in ("none", "eval"):
        raise ValueError(f"conditioning.template_gate must be 'none' or 'eval'; got {spec.template_gate!r}")
    gate = TemplateGate()
    if spec.template_gate == "eval":
        from configs.configs_data import EVAL_TEMPLATE_GATE

        gate = TemplateGate.from_settings(EVAL_TEMPLATE_GATE, dedup_skip_missing=True)
    slot_mask = None if spec.template_slot_mask is None else list(spec.template_slot_mask)
    features = template_slots_from_csv_files(
        dict(spec.template_csv_files),
        tokens,
        gate,
        max_slots=spec.template_max_slots,
        slot_mask=slot_mask,
        warned=set(),  # one warning per sample for a CSV without a gate column
    ).as_features()
    if features:
        logger.info(
            "[Nucleo Inference] Multi-template CSV: "
            f"chains={list(spec.template_csv_files)}, "
            f"max_slots={spec.template_max_slots}, n_templates={int(features['n_templates'])}, "
            f"slot_mask={slot_mask}"
        )
    else:
        logger.warning(
            "[Nucleo Inference] Multi-template CSV produced no valid "
            "slots (empty hits or all-NaN). Running unconditioned."
        )
    return features


def _contact_features(pairs: Sequence[ContactPair], dropout: float, tokens: QueryTokens, unmapped: str) -> dict:
    """The contact map of the pairs that `contact_dropout` keeps: one draw over all pairs."""
    if dropout > 0:
        kept = np.random.random(len(pairs)) >= dropout
        logger.info(f"[Nucleo Inference] Contact dropout={dropout:.0%}: kept {int(kept.sum())}/{len(pairs)} pairs")
        pairs = [pair for pair, keep in zip(pairs, kept) if keep]
    features = contact_map_from_pairs(pairs, tokens)
    if unmapped == "raise":
        # A count of map entries: it also refuses a pair listed twice and a pair of a residue with itself.
        n_mapped = int((features["contact_map_mask"] > 0).sum()) // 2
        if n_mapped != len(pairs):
            raise ValueError(
                f"asked for {len(pairs)} contact pairs but only "
                f"{n_mapped} mapped to tokens. The inference builder logs which ones it dropped; "
                f"a dropped restraint would train toward the wrong geometry. Check chain letters "
                f"(they are chr(ord('A')+asym_id), i.e. ENTITY ORDER) and that ligand contacts "
                f"are atom-wise (a ligand's tokens all share residue_index 1)."
            )
    return features


def _distance_map_file_features(npz_path: str, n_tokens: int, unmapped: str) -> dict:
    distance_map = distogram_from_npz(npz_path, n_tokens)
    n_asserted, n_binned = distance_map.n_asserted, distance_map.n_binned
    if n_asserted == 0 and unmapped == "raise":
        raise ValueError(
            f"{npz_path}: the distogram asserts ZERO pairs, which is indistinguishable from "
            f"supplying no distogram at all."
        )
    logger.info(
        f"[Nucleo Inference] Custom distogram from {os.path.basename(npz_path)}: "
        f"{n_asserted} asserted pairs ({100.0 * n_asserted / (n_tokens ** 2):.1f}% of "
        f"{n_tokens}x{n_tokens}), {n_binned} of them inside the 3.25-52 A bin range."
    )
    if n_binned < n_asserted:
        logger.warning(
            f"[Nucleo Inference] {n_asserted - n_binned} asserted pairs fall OUTSIDE the "
            f"3.25-52 A bin range and contribute only via the scalar-distance channel."
        )
    return distance_map.features


def _block_diagonal_features(features: dict) -> dict:
    """`template_block_diagonal`: the template slots built so far as one distance map. The slots stay in the features;
    the model reads the map."""
    if "template_coords" not in features:
        raise ValueError(
            "template_block_diagonal=true but no token-3D template features "
            "were built; nothing to collapse."
        )
    slots = TemplateSlots(coords=features["template_coords"], mask=features["template_coords_mask"])
    distance_map = distogram_from_slots(slots)
    n_slots = int(features["n_templates"])
    logger.info(
        f"[Nucleo Inference] Block-diagonal template: collapsed {n_slots} slots -> "
        f"1 (no /{n_slots} averaging); {distance_map.n_asserted} masked pairs, "
        f"{int(slots.mask.sum())} tokens."
    )
    return distance_map.features
