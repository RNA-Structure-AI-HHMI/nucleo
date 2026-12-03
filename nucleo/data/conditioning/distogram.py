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

"""Distance maps as a template input: a file of distances (`custom_distogram_npz`), or the template slots as one map
(`template_block_diagonal`).

The RNA template module (Supplementary Algorithm 3) reads token-level templates as binned distances. Given a distance map it reads the map and not
the slots, and the map carries its own pair mask, so its blocks can come from different coordinate frames.
"""

from typing import NamedTuple

import numpy as np

from nucleo.data.conditioning.slots import TemplateSlots

# The distance bins of the template module (model.template_embedder): 39 bins of 1.25 A from 3.25 A.
_BIN_LOWER = np.arange(3.25, 52.0, 1.25, dtype=np.float32)
_BIN_WIDTH = np.float32(1.25)


class DistanceMap(NamedTuple):
    """A distance map as model features, and how much of it the bins hold."""

    features: dict  # rna_pred_distogram [1, N, N, 39], rna_pred_distogram_mask [1, N, N], rna_pred_expdist [1, N, N],
    # all float32, and n_templates = 1
    n_asserted: int  # entries of the pair mask (both orders of a pair count)
    n_binned: int  # of them inside the 3.25-52 A bin range


def bin_distances(dist: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """One-hot distance bins [N, N, 39] float32 of a distance map [N, N] in angstrom, zero where `mask` is 0.

    A distance is in the bin whose edges enclose it. Both edges are exclusive, as where the model bins the distances
    of template slots (nucleo/model/utils.py, one_hot): a distance exactly on an edge, or outside 3.25-52 A, is in no
    bin.
    """
    d = dist[..., None]
    return ((d > _BIN_LOWER) & (d < _BIN_LOWER + _BIN_WIDTH)).astype(np.float32) * mask[..., None]


def distogram_from_npz(npz_path: str, n_tokens: int) -> DistanceMap:
    """The distance map of a file with `dist` [N, N] (C1'-C1' distances in angstrom) and `mask` [N, N] (non-zero
    where a pair is asserted), both symmetric and indexed by token.

    Raises ValueError when an array is missing, has another shape than the query, or is not symmetric.
    """
    arrays = np.load(npz_path)
    for name in ("dist", "mask"):
        if name not in arrays:
            raise ValueError(f"{npz_path}: missing array '{name}' (need 'dist' and 'mask')")
    dist = np.asarray(arrays["dist"], dtype=np.float32)
    mask = np.asarray(arrays["mask"], dtype=np.float32)
    if dist.shape != (n_tokens, n_tokens) or mask.shape != (n_tokens, n_tokens):
        raise ValueError(
            f"{npz_path}: dist {dist.shape} / mask {mask.shape} do not match n_tokens={n_tokens}. "
            "The distogram is indexed by TOKEN, so a ligand or a second chain shifts it."
        )
    asserted = np.where(mask > 0, dist, 0.0)
    if not np.allclose(mask, mask.T) or not np.allclose(asserted, asserted.T, atol=1e-3):
        raise ValueError(f"{npz_path}: dist/mask must be symmetric")
    mask = (mask > 0).astype(np.float32)
    return _distance_map(dist, mask)


def distogram_from_slots(slots: TemplateSlots) -> DistanceMap:
    """The template slots as one distance map with a block per slot: tokens of a slot see each other, tokens of
    different slots do not, and the template signal is not averaged over the slots.

    Raises ValueError when a token is in more than one slot.
    """
    coords = np.asarray(slots.coords, dtype=np.float32)
    slot_mask = np.asarray(slots.mask, dtype=np.float32)
    shared = np.flatnonzero(slot_mask.sum(axis=0) > 1)
    if len(shared):
        raise ValueError(
            f"template_block_diagonal requires disjoint slots; tokens {shared[:10].tolist()} "
            f"appear in more than one slot."
        )
    n_tokens = coords.shape[-2]
    dist = np.zeros((n_tokens, n_tokens), dtype=np.float32)
    mask = np.zeros((n_tokens, n_tokens), dtype=np.float32)
    for slot in range(len(slot_mask)):
        block = slot_mask[slot][:, None] * slot_mask[slot][None, :]
        if block.sum() == 0:
            continue
        within = np.linalg.norm(coords[slot][:, None, :] - coords[slot][None, :, :], axis=-1)
        dist = np.where(block > 0, within, dist)
        mask = np.maximum(mask, block)
    return _distance_map(dist, mask)


def _distance_map(dist: np.ndarray, mask: np.ndarray) -> DistanceMap:
    bins = bin_distances(dist, mask)
    return DistanceMap(
        features={
            "rna_pred_distogram": bins[None],
            "rna_pred_distogram_mask": mask[None],
            "rna_pred_expdist": (dist * mask)[None],
            "n_templates": np.int32(1),
        },
        n_asserted=int(mask.sum()),
        n_binned=int((bins.sum(-1) > 0).sum()),
    )
