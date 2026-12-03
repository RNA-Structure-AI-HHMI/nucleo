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

"""Token-level 3D templates as slots: one position per (slot, token)."""

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, TypeVar

import numpy as np

T = TypeVar("T")

MAX_TEMPLATE_SLOTS = 4  # the template module reads up to four slots (data.template.max_template_features)


@dataclass
class TemplateSlots:
    """Token-level 3D templates: one C1' (or ligand-atom) position per (slot, token).

    A slot is one coordinate frame. The template module encodes distances inside a slot only, so two bodies in
    different slots are not placed relative to each other (Supplementary Algorithm 3). It reads slots
    0 .. n_templates - 1 and averages over n_templates.
    """

    coords: np.ndarray  # [n_slots, N_token, 3] float32, in angstrom, zero where absent
    mask: np.ndarray  # [n_slots, N_token] int32, 1 where the slot has a position for the token

    @classmethod
    def empty(cls, n_slots: int, n_tokens: int) -> "TemplateSlots":
        """`n_slots` slots over `n_tokens` tokens, none filled."""
        return cls(
            coords=np.zeros((n_slots, n_tokens, 3), dtype=np.float32),
            mask=np.zeros((n_slots, n_tokens), dtype=np.int32),
        )

    def fill(self, slot: int, tokens, xyz) -> None:
        """Give `tokens` (one index or several) of a slot their positions."""
        self.coords[slot, tokens] = xyz
        self.mask[slot, tokens] = 1

    def clear(self, slot: int, tokens) -> None:
        """Remove tokens from one slot."""
        self.coords[slot, tokens] = 0.0
        self.mask[slot, tokens] = 0

    def clear_tokens(self, tokens) -> None:
        """Remove tokens from every slot."""
        self.coords[:, tokens] = 0.0
        self.mask[:, tokens] = 0

    def clear_slots(self, keep: Sequence[int]) -> None:
        """Empty every slot whose entry in `keep` is 0; a list shorter than the slots keeps the trailing ones."""
        for slot in range(len(self.mask)):
            if slot < len(keep) and not keep[slot]:
                self.coords[slot] = 0.0
                self.mask[slot] = 0

    @property
    def n_filled(self) -> int:
        """Slots with at least one token."""
        return int(self.mask.any(axis=1).sum())

    def compacted(self) -> "TemplateSlots":
        """The filled slots first, their order kept, so that slots 0 .. n_filled - 1 are the ones the model reads."""
        order = np.argsort(~self.mask.any(axis=1), kind="stable")
        return TemplateSlots(coords=self.coords[order], mask=self.mask[order])

    def as_features(self, n_templates: Optional[int] = None) -> dict:
        """template_coords, template_coords_mask and n_templates.

        `n_templates` defaults to the number of filled slots, and then no feature is returned when no slot is filled.
        """
        if n_templates is None:
            n_templates = self.n_filled
            if n_templates == 0:
                return {}
        return {
            "template_coords": self.coords,
            "template_coords_mask": self.mask,
            "n_templates": np.int32(n_templates),
        }


def interleave(chain_order: Sequence[str], per_chain: Mapping[str, Sequence[T]], max_slots: int) -> list:
    """Slots across chains: every chain's first template, then every chain's second, until `max_slots` are planned.

    Returns (chain, template) per slot.
    """
    plan: list = []
    for k in range(max((len(per_chain[chain]) for chain in chain_order), default=0)):
        for chain in chain_order:
            if k < len(per_chain[chain]):
                plan.append((chain, per_chain[chain][k]))
            if len(plan) >= max_slots:
                return plan
    return plan
