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

"""Chain permutation when the length / GT-coverage / polymer filters leave no valid (entity, asym) pair.

RNA-ligand samples (9CFN / 9E74 / 9E75) under `--data.global_allowed_mol_types rna` lose their ligand chains and keep
only short RNA fragments, which fail the chain-length filter, so no (entity, asym) pair is left for
`min(entity_to_asym_count.values())`. The function checks for that first and raises a ValueError naming the cause
instead of min()'s "arg is an empty sequence". The chain_permutation wrapper
(nucleo/utils/permutation/chain_permutation/__init__.py) catches the error, logs it and returns empty permutation
results.
"""

import torch

from nucleo.utils.permutation.chain_permutation.heuristic import (
    MultiChainPermutation,
)


def _build_perm_with_empty_anchor() -> MultiChainPermutation:
    """Construct a MultiChainPermutation whose anchor search yields no
    candidates: the only predicted asym has 3 tokens (fails the >=4 filter
    on `asym_to_asym_length`), so `valid_entity_asym` is empty."""
    obj = MultiChainPermutation.__new__(MultiChainPermutation)
    obj.pred_asym_dict = {
        1: {"coordinate": torch.zeros(3, 3)},  # 3 atoms < 4 -> filtered out
    }
    obj.label_token_dict = {"entity_to_asym": {0: torch.tensor([1])}}
    obj.label_asym_dict = {1: {"coordinate_mask": torch.ones(10)}}
    obj.pred_token_dict = {
        "entity_to_asym": {0: torch.tensor([1])},
        "entity_mol_id": torch.tensor([0, 0, 0]),
        "is_ligand": torch.tensor([0, 0, 0]),
    }
    return obj


def test_find_anchor_with_no_candidates_raises_readable_value_error():
    obj = _build_perm_with_empty_anchor()
    try:
        obj.find_anchor_asym_chain_in_predictions()
    except ValueError as e:
        msg = str(e)
        assert "No valid anchor entity" in msg, f"expected the readable message, got: {msg!r}"
        assert "empty sequence" not in msg, f"got the raw min()-on-empty message; the guard did not fire: {msg!r}"
    else:
        raise AssertionError("expected ValueError when candidate_entities is empty, " "but the call returned")


def test_find_anchor_with_valid_candidate_returns_asym_id():
    """Happy path: when at least one entity passes the filters, the function
    returns the chosen prediction asym_id. Verifies the guard hasn't changed
    behaviour for non-empty candidate sets."""
    obj = MultiChainPermutation.__new__(MultiChainPermutation)
    # 16-token polymer chain: passes length (>=4), GT-coverage (>=4), and
    # polymer-priority (>=12) filters.
    obj.pred_asym_dict = {7: {"coordinate": torch.zeros(16, 3)}}
    obj.label_token_dict = {"entity_to_asym": {0: torch.tensor([7])}}
    obj.label_asym_dict = {7: {"coordinate_mask": torch.ones(16)}}
    obj.pred_token_dict = {
        "entity_to_asym": {0: torch.tensor([7])},
        "entity_mol_id": torch.tensor([0] * 16),
        "is_ligand": torch.tensor([0] * 16),
    }
    chosen = obj.find_anchor_asym_chain_in_predictions()
    assert chosen == 7, f"expected asym_id 7, got {chosen!r}"


if __name__ == "__main__":
    test_find_anchor_with_no_candidates_raises_readable_value_error()
    test_find_anchor_with_valid_candidate_returns_asym_id()
    print("OK")
