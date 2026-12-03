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

# Copyright 2024 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from typing import Optional

import torch
import torch.nn as nn

from nucleo.data.constants import rdkit_vdws

RDKIT_VDWS = torch.tensor(rdkit_vdws)
ID2TYPE = {0: "UNK", 1: "lig", 2: "prot", 3: "dna", 4: "rna"}

# Chunking defaults. Auto-activated when chunk_size=0 and the largest block
# exceeds AUTO_CHUNK_ATOM_THRESHOLD. AUTO_CHUNK_SIZE keeps peak memory of
# `[chunk, N_total]` fp32 matrices under ~1 GB for N_total ≤ ~60k.
AUTO_CHUNK_ATOM_THRESHOLD = 4096
AUTO_CHUNK_SIZE = 2048


def get_vdw_radii(elements_one_hot):
    """get vdw radius for each atom according to their elements"""
    element_order = elements_one_hot.argmax(dim=1)
    return RDKIT_VDWS.to(element_order.device)[element_order]


@torch.no_grad()
def compute_clash_stats(
    pred_coordinate: torch.Tensor,
    elements_one_hot: torch.Tensor,
    asym_id: torch.LongTensor,
    atom_to_token_idx: torch.LongTensor,
    residue_index: torch.LongTensor,
    vdw_thresholds: tuple = (0.75, 0.60),
    distance_thresholds: tuple = (1.1, 1.5),
    top_k_worst: int = 20,
    chunk_size: int = 0,
    auto_chunk_threshold: int = AUTO_CHUNK_ATOM_THRESHOLD,
) -> list[dict]:
    """Graded atomic-clash statistics per sample.

    Works for RNA, DNA, protein, ligand, and complexes, with no per-type exclusion.
    Intra-chain and inter-chain clashes are reported separately.

    Bond exclusion (a simple heuristic):
      - Same token (i.e. same residue): excluded.
      - Same asym_id AND |residue_index_i - residue_index_j| <= 1: excluded
        (backbone-bonded or adjacent residues on the same chain).
    The code consults no bond graph, so a covalent bond outside these two
    exclusions (for example a branched, cyclic or covalent-ligand link) counts
    as a nonbonded pair.

    Args:
        pred_coordinate:   [N_sample, N_atom, 3]   heavy-atom coordinates
        elements_one_hot:  [N_atom, N_elements]    one-hot element encoding
        asym_id:           [N_token]               chain id per token
        atom_to_token_idx: [N_atom]                token index per atom
        residue_index:     [N_token]               residue index per token
        vdw_thresholds:    ratios d/(r_i+r_j) below which a pair is a clash.
                           Conventionally 0.75 = moderate, 0.60 = severe.
        distance_thresholds: hard distance cutoffs (Å) for AF3-style counts.
        top_k_worst:       how many worst-overlap clashes to retain per sample.
        chunk_size:        chunk along the row axis if > 0. Streams the
                           accumulation per chunk so peak memory stays at
                           O(chunk_size * N_total) instead of O(N_total^2).
                           If 0 (default), auto-activated to AUTO_CHUNK_SIZE
                           when any block exceeds auto_chunk_threshold.
        auto_chunk_threshold: atom count above which chunking is auto-enabled
                           when chunk_size=0. Set ≤0 to disable auto-chunking.

    Returns:
        List of per-sample dicts (length N_sample). Each dict contains:
          - n_heavy_atoms                    (int scalar tensor)
          - n_nonbonded_pairs_intra          (int scalar tensor)
          - n_nonbonded_pairs_inter          (int scalar tensor)
          - vdw_count_intra_{thresh}         (int scalar tensor)  for each vdw_thresholds
          - vdw_count_inter_{thresh}         (int scalar tensor)
          - vdw_frac_intra_{thresh}          (float scalar tensor)
          - vdw_frac_inter_{thresh}          (float scalar tensor)
          - vdw_per_1000_intra_{thresh}      (float scalar tensor)
          - vdw_per_1000_inter_{thresh}      (float scalar tensor)
          - af3_count_intra_{thresh}         (int scalar tensor)  for each distance_thresholds
          - af3_count_inter_{thresh}         (int scalar tensor)
          - top_k_worst                      (list of dicts: i, j, dist, vdw_sum, overlap, scope)
    """
    device = pred_coordinate.device
    dtype_f = pred_coordinate.dtype
    N_sample, N_atom, _ = pred_coordinate.shape

    # Per-atom VDW radii and asym_id (broadcast token->atom).
    vdw_per_atom = get_vdw_radii(elements_one_hot).to(
        device=device, dtype=dtype_f
    )  # [N_atom]
    atom_asym_id = asym_id.to(device)[atom_to_token_idx]  # [N_atom]
    atom_res_idx = residue_index.to(device)[atom_to_token_idx]  # [N_atom]

    unique_chains = torch.unique(atom_asym_id).tolist()
    atom_tok_dev = atom_to_token_idx.to(device)

    # Pre-compute per-chain index tensors and their sizes so we can decide on
    # auto-chunking before entering the per-sample loop.
    chain_info = []
    max_chain_size = 0
    for cid in unique_chains:
        idx = torch.nonzero(atom_asym_id == cid, as_tuple=True)[0]
        n = int(idx.numel())
        if n > max_chain_size:
            max_chain_size = n
        chain_info.append((cid, idx, n))

    effective_chunk = int(chunk_size)
    if (
        effective_chunk <= 0
        and auto_chunk_threshold > 0
        and max_chain_size > auto_chunk_threshold
    ):
        effective_chunk = AUTO_CHUNK_SIZE
        logging.warning(
            "[clash] Auto-activating chunking: max chain has %d atoms "
            "(> threshold %d); using chunk_size=%d. Set "
            "configs.metrics.clash.chunk_size explicitly to silence this.",
            max_chain_size,
            auto_chunk_threshold,
            effective_chunk,
        )
    elif effective_chunk > 0:
        logging.info(
            "[clash] Chunking enabled: chunk_size=%d (max chain=%d atoms)",
            effective_chunk,
            max_chain_size,
        )

    # Prepare per-sample accumulators.
    out_per_sample: list[dict] = []

    for s in range(N_sample):
        coords = pred_coordinate[s]  # [N_atom, 3]

        stats = {
            "n_heavy_atoms": torch.tensor(N_atom, device=device),
            "n_nonbonded_pairs_intra": torch.tensor(0, device=device, dtype=torch.long),
            "n_nonbonded_pairs_inter": torch.tensor(0, device=device, dtype=torch.long),
        }
        for t in vdw_thresholds:
            stats[f"vdw_count_intra_{t}"] = torch.tensor(
                0, device=device, dtype=torch.long
            )
            stats[f"vdw_count_inter_{t}"] = torch.tensor(
                0, device=device, dtype=torch.long
            )
        for t in distance_thresholds:
            stats[f"af3_count_intra_{t}"] = torch.tensor(
                0, device=device, dtype=torch.long
            )
            stats[f"af3_count_inter_{t}"] = torch.tensor(
                0, device=device, dtype=torch.long
            )

        # Worst-clash heap (tracked by overlap = vdw_sum - dist, descending).
        worst_list: list[dict] = []

        # --- Intra-chain: stream row-chunks per chain ---
        for _cid, idx_i, n_i in chain_info:
            if n_i < 2:
                continue
            coords_i = coords[idx_i]
            vdw_i = vdw_per_atom[idx_i]
            res_i = atom_res_idx[idx_i]
            tok_i = atom_tok_dev[idx_i]

            n_pairs = _intra_chain_accumulate(
                stats,
                worst_list,
                coords_i,
                vdw_i,
                res_i,
                tok_i,
                idx_i,
                vdw_thresholds,
                distance_thresholds,
                top_k_worst,
                effective_chunk,
            )
            stats["n_nonbonded_pairs_intra"] = (
                stats["n_nonbonded_pairs_intra"] + n_pairs
            )

        # --- Inter-chain: stream row-chunks per chain pair ---
        for a, (_cid_a, idx_a, n_a) in enumerate(chain_info):
            if n_a == 0:
                continue
            coords_a = coords[idx_a]
            vdw_a = vdw_per_atom[idx_a]
            for _cid_b, idx_b, n_b in chain_info[a + 1 :]:
                if n_b == 0:
                    continue
                coords_b = coords[idx_b]
                vdw_b = vdw_per_atom[idx_b]

                n_pairs = _inter_chain_accumulate(
                    stats,
                    worst_list,
                    coords_a,
                    vdw_a,
                    idx_a,
                    coords_b,
                    vdw_b,
                    idx_b,
                    vdw_thresholds,
                    distance_thresholds,
                    top_k_worst,
                    effective_chunk,
                )
                stats["n_nonbonded_pairs_inter"] = (
                    stats["n_nonbonded_pairs_inter"] + n_pairs
                )

        # Derived fields: fractions and per-1000-atom normalizations.
        n_atoms_f = max(N_atom, 1)
        for t in vdw_thresholds:
            pairs_intra = stats["n_nonbonded_pairs_intra"].clamp_min(1).float()
            pairs_inter = stats["n_nonbonded_pairs_inter"].clamp_min(1).float()
            stats[f"vdw_frac_intra_{t}"] = (
                stats[f"vdw_count_intra_{t}"].float() / pairs_intra
            )
            stats[f"vdw_frac_inter_{t}"] = (
                stats[f"vdw_count_inter_{t}"].float() / pairs_inter
            )
            stats[f"vdw_per_1000_intra_{t}"] = (
                stats[f"vdw_count_intra_{t}"].float() / n_atoms_f * 1000.0
            )
            stats[f"vdw_per_1000_inter_{t}"] = (
                stats[f"vdw_count_inter_{t}"].float() / n_atoms_f * 1000.0
            )

        # Sort worst list by overlap descending, keep top_k.
        worst_list.sort(key=lambda c: -c["overlap"])
        stats["top_k_worst"] = worst_list[:top_k_worst]

        out_per_sample.append(stats)

    return out_per_sample


def _intra_chain_accumulate(
    stats,
    worst_list,
    coords,
    vdw,
    res,
    tok,
    idx_global,
    vdw_thresholds,
    distance_thresholds,
    top_k,
    chunk,
) -> int:
    """Accumulate intra-chain clash stats, streaming row-chunks when `chunk > 0`.

    Returns the total count of nonbonded pairs considered (upper triangle).
    Peak memory is O(chunk * n) instead of O(n^2) when chunked.
    """
    n = coords.shape[0]
    device = coords.device

    def _row_slice(start: int, end: int) -> int:
        c_rows = coords[start:end]
        v_rows = vdw[start:end]
        r_rows = res[start:end]
        t_rows = tok[start:end]
        dists = torch.cdist(c_rows, coords)  # [rows, n]
        # Upper triangle via global col > global row; ensures each pair counted once
        # across chunks and excludes the diagonal.
        row_global = torch.arange(start, end, device=device).unsqueeze(1)
        col_global = torch.arange(n, device=device).unsqueeze(0)
        triu = col_global > row_global
        same_tok = t_rows[:, None] == tok[None, :]
        adj_res = (r_rows[:, None] - res[None, :]).abs() <= 1
        nonbonded = triu & ~same_tok & ~adj_res
        n_pairs_block = int(nonbonded.sum().item())
        if n_pairs_block == 0:
            return 0
        vdw_sum = v_rows[:, None] + vdw[None, :]
        rel_dist = dists / vdw_sum
        _accumulate(
            stats,
            dists,
            rel_dist,
            vdw_sum,
            nonbonded,
            vdw_thresholds,
            distance_thresholds,
            scope="intra",
        )
        _update_worst(
            worst_list,
            idx_global[start:end],
            idx_global,
            dists,
            vdw_sum,
            nonbonded,
            top_k=top_k,
            scope="intra",
        )
        return n_pairs_block

    step = n if (chunk <= 0 or n <= chunk) else chunk
    total = 0
    for start in range(0, n, step):
        total += _row_slice(start, min(start + step, n))
    return total


def _inter_chain_accumulate(
    stats,
    worst_list,
    coords_a,
    vdw_a,
    idx_a,
    coords_b,
    vdw_b,
    idx_b,
    vdw_thresholds,
    distance_thresholds,
    top_k,
    chunk,
) -> int:
    """Accumulate inter-chain clash stats, streaming row-chunks along axis A.

    All pairs are treated as nonbonded (simple heuristic; see the note in
    compute_clash_stats). Returns the total number of pairs.
    """
    n_a = coords_a.shape[0]

    def _row_slice(start: int, end: int) -> int:
        c_rows = coords_a[start:end]
        v_rows = vdw_a[start:end]
        dists = torch.cdist(c_rows, coords_b)  # [rows, n_b]
        nonbonded = torch.ones_like(dists, dtype=torch.bool)
        n_pairs_block = dists.numel()
        vdw_sum = v_rows[:, None] + vdw_b[None, :]
        rel_dist = dists / vdw_sum
        _accumulate(
            stats,
            dists,
            rel_dist,
            vdw_sum,
            nonbonded,
            vdw_thresholds,
            distance_thresholds,
            scope="inter",
        )
        _update_worst(
            worst_list,
            idx_a[start:end],
            idx_b,
            dists,
            vdw_sum,
            nonbonded,
            top_k=top_k,
            scope="inter",
        )
        return n_pairs_block

    step = n_a if (chunk <= 0 or n_a <= chunk) else chunk
    total = 0
    for start in range(0, n_a, step):
        total += _row_slice(start, min(start + step, n_a))
    return total


def _accumulate(
    stats: dict,
    dists: torch.Tensor,
    rel_dist: torch.Tensor,
    vdw_sum: torch.Tensor,
    nonbonded: torch.Tensor,
    vdw_thresholds: tuple,
    distance_thresholds: tuple,
    scope: str,
) -> None:
    """Accumulate clash counts for a block of nonbonded atom pairs."""
    # Nonbonded masking: set excluded pairs to +inf so they fail all threshold tests.
    inf = torch.tensor(float("inf"), device=dists.device, dtype=dists.dtype)
    dists_nb = torch.where(nonbonded, dists, inf)
    rel_dist_nb = torch.where(nonbonded, rel_dist, inf)

    for t in vdw_thresholds:
        key = f"vdw_count_{scope}_{t}"
        stats[key] = stats[key] + (rel_dist_nb < t).sum().long()
    for t in distance_thresholds:
        key = f"af3_count_{scope}_{t}"
        stats[key] = stats[key] + (dists_nb < t).sum().long()


def _update_worst(
    worst_list: list,
    idx_a: torch.Tensor,
    idx_b: torch.Tensor,
    dists: torch.Tensor,
    vdw_sum: torch.Tensor,
    nonbonded: torch.Tensor,
    top_k: int,
    scope: str,
) -> None:
    """Append the worst clashes from this block (by overlap = vdw_sum - dist)."""
    if top_k <= 0:
        return
    # Moderate clash threshold as a prefilter to keep this cheap.
    candidate = nonbonded & (dists < 0.75 * vdw_sum)
    if not candidate.any():
        return
    ii, jj = torch.where(candidate)
    overlaps = (vdw_sum[ii, jj] - dists[ii, jj]).detach().cpu().tolist()
    ds = dists[ii, jj].detach().cpu().tolist()
    vs = vdw_sum[ii, jj].detach().cpu().tolist()
    gi = idx_a[ii].detach().cpu().tolist()
    gj = idx_b[jj].detach().cpu().tolist()
    # Drop same-atom self pairs that can appear in intra when idx_a == idx_b.
    for a_idx, b_idx, d, v, o in zip(gi, gj, ds, vs, overlaps):
        if a_idx == b_idx:
            continue
        worst_list.append(
            {
                "i": int(a_idx),
                "j": int(b_idx),
                "dist": float(d),
                "vdw_sum": float(v),
                "overlap": float(o),
                "scope": scope,
            }
        )
    # Bound memory: drop worst beyond a generous margin before the final sort.
    if len(worst_list) > top_k * 8:
        worst_list.sort(key=lambda c: -c["overlap"])
        del worst_list[top_k * 4 :]


class Clash(nn.Module):
    def __init__(
        self,
        af3_clash_threshold=1.1,
        vdw_clash_threshold=0.75,
        compute_af3_clash=True,
        compute_vdw_clash=True,
    ):
        super().__init__()
        self.af3_clash_threshold = af3_clash_threshold
        self.vdw_clash_threshold = vdw_clash_threshold
        self.compute_af3_clash = compute_af3_clash
        self.compute_vdw_clash = compute_vdw_clash

    def forward(
        self,
        pred_coordinate,
        asym_id,
        atom_to_token_idx,
        is_ligand,
        is_protein,
        is_dna,
        is_rna,
        mol_id: Optional[torch.Tensor] = None,
        elements_one_hot: Optional[torch.Tensor] = None,
    ):
        chain_info = self.get_chain_info(
            asym_id=asym_id,
            atom_to_token_idx=atom_to_token_idx,
            is_ligand=is_ligand,
            is_protein=is_protein,
            is_dna=is_dna,
            is_rna=is_rna,
            mol_id=mol_id,
            elements_one_hot=elements_one_hot,
        )
        return self._check_clash_per_chain_pairs(
            pred_coordinate=pred_coordinate, **chain_info
        )

    def get_chain_info(
        self,
        asym_id,
        atom_to_token_idx,
        is_ligand,
        is_protein,
        is_dna,
        is_rna,
        mol_id: Optional[torch.Tensor] = None,
        elements_one_hot: Optional[torch.Tensor] = None,
    ):
        # Get chain info
        asym_id = asym_id.long()
        asym_id_to_asym_mask = {
            aid.item(): asym_id == aid for aid in torch.unique(asym_id)
        }
        N_chains = len(asym_id_to_asym_mask)
        # Make sure it is from 0 to N_chain-1
        assert N_chains == asym_id.max() + 1

        # Check and compute chain_types
        chain_types = []
        mol_id_to_asym_ids, asym_id_to_mol_id = {}, {}
        atom_type = (1 * is_ligand + 2 * is_protein + 3 * is_dna + 4 * is_rna).long()
        if self.compute_vdw_clash:
            assert mol_id is not None
            assert elements_one_hot is not None

        for aid in range(N_chains):
            atom_chain_mask = asym_id_to_asym_mask[aid][atom_to_token_idx]
            atom_type_i = atom_type[atom_chain_mask]
            assert len(atom_type_i.unique()) == 1
            if atom_type_i[0].item() == 0:
                logging.warning(
                    "Unknown asym_id type: not in ligand / protein / dna / rna"
                )
            chain_types.append(ID2TYPE[atom_type_i[0].item()])
            if self.compute_vdw_clash:
                # Check if all atoms in a chain are from the same molecule
                mol_id_i = mol_id[atom_chain_mask].unique().item()
                mol_id_to_asym_ids.setdefault(mol_id_i, []).append(aid)
                asym_id_to_mol_id[aid] = mol_id_i

        chain_info = {
            "N_chains": N_chains,
            "atom_to_token_idx": atom_to_token_idx,
            "asym_id_to_asym_mask": asym_id_to_asym_mask,
            "atom_type": atom_type,
            "mol_id": mol_id,
            "elements_one_hot": elements_one_hot,
            "chain_types": chain_types,
        }

        if self.compute_vdw_clash:
            chain_info.update({"asym_id_to_mol_id": asym_id_to_mol_id})

        return chain_info

    def get_chain_pair_violations(
        self,
        pred_coordinate,
        violation_type,
        chain_1_mask,
        chain_2_mask,
        elements_one_hot: Optional[torch.Tensor] = None,
    ):
        chain_1_coords = pred_coordinate[chain_1_mask, :]
        chain_2_coords = pred_coordinate[chain_2_mask, :]
        pred_dist = torch.cdist(chain_1_coords, chain_2_coords)
        if violation_type == "af3":
            clash_per_atom_pair = (
                pred_dist < self.af3_clash_threshold
            )  # [ N_atom_chain_1, N_atom_chain_2]
            clashed_col, clashed_row = torch.where(clash_per_atom_pair)
            clash_atom_pairs = torch.stack((clashed_col, clashed_row), dim=-1)
        else:
            assert elements_one_hot is not None
            vdw_radii_i, vdw_radii_j = (
                get_vdw_radii(elements_one_hot[chain_1_mask, :]),
                get_vdw_radii(elements_one_hot[chain_2_mask, :]),
            )
            vdw_sum_pair = (
                vdw_radii_i[:, None] + vdw_radii_j[None, :]
            )  # [N_atom_chain_1, N_atom_chain_2]
            relative_vdw_distance = pred_dist / vdw_sum_pair
            clash_per_atom_pair = (
                relative_vdw_distance < self.vdw_clash_threshold
            )  # [N_atom_chain_1, N_atom_chain_2]
            clashed_col, clashed_row = torch.where(clash_per_atom_pair)
            clash_rel_dist = relative_vdw_distance[clashed_col, clashed_row]
            clashed_global_col = torch.where(chain_1_mask)[0][clashed_col]
            clashed_global_row = torch.where(chain_2_mask)[0][clashed_row]
            clash_atom_pairs = torch.stack(
                (clashed_global_col, clashed_global_row, clash_rel_dist), dim=-1
            )
        return clash_atom_pairs

    def _check_clash_per_chain_pairs(
        self,
        pred_coordinate,
        atom_to_token_idx,
        N_chains,
        atom_type,
        chain_types,
        elements_one_hot,
        asym_id_to_asym_mask,
        mol_id: Optional[torch.Tensor] = None,
        asym_id_to_mol_id: Optional[torch.Tensor] = None,
    ):
        device = pred_coordinate.device
        N_sample = pred_coordinate.shape[0]

        # initialize results
        if self.compute_af3_clash:
            has_af3_clash_flag = torch.zeros(
                N_sample, N_chains, N_chains, device=device, dtype=torch.bool
            )
            af3_clash_details = torch.zeros(
                N_sample, N_chains, N_chains, 2, device=device, dtype=torch.bool
            )
        if self.compute_vdw_clash:
            has_vdw_clash_flag = torch.zeros(
                N_sample, N_chains, N_chains, device=device, dtype=torch.bool
            )
            vdw_clash_details = {}

        skipped_pairs = []
        for sample_id in range(N_sample):
            for i in range(N_chains):
                if chain_types[i] == "UNK":
                    continue
                atom_chain_mask_i = asym_id_to_asym_mask[i][atom_to_token_idx]
                N_chain_i = torch.sum(atom_chain_mask_i).item()
                for j in range(i + 1, N_chains):
                    if chain_types[j] == "UNK":
                        continue
                    chain_pair_type = set([chain_types[i], chain_types[j]])
                    # Skip potential bonded ligand to polymers
                    skip_bonded_ligand = False
                    if (
                        self.compute_vdw_clash
                        and "lig" in chain_pair_type
                        and len(chain_pair_type) > 1
                        and asym_id_to_mol_id[i] == asym_id_to_mol_id[j]
                    ):
                        common_mol_id = asym_id_to_mol_id[i]
                        logging.warning(
                            f"mol_id {common_mol_id} may contain bonded ligand to polymers"
                        )
                        skip_bonded_ligand = True
                        skipped_pairs.append((i, j))
                    atom_chain_mask_j = asym_id_to_asym_mask[j][atom_to_token_idx]
                    N_chain_j = torch.sum(atom_chain_mask_j).item()
                    if self.compute_vdw_clash and not skip_bonded_ligand:
                        vdw_clash_pairs = self.get_chain_pair_violations(
                            pred_coordinate=pred_coordinate[sample_id, :, :],
                            violation_type="vdw",
                            chain_1_mask=atom_chain_mask_i,
                            chain_2_mask=atom_chain_mask_j,
                            elements_one_hot=elements_one_hot,
                        )
                        if vdw_clash_pairs.shape[0] > 0:
                            vdw_clash_details[(sample_id, i, j)] = vdw_clash_pairs
                            has_vdw_clash_flag[sample_id, i, j] = True
                            has_vdw_clash_flag[sample_id, j, i] = True
                    if (
                        chain_types[i] == "lig" or chain_types[j] == "lig"
                    ):  # AF3 clash only consider polymer chains
                        continue
                    if self.compute_af3_clash:
                        af3_clash_pairs = self.get_chain_pair_violations(
                            pred_coordinate=pred_coordinate[sample_id, :, :],
                            violation_type="af3",
                            chain_1_mask=atom_chain_mask_i,
                            chain_2_mask=atom_chain_mask_j,
                        )
                        total_clash = af3_clash_pairs.shape[0]
                        relative_clash = total_clash / min(N_chain_i, N_chain_j)
                        af3_clash_details[sample_id, i, j, 0] = total_clash
                        af3_clash_details[sample_id, i, j, 1] = relative_clash
                        has_af3_clash_flag[sample_id, i, j] = (
                            total_clash > 100 or relative_clash > 0.5
                        )
                        af3_clash_details[sample_id, j, i, :] = af3_clash_details[
                            sample_id, i, j, :
                        ]
                        has_af3_clash_flag[sample_id, j, i] = has_af3_clash_flag[
                            sample_id, i, j
                        ]
        return {
            "summary": {
                "af3_clash": has_af3_clash_flag if self.compute_af3_clash else None,
                "vdw_clash": has_vdw_clash_flag if self.compute_vdw_clash else None,
                "chain_types": chain_types,
                "skipped_pairs": skipped_pairs,
            },
            "details": {
                "af3_clash": af3_clash_details if self.compute_af3_clash else None,
                "vdw_clash": vdw_clash_details if self.compute_vdw_clash else None,
            },
        }
