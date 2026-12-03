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

from typing import Optional

import torch
import torch.nn as nn

from nucleo.model import sample_confidence


def get_complex_level_rankers(scores, keys):
    assert all([k in ["plddt", "gpde", "ptm", "ranking_score"] for k in keys])
    rankers = {}
    for key in keys:
        if key not in scores:
            continue  # a sample set without this confidence (e.g. no confidence head) gets no ranker for it
        if key == "gpde":
            descending = False
        else:
            descending = True
        ranking = scores[key].argsort(dim=0, descending=descending)
        rankers[f"{key}.rank1"] = lambda x, rank1_idx=ranking[0].item(): x[
            ..., rank1_idx
        ]
    return rankers


def add_diff_metrics(scores, ranker_keys):
    diff_metrics = {
        "diff/best_worst": scores["best"] - scores["worst"],
        "diff/best_random": scores["best"] - scores["random"],
        "diff/best_median": scores["best"] - scores["median"],
    }

    for key in ranker_keys:
        if f"{key}.rank1" not in scores:
            continue
        diff_metrics.update(
            {
                f"diff/best_{key}": scores["best"] - scores[f"{key}.rank1"],
                f"diff/{key}_median": scores[f"{key}.rank1"] - scores["median"],
            }
        )
    scores.update(diff_metrics)
    return scores


_LDDT_ENTITY_KEYS = ("rna", "dna", "protein")  # no ligand: LDDT needs polymer backbone


class LDDTMetrics(nn.Module):
    """LDDT: complex + per-entity (rna, dna, protein) buckets.

    A pure-distance lDDT, used as a training signal. It runs no stereochemistry
    checks, so a model with correct contacts and broken covalent geometry scores
    as if it were clean; it reads higher than OpenStructure's sterics-checked
    lDDT, and the gap grows with the geometry damage. Benchmark numbers come
    from `benchmark/scoring` (`lddt_ost`; see `benchmark/scoring/README.md`).

    Ligands get no bucket: LDDT is defined over a radius neighbourhood of
    polymer residues.
    """

    def __init__(self, configs):
        super(LDDTMetrics, self).__init__()
        self.eps = configs.metrics.lddt.eps
        self.configs = configs
        self.chunk_size = self.configs.infer_setting.lddt_metrics_chunk_size
        self.lddt_base = LDDT(eps=self.eps)
        self.per_entity_metrics = bool(configs.metrics.get("per_entity_metrics", False))

        self.complex_ranker_keys = configs.metrics.get(
            "complex_ranker_keys", ["plddt", "gpde", "ptm"]
        )

    def _lddt_over_mask(
        self,
        pred_coordinate: torch.Tensor,  # [N_sample, N_atom, 3]
        true_coordinate: torch.Tensor,  # [N_atom, 3]
        lddt_mask: torch.Tensor,  # [N_atom, N_atom] bool/float
    ) -> torch.Tensor:
        """Run LDDT over an arbitrary atom-pair mask. Returns [N_sample].

        Returns a NaN tensor if the mask has zero nonzero entries (subset
        has no atom pairs surviving the radius test).
        """
        n_sample = pred_coordinate.shape[0]
        if int(lddt_mask.sum().item()) == 0:
            return torch.full(
                (n_sample,),
                float("nan"),
                device=pred_coordinate.device,
                dtype=pred_coordinate.dtype,
            )
        return self.lddt_base.forward(
            pred_coordinate=pred_coordinate,
            true_coordinate=true_coordinate,
            lddt_mask=lddt_mask,
            chunk_size=self.chunk_size,
        )

    def compute_lddt(
        self,
        pred_dict: dict,
        label_dict: dict,
        feature_dict: Optional[dict] = None,
    ):
        """Complex-level LDDT + (optionally) per-entity LDDT buckets.

        Args:
            pred_dict:    must contain "coordinate" [N_sample, N_atom, 3].
            label_dict:   must contain "coordinate" [N_atom, 3] and
                          "lddt_mask" [N_atom, N_atom].
            feature_dict: if provided AND configs.metrics.per_entity_metrics,
                          the per-atom booleans is_rna / is_dna / is_protein
                          are used to emit additional per-entity LDDT
                          buckets. Each bucket restricts the sparse
                          lddt_mask to pairs where BOTH endpoints fall in
                          the subset. NaN if no such pairs exist.

        Returns:
            Dict mapping bucket name → [N_sample] tensor. Always contains
            "complex"; "rna" / "dna" / "protein" keys appear only when
            per-entity metrics are enabled.
        """
        out = {}
        pred_coordinate = pred_dict["coordinate"]
        true_coordinate = label_dict["coordinate"]
        lddt_mask = label_dict["lddt_mask"]

        out["complex"] = self._lddt_over_mask(
            pred_coordinate, true_coordinate, lddt_mask
        )

        if not self.per_entity_metrics or feature_dict is None:
            return out

        # Per-entity buckets: restrict the atom-pair mask to pairs where
        # BOTH endpoints are in the subset. For an RNA-only sample, the
        # RNA mask equals the complex mask, so the two LDDTs are identical.
        for key in _LDDT_ENTITY_KEYS:
            feat_key = f"is_{key}"
            if feat_key not in feature_dict:
                continue
            is_subset = feature_dict[feat_key].to(lddt_mask.dtype)
            # Outer product selects pairs where both endpoints are in subset.
            pair_mask = is_subset.unsqueeze(-1) * is_subset.unsqueeze(-2)
            subset_lddt_mask = lddt_mask * pair_mask
            out[key] = self._lddt_over_mask(
                pred_coordinate, true_coordinate, subset_lddt_mask
            )

        return out

    def aggregate(
        self,
        vals,
        dim: int = -1,
        aggregators: dict = {},
    ):
        N_sample = vals.size(dim)
        median_index = N_sample // 2
        basic_sample_aggregators = {
            "best": lambda x: x.max(dim=dim)[0],
            "worst": lambda x: x.min(dim=dim)[0],
            "random": lambda x: x.select(dim=dim, index=0),
            "mean": lambda x: x.mean(dim=dim),
            "median": lambda x: x.sort(dim=dim, descending=True)[0].select(
                dim=dim, index=median_index
            ),
        }
        sample_aggregators = {**basic_sample_aggregators, **aggregators}

        return {
            agg_name: agg_func(vals)
            for agg_name, agg_func in sample_aggregators.items()
        }

    def aggregate_lddt(self, lddt_dict, per_sample_summary_confidence):
        # Merge summary_confidence results
        confidence_scores = sample_confidence.merge_per_sample_confidence_scores(
            per_sample_summary_confidence
        )

        # Ranker keys apply only to the complex bucket; per-entity buckets
        # get the plain aggregators (see rmsd_metrics.aggregate_rmsd).
        complex_level_ranker = get_complex_level_rankers(
            confidence_scores, self.complex_ranker_keys
        )

        out = {}
        complex_lddt = self.aggregate(
            lddt_dict["complex"], aggregators=complex_level_ranker
        )
        complex_lddt = add_diff_metrics(complex_lddt, self.complex_ranker_keys)
        # Pass rate: per target, 1.0 if best-of-N LDDT >= 0.60 else 0.0; the
        # cross-target ".avg" aggregator turns this into the fraction of solved
        # targets (LDDT >= 0.60).
        if "best" in complex_lddt:
            complex_lddt["passrate@0.60"] = (complex_lddt["best"] >= 0.60).float()
        for name, value in complex_lddt.items():
            out[f"lddt/complex/{name}"] = value

        for key in _LDDT_ENTITY_KEYS:
            if key not in lddt_dict:
                continue
            agg = self.aggregate(lddt_dict[key])
            if "best" in agg:
                agg["passrate@0.60"] = (agg["best"] >= 0.60).float()
            for name, value in agg.items():
                out[f"lddt/{key}/{name}"] = value

        return out, {}


class LDDT(nn.Module):
    """LDDT base metrics"""

    def __init__(self, eps: float = 1e-10):
        super(LDDT, self).__init__()
        self.eps = eps

    def _chunk_base_forward(self, pred_distance, true_distance) -> torch.Tensor:
        distance_error_l1 = torch.abs(
            pred_distance - true_distance
        )  # [N_sample, N_pair_sparse]
        thresholds = [0.5, 1, 2, 4]
        sparse_pair_lddt = (
            torch.stack([distance_error_l1 < t for t in thresholds], dim=-1)
            .to(dtype=distance_error_l1.dtype)
            .mean(dim=-1)
        )  # [N_sample, N_pair_sparse]
        del distance_error_l1
        # Compute mean
        if sparse_pair_lddt.numel() == 0:  # corespand to all zero in dense mask
            sparse_pair_lddt = torch.zeros_like(sparse_pair_lddt)
        lddt = torch.mean(sparse_pair_lddt, dim=-1)
        return lddt

    def _chunk_forward(
        self, pred_distance, true_distance, chunk_size: Optional[int] = None
    ) -> torch.Tensor:
        if chunk_size is None:
            return self._chunk_base_forward(pred_distance, true_distance)
        else:
            lddt = []
            N_sample = pred_distance.shape[-2]
            no_chunks = N_sample // chunk_size + (N_sample % chunk_size != 0)
            for i in range(no_chunks):
                lddt_i = self._chunk_base_forward(
                    pred_distance[
                        ...,
                        i * chunk_size : (i + 1) * chunk_size,
                        :,
                    ],
                    true_distance,
                )
                lddt.append(lddt_i)
            lddt = torch.cat(lddt, dim=-1)  # [N_sample]
            return lddt

    def _calc_sparse_dist(self, pred_coordinate, true_coordinate, l_index, m_index):
        pred_coords_l = pred_coordinate.index_select(
            -2, l_index
        )  # [N_sample, N_atom_sparse_l, 3]
        pred_coords_m = pred_coordinate.index_select(
            -2, m_index
        )  # [N_sample, N_atom_sparse_m, 3]
        true_coords_l = true_coordinate.index_select(
            -2, l_index
        )  # [N_atom_sparse_l, 3]
        true_coords_m = true_coordinate.index_select(
            -2, m_index
        )  # [N_atom_sparse_m, 3]

        pred_distance_sparse_lm = torch.norm(
            pred_coords_l - pred_coords_m, p=2, dim=-1
        )  # [N_sample, N_pair_sparse]
        true_distance_sparse_lm = torch.norm(
            true_coords_l - true_coords_m, p=2, dim=-1
        )  # [N_sample, N_pair_sparse]
        return pred_distance_sparse_lm, true_distance_sparse_lm

    def forward(
        self,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        lddt_mask: torch.Tensor,
        chunk_size: Optional[int] = None,
    ) -> dict[str, torch.Tensor]:
        """LDDT: evaluated on complex, chains and interfaces
        sparse implementation, which largely reduce cuda memory when atom num reaches 10^4 +

        Args:
            pred_coordinate (torch.Tensor): the pred coordinates
                [N_sample, N_atom, 3]
            true_coordinate (torch.Tensor): the ground truth atom coordinates
                [N_atom, 3]
            lddt_mask (torch.Tensor):
                sparse version of [N_atom, N_atom] atompair mask based on bespoke radius of true distance
                [N_nonzero_mask, 2]

        Returns:
            Dict[str, torch.Tensor]:
                "best": [N_eval]
                "worst": [N_eval]
        """
        lddt_indices = torch.nonzero(lddt_mask, as_tuple=True)
        l_index = lddt_indices[0]
        m_index = lddt_indices[1]
        pred_distance_sparse_lm, true_distance_sparse_lm = self._calc_sparse_dist(
            pred_coordinate, true_coordinate, l_index, m_index
        )
        group_lddt = self._chunk_forward(
            pred_distance_sparse_lm, true_distance_sparse_lm, chunk_size=chunk_size
        )  # [N_sample]
        return group_lddt

    @staticmethod
    def compute_lddt_mask(
        true_coordinate: torch.Tensor,
        true_coordinate_mask: torch.Tensor,
        is_nucleotide: torch.Tensor = None,
        is_nucleotide_threshold: float = 30.0,
        threshold: float = 15.0,
    ):
        # Distance mask
        distance_mask = (
            true_coordinate_mask[..., None] * true_coordinate_mask[..., None, :]
        )
        # Distances for all atom pairs
        # Note: we convert to bf16 for saving cuda memory, if performance drops, do not convert it
        distance = (torch.cdist(true_coordinate, true_coordinate) * distance_mask).to(
            true_coordinate.dtype
        )  # [..., N_atom, N_atom]

        # Local mask
        c_lm = distance < threshold  # [..., N_atom, N_atom]
        if is_nucleotide is not None:
            # Use a different radius for nucleotide
            is_nucleotide_mask = is_nucleotide.bool()[..., None]
            c_lm = (distance < is_nucleotide_threshold) * is_nucleotide_mask + c_lm * (
                ~is_nucleotide_mask
            )

        # Zero-out diagonals of c_lm and cast to float
        c_lm = c_lm * (
            1 - torch.eye(n=c_lm.size(-1), device=c_lm.device, dtype=distance.dtype)
        )
        # Zero-out atom pairs without true coordinates
        c_lm = c_lm * distance_mask  # [..., N_atom, N_atom]
        return c_lm
