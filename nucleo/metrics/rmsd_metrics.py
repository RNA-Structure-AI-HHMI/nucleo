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

"""Self-aligned RMSD of predicted against true atom coordinates, in Angstrom, for the in-training and eval metrics."""

from typing import Optional

import torch
import torch.nn as nn

from nucleo.model import sample_confidence
from nucleo.metrics.rmsd import self_aligned_rmsd
from nucleo.metrics.lddt_metrics import get_complex_level_rankers, add_diff_metrics


# Per-entity RMSD buckets: complex + all four mol types (RMSD is well-defined
# for isolated ligand atoms, unlike LDDT / TM-score which need a polymer
# backbone).
_ENTITY_KEYS = ("rna", "dna", "protein", "ligand")
_MIN_ATOMS_FOR_KABSCH = 3  # below this, SVD alignment is ill-posed


class RMSDMetrics(nn.Module):
    """RMSD: complex + per-entity (rna, dna, protein, ligand) buckets.

    A training signal. Atoms correspond through the shared atom mask; the
    benchmark scorer instead pairs residues on register (Hungarian chain
    assignment, then global NW per pair, with the model renumbered onto the
    reference). For a benchmark RMSD use `benchmark/scoring`
    (`rmsd_c1p_kabsch` / `rmsd_allatom_kabsch`, reflection excluded). On large
    targets TM-score and RMSD can disagree and both be right."""

    def __init__(self, configs):
        super(RMSDMetrics, self).__init__()
        self.eps = configs.metrics.rmsd.eps
        self.allowing_reflection = configs.metrics.rmsd.allowing_reflection
        self.configs = configs
        self.per_entity_metrics = bool(configs.metrics.get("per_entity_metrics", False))
        self.complex_ranker_keys = configs.metrics.get(
            "complex_ranker_keys", ["plddt", "gpde", "ptm"]
        )

    def _rmsd_over_mask(
        self,
        pred_coordinate: torch.Tensor,  # [N_sample, N_atom, 3]
        true_coordinate: torch.Tensor,  # [N_atom, 3]
        atom_mask: torch.Tensor,  # [N_atom], effective per-atom inclusion mask
    ) -> torch.Tensor:
        """Per-sample self-aligned RMSD over a shared atom mask. Returns [N_sample].

        Returns NaN for every sample if the effective mask has < 3 atoms
        (Kabsch alignment is ill-posed below that). The mask is shared across
        N_sample because all diffusion samples have the same atom identity.
        """
        n_sample = pred_coordinate.shape[0]
        n_atoms_in_mask = int(atom_mask.sum().item())
        if n_atoms_in_mask < _MIN_ATOMS_FOR_KABSCH:
            return torch.full(
                (n_sample,),
                float("nan"),
                device=pred_coordinate.device,
                dtype=pred_coordinate.dtype,
            )

        true_coordinate_expanded = true_coordinate.unsqueeze(0).expand_as(
            pred_coordinate
        )  # [N_sample, N_atom, 3]
        mask_expanded = atom_mask.unsqueeze(0).expand(pred_coordinate.shape[:-1])

        rmsd_values = []
        for i in range(n_sample):
            pred_sample = pred_coordinate[i : i + 1]
            true_sample = true_coordinate_expanded[i : i + 1]
            mask_sample = mask_expanded[i : i + 1]

            original_dtype = pred_sample.dtype
            if original_dtype == torch.bfloat16:
                pred_sample = pred_sample.to(torch.float32)
                true_sample = true_sample.to(torch.float32)
                mask_sample = mask_sample.to(torch.float32)

            aligned_rmsd, _, _, _ = self_aligned_rmsd(
                pred_pose=pred_sample,
                true_pose=true_sample,
                atom_mask=mask_sample,
                eps=self.eps,
                reduce=True,
                allowing_reflection=self.allowing_reflection,
            )
            if original_dtype != torch.float32:
                aligned_rmsd = aligned_rmsd.to(original_dtype)
            rmsd_values.append(aligned_rmsd)

        return torch.stack(rmsd_values, dim=0)  # [N_sample]

    def compute_rmsd(
        self,
        pred_dict: dict,
        label_dict: dict,
        feature_dict: Optional[dict] = None,
    ):
        """Complex-level RMSD + (optionally) per-entity RMSD buckets.

        Args:
            pred_dict:    must contain "coordinate" [N_sample, N_atom, 3].
            label_dict:   must contain "coordinate" [N_atom, 3] and
                          "coordinate_mask" [N_atom].
            feature_dict: if provided AND configs.metrics.per_entity_metrics,
                          the per-atom booleans is_rna / is_dna / is_protein /
                          is_ligand are used to emit additional per-entity
                          RMSD buckets. Each bucket is a [N_sample] tensor
                          (NaN if subset has < 3 atoms).

        Returns:
            Dict mapping bucket name → [N_sample] tensor. Always contains
            "complex"; "rna" / "dna" / "protein" / "ligand" keys are present
            only when per-entity metrics are enabled AND the subset exists.
        """
        out = {}
        pred_coordinate = pred_dict["coordinate"]  # [N_sample, N_atom, 3]
        true_coordinate = label_dict["coordinate"]  # [N_atom, 3]
        coordinate_mask = label_dict["coordinate_mask"]  # [N_atom]

        out["complex"] = self._rmsd_over_mask(
            pred_coordinate, true_coordinate, coordinate_mask
        )

        if not self.per_entity_metrics or feature_dict is None:
            return out

        # Per-entity buckets: intersect coordinate_mask with the per-atom
        # mol-type boolean. Featurizer emits these as long tensors; cast to
        # match coordinate_mask dtype before multiplication.
        for key in _ENTITY_KEYS:
            feat_key = f"is_{key}"
            if feat_key not in feature_dict:
                continue
            is_subset = feature_dict[feat_key].to(coordinate_mask.dtype)
            subset_mask = coordinate_mask * is_subset
            out[key] = self._rmsd_over_mask(
                pred_coordinate, true_coordinate, subset_mask
            )

        return out

    def aggregate(
        self,
        vals,
        dim: int = -1,
        aggregators: dict = {},
    ):
        """Reduce per-sample RMSD `vals` ([..., N_sample]) along `dim`: best (lowest), worst, the first sample, mean,
        median, plus any ranker-based `aggregators`. Returns {name: tensor}."""
        N_sample = vals.size(dim)
        median_index = N_sample // 2
        # For RMSD, lower values are better, so we use min for "best" and max for "worst"
        basic_sample_aggregators = {
            "best": lambda x: x.min(dim=dim)[0],  # minimum RMSD is best
            "worst": lambda x: x.max(dim=dim)[0],  # maximum RMSD is worst
            "random": lambda x: x.select(dim=dim, index=0),
            "mean": lambda x: x.mean(dim=dim),
            "median": lambda x: x.sort(dim=dim, descending=False)[0].select(
                dim=dim, index=median_index
            ),
        }
        sample_aggregators = {**basic_sample_aggregators, **aggregators}

        return {
            agg_name: agg_func(vals)
            for agg_name, agg_func in sample_aggregators.items()
        }

    def aggregate_rmsd(self, rmsd_dict, per_sample_summary_confidence):
        """The logged RMSD metrics of one target: `rmsd/<bucket>/<aggregator>` -> tensor, and an empty dict.

        The complex bucket also gets the confidence-ranked picks (complex_ranker_keys); per-entity buckets get the
        plain aggregators only."""
        # Merge summary_confidence results
        confidence_scores = sample_confidence.merge_per_sample_confidence_scores(
            per_sample_summary_confidence
        )

        # Complex ranker keys (plddt / gpde / ranking_score) apply to the
        # complex bucket only. Per-entity buckets get the plain aggregators
        # (mean / median / best / worst / random); ranker-based picks would
        # otherwise double-count the confidence scores and obscure what the
        # extra keys actually measure.
        complex_level_ranker = get_complex_level_rankers(
            confidence_scores, self.complex_ranker_keys
        )

        out = {}
        # Complex bucket: ranker-based aggregators.
        complex_rmsd = self.aggregate(
            rmsd_dict["complex"], aggregators=complex_level_ranker
        )
        complex_rmsd = add_diff_metrics(complex_rmsd, self.complex_ranker_keys)
        for name, value in complex_rmsd.items():
            out[f"rmsd/complex/{name}"] = value

        # Per-entity buckets (only if present in rmsd_dict).
        for key in _ENTITY_KEYS:
            if key not in rmsd_dict:
                continue
            agg = self.aggregate(rmsd_dict[key])
            for name, value in agg.items():
                out[f"rmsd/{key}/{name}"] = value

        return out, {}
