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

"""Clash metrics for evaluation.

Wraps `compute_clash_stats()` from nucleo.metrics.clash and produces per-sample
tensors + wandb-friendly aggregated scalars. Mirrors the LDDTMetrics / RMSDMetrics
pattern in runner/train_rna.py.
"""

import torch
import torch.nn as nn

from nucleo.metrics.clash import compute_clash_stats


# Per-entity clash buckets. All four are meaningful for clash (atom-level
# overlap well-defined for any set of heavy atoms, including isolated
# ligand atoms). Each bucket re-runs compute_clash_stats on only the
# atoms of that mol type and reports the clashes *within* that subsystem.
_ENTITY_KEYS = ("rna", "dna", "protein", "ligand")


def _slice_for_subset(
    pred_coordinate: torch.Tensor,  # [N_sample, N_atom, 3]
    elements_one_hot: torch.Tensor,  # [N_atom, N_elem]
    asym_id: torch.Tensor,  # [N_token]
    atom_to_token_idx: torch.Tensor,  # [N_atom]
    residue_index: torch.Tensor,  # [N_token]
    atom_mask: torch.Tensor,  # [N_atom] bool, atoms to keep
):
    """Return atom/token tensors restricted to `atom_mask` atoms, with tokens
    compactly remapped. Returns None if the subset has < 2 atoms (no pairs).
    """
    keep = torch.nonzero(atom_mask.bool(), as_tuple=True)[0]
    if keep.numel() < 2:
        return None
    new_coords = pred_coordinate.index_select(-2, keep)
    new_elements = elements_one_hot.index_select(0, keep)
    old_tokens_for_atoms = atom_to_token_idx.index_select(0, keep)
    # Remap tokens to compact [0 .. K-1], dropping tokens with no surviving atoms.
    unique_old_tokens, new_a2t = torch.unique(old_tokens_for_atoms, return_inverse=True)
    new_asym = asym_id.index_select(0, unique_old_tokens)
    new_residue = residue_index.index_select(0, unique_old_tokens)
    return new_coords, new_elements, new_asym, new_a2t, new_residue


class ClashMetrics(nn.Module):
    """Graded atomic-clash metrics: complex (intra/inter) + per-entity subsets."""

    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        clash_cfg = configs.metrics.clash
        # ListValue wrappers require .value to get the underlying list
        self.vdw_thresholds = tuple(
            clash_cfg.vdw_thresholds.value
            if hasattr(clash_cfg.vdw_thresholds, "value")
            else clash_cfg.vdw_thresholds
        )
        self.distance_thresholds = tuple(
            clash_cfg.distance_thresholds.value
            if hasattr(clash_cfg.distance_thresholds, "value")
            else clash_cfg.distance_thresholds
        )
        self.top_k_worst = int(clash_cfg.top_k_worst)
        self.chunk_size = int(clash_cfg.chunk_size)
        self.auto_chunk_threshold = int(
            getattr(clash_cfg, "auto_chunk_threshold", 4096)
        )
        self.per_entity_metrics = bool(configs.metrics.get("per_entity_metrics", False))

    def compute_clash(self, pred_dict: dict, feature_dict: dict) -> dict:
        """Compute per-sample clash statistics.

        Args:
            pred_dict:    must contain "coordinate" of shape [N_sample, N_atom, 3]
            feature_dict: the input_feature_dict. Required keys:
                          ref_element, asym_id, atom_to_token_idx, residue_index.

        Returns:
            Dict of per-sample tensors, shape [N_sample] each, plus a side-channel
            "_per_sample_worst" list (for per-sample JSON dump only; not aggregated).
        """
        coords = pred_dict["coordinate"]
        per_sample = compute_clash_stats(
            pred_coordinate=coords,
            elements_one_hot=feature_dict["ref_element"],
            asym_id=feature_dict["asym_id"],
            atom_to_token_idx=feature_dict["atom_to_token_idx"],
            residue_index=feature_dict["residue_index"],
            vdw_thresholds=self.vdw_thresholds,
            distance_thresholds=self.distance_thresholds,
            top_k_worst=self.top_k_worst,
            chunk_size=self.chunk_size,
            auto_chunk_threshold=self.auto_chunk_threshold,
        )

        # Stack scalar fields across samples → [N_sample] tensors.
        if not per_sample:
            return {}
        scalar_keys = [k for k, v in per_sample[0].items() if torch.is_tensor(v)]
        out: dict = {
            k: torch.stack([s[k] for s in per_sample], dim=0) for k in scalar_keys
        }

        # Derived summary: total severe clashes (intra + inter) at 0.60 threshold
        # if present, plus total moderate (0.75). Gives us one-line headline numbers.
        if 0.60 in self.vdw_thresholds:
            out["vdw_count_severe_total"] = (
                out["vdw_count_intra_0.6"] + out["vdw_count_inter_0.6"]
            )
        if 0.75 in self.vdw_thresholds:
            out["vdw_count_moderate_total"] = (
                out["vdw_count_intra_0.75"] + out["vdw_count_inter_0.75"]
            )

        # Per-entity buckets: re-run compute_clash_stats on atoms restricted
        # to each mol type. Interpretation is "clashes *within* the RNA
        # subsystem" (both atoms RNA), analogous to LDDT / RMSD per-entity.
        # NaN tensors if the subset has < 2 atoms (no possible pairs).
        if self.per_entity_metrics:
            n_sample = coords.shape[0]
            for key in _ENTITY_KEYS:
                feat_key = f"is_{key}"
                if feat_key not in feature_dict:
                    continue
                sliced = _slice_for_subset(
                    pred_coordinate=coords,
                    elements_one_hot=feature_dict["ref_element"],
                    asym_id=feature_dict["asym_id"],
                    atom_to_token_idx=feature_dict["atom_to_token_idx"],
                    residue_index=feature_dict["residue_index"],
                    atom_mask=feature_dict[feat_key],
                )
                if sliced is None:
                    # Subset absent or <2 atoms → NaN across all sample-dim stats.
                    for k in scalar_keys:
                        out[f"{k}_{key}"] = torch.full(
                            (n_sample,),
                            float("nan"),
                            device=coords.device,
                            dtype=torch.float32,
                        )
                    continue
                sub_coords, sub_elements, sub_asym, sub_a2t, sub_residue = sliced
                sub_per_sample = compute_clash_stats(
                    pred_coordinate=sub_coords,
                    elements_one_hot=sub_elements,
                    asym_id=sub_asym,
                    atom_to_token_idx=sub_a2t,
                    residue_index=sub_residue,
                    vdw_thresholds=self.vdw_thresholds,
                    distance_thresholds=self.distance_thresholds,
                    top_k_worst=0,  # skip top-k tracking for subsets
                    chunk_size=self.chunk_size,
                    auto_chunk_threshold=self.auto_chunk_threshold,
                )
                sub_keys = [
                    k for k, v in sub_per_sample[0].items() if torch.is_tensor(v)
                ]
                for k in sub_keys:
                    out[f"{k}_{key}"] = torch.stack(
                        [s[k] for s in sub_per_sample], dim=0
                    )
                # Derived totals per subset.
                if 0.60 in self.vdw_thresholds:
                    out[f"vdw_count_severe_total_{key}"] = (
                        out[f"vdw_count_intra_0.6_{key}"]
                        + out[f"vdw_count_inter_0.6_{key}"]
                    )
                if 0.75 in self.vdw_thresholds:
                    out[f"vdw_count_moderate_total_{key}"] = (
                        out[f"vdw_count_intra_0.75_{key}"]
                        + out[f"vdw_count_inter_0.75_{key}"]
                    )

        # Keep the worst-clash lists out of the tensor dict (ragged; JSON-dump only).
        out["_per_sample_worst"] = [s["top_k_worst"] for s in per_sample]
        return out

    @staticmethod
    def _aggregate_sample_dim(vals: torch.Tensor, aggregators: dict = None) -> dict:
        """Reduce a [N_sample] tensor along the sample dimension."""
        aggregators = aggregators or {}
        N_sample = vals.size(0)
        median_index = N_sample // 2
        basic = {
            "best": lambda x: x.min(dim=0)[0],  # best = fewest clashes
            "worst": lambda x: x.max(dim=0)[0],
            "mean": lambda x: x.mean(dim=0),
            "median": lambda x: x.sort(dim=0, descending=False)[0].select(
                0, median_index
            ),
            "max": lambda x: x.max(dim=0)[0],
        }
        return {name: fn(vals.float()) for name, fn in {**basic, **aggregators}.items()}

    def aggregate_clash(
        self, clash_dict: dict, per_sample_summary_confidence: list
    ) -> dict:
        """Headline clash scalars for wandb (about 7 per test set).

        The per-sample summary JSON dumps hold the full detail (all aggregators,
        all intra/inter breakdowns, top-K worst clashes).
        """
        if not clash_dict:
            return {}, {}

        # Explicit (field, aggregator) pairs to log. Kept deliberately small;
        # add more here if needed, but prefer the per-sample JSON for drill-down.
        LOG_SPEC = [
            ("vdw_count_moderate_total", "mean"),  # headline: avg moderate clashes
            ("vdw_count_moderate_total", "best"),  # best-of-N_sample (min)
            ("vdw_count_severe_total", "mean"),  # headline: avg severe (0.60·VDW)
            ("vdw_count_intra_0.75", "mean"),  # intra breakdown
            ("vdw_count_inter_0.75", "mean"),  # inter breakdown
            ("vdw_per_1000_inter_0.75", "mean"),  # normalized (size-invariant)
            ("af3_count_inter_1.1", "mean"),  # AF3-style hard distance
        ]
        # Per-entity subset headline keys (whenever present in clash_dict).
        # Same headline numbers as above, per mol type.
        if self.per_entity_metrics:
            for key in _ENTITY_KEYS:
                for base, agg in (
                    (f"vdw_count_moderate_total_{key}", "mean"),
                    (f"vdw_count_severe_total_{key}", "mean"),
                ):
                    LOG_SPEC.append((base, agg))

        # Cache per-field aggregations so we only reduce each tensor once.
        agg_cache: dict = {}
        out: dict = {}
        for field, agg in LOG_SPEC:
            if field not in clash_dict:
                continue
            if field not in agg_cache:
                agg_cache[field] = self._aggregate_sample_dim(clash_dict[field])
            if agg in agg_cache[field]:
                out[f"clash/{field}/{agg}"] = agg_cache[field][agg]
        return out, {}
