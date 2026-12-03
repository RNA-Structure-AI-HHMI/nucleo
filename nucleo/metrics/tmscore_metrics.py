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

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Aggregation of per-sample TM-scores (best / worst / mean / median, confidence rankers, pass rate).

The base of `TMScoreCASPMetrics` (nucleo/metrics/tmscore_casp_metrics.py), which computes the scores with
`benchmark/scoring`.
"""

import logging
from typing import Dict, List

import torch
import torch.nn as nn

from nucleo.metrics.lddt_metrics import get_complex_level_rankers, add_diff_metrics


class TMScoreMetrics(nn.Module):
    """Sample aggregators and complex-level confidence rankers for a tensor of TM-scores."""

    def __init__(self, configs):
        super(TMScoreMetrics, self).__init__()
        self.configs = configs
        self.complex_ranker_keys = configs.metrics.get(
            "complex_ranker_keys", ["plddt", "gpde", "ptm"]
        )

    def aggregate(
        self,
        vals,
        dim: int = -1,
        aggregators: dict = {},
    ):
        """Aggregate TM-score values across samples.

        Args:
            vals: Tensor of TM-score values
            dim: Dimension to aggregate over
            aggregators: Additional aggregator functions

        Returns:
            Tuple of (aggregated_values, additional_info)
        """
        if vals.numel() == 0:
            # Return empty results if no values
            return {}, {}

        # A failed sample may be tagged -1.0 (a real TM-score is in [0, 1], so
        # -1.0 is unambiguous). Convert to nan here so reductions skip it rather
        # than dragging mean / min / median toward -1.
        vals = vals.masked_fill(vals == -1.0, float("nan"))

        def _max_skipnan(x):
            finite = torch.where(torch.isnan(x), torch.full_like(x, -float("inf")), x)
            out = finite.max(dim=dim)[0]
            all_nan = torch.isnan(x).all(dim=dim)
            return torch.where(all_nan, torch.full_like(out, float("nan")), out)

        def _min_skipnan(x):
            finite = torch.where(torch.isnan(x), torch.full_like(x, float("inf")), x)
            out = finite.min(dim=dim)[0]
            all_nan = torch.isnan(x).all(dim=dim)
            return torch.where(all_nan, torch.full_like(out, float("nan")), out)

        # For TM-score, higher values are better. nan-aware reductions skip
        # USalign failures; random returns sample-0 unchanged.
        basic_sample_aggregators = {
            "best": _max_skipnan,
            "worst": _min_skipnan,
            "random": lambda x: x.select(dim=dim, index=0),
            "mean": lambda x: x.nanmean(dim=dim),
            "median": lambda x: x.nanmedian(dim=dim).values,
        }

        basic_sample_aggregators.update(aggregators)
        scores = {key: agg_fn(vals) for key, agg_fn in basic_sample_aggregators.items()}

        return scores, {}

    def aggregate_tmscore(
        self,
        tmscore_dict: dict,
        summary_confidence: List[Dict[str, float]],
        aggregators: dict = {},
    ):
        """Aggregate TM-score metrics with complex-level rankers.

        Args:
            tmscore_dict (dict): Dictionary containing TM-score values
            summary_confidence (List[Dict]): Summary confidence scores for ranking
            aggregators (dict): Additional aggregator functions

        Returns:
            Tuple of (aggregated_metrics, ranking_info)
        """
        if not tmscore_dict or "complex" not in tmscore_dict:
            # Return empty results if no TM-score data
            return {}, {}

        vals = tmscore_dict["complex"]
        aggregated_scores, _ = self.aggregate(vals, aggregators=aggregators)

        # Add complex-level rankers if we have confidence data
        if summary_confidence and len(summary_confidence) > 0:
            try:
                # Convert summary confidence to the expected format for rankers
                confidence_dict = {}
                for key in self.complex_ranker_keys:
                    if any(key in conf for conf in summary_confidence):
                        confidence_values = torch.tensor(
                            [conf.get(key, 0.0) for conf in summary_confidence],
                            device=vals.device,
                        )
                        confidence_dict[key] = confidence_values

                if confidence_dict:
                    rankers = get_complex_level_rankers(
                        confidence_dict, self.complex_ranker_keys
                    )
                    for ranker_name, ranker_fn in rankers.items():
                        # Same failure (-1.0) → nan conversion as aggregate(),
                        # so confidence-selected ranker values don't carry -1 through
                        # downstream cross-target aggregation.
                        val = ranker_fn(vals)
                        aggregated_scores[ranker_name] = torch.where(
                            val == -1.0, torch.full_like(val, float("nan")), val
                        )

                    # Add difference metrics
                    aggregated_scores = add_diff_metrics(
                        aggregated_scores, self.complex_ranker_keys
                    )
            except Exception as e:
                logging.warning(f"Error adding complex-level rankers for TM-score: {e}")

        out = {}
        # Pass rate: per target, 1.0 if best-of-N TM-score >= 0.45 else 0.0
        # (a NaN best = all USalign failures counts as not solved); the
        # cross-target ".avg" aggregator turns this into the fraction of solved
        # targets (TM >= 0.45).
        # Complex bucket
        if "best" in aggregated_scores:
            aggregated_scores["passrate@0.45"] = (
                aggregated_scores["best"] >= 0.45
            ).float()
        for key, value in aggregated_scores.items():
            out[f"tmscore/complex/{key}"] = value

        return out, {}
