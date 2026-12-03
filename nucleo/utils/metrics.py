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

import csv
import os

import numpy as np
import torch

from nucleo.utils.distributed import gather_and_merge

common_aggregator = {
    "avg": lambda x: np.mean(x),
    "median": lambda x: np.median(x),
    "pct90": lambda x: np.percentile(x, 90),
    "pct99": lambda x: np.percentile(x, 99),
    "max": lambda x: np.max(x),
    "min": lambda x: np.min(x),
}


def load_category_map(path, column="category"):
    """Load a TSV with a 'target' column and a category column (default 'category') into {target: category}, the
    target lower-cased as eval sample names are.

    Rows with a blank/missing category or 'none' are skipped (untracked targets). Returns
    {} when `path` is falsy or missing, so callers can invoke it unconditionally.
    """
    if not path or not os.path.exists(path):
        return {}
    cat_map = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            target = (row.get("target") or "").strip().lower()
            category = (row.get(column) or "").strip()
            if target and category and category != "none":
                cat_map[target] = category
    return cat_map


def load_category_map_for_test(data_config, test_name):
    """Resolve a test set's ``base_info.category_map`` path and load it.

    The eval loops use this to mirror every per-target metric into a
    f"{test_name}_{category}" namespace, giving each RNA subset its own wandb
    panel group. ``base_info.category_column`` names the column (default 'category'). Returns {} when the set
    declares no category_map.
    """
    try:
        set_cfg = getattr(data_config, test_name, None)
        base_info = set_cfg.base_info if set_cfg is not None else {}
        path = base_info.get("category_map", None)
        column = base_info.get("category_column", "category")
    except Exception:
        path, column = None, "category"
    return load_category_map(path, column)


def load_combined_category_map(data_config):
    """data.category_combined: {name, test_sets, category_map, category_column}. Every per-target metric
    of a sample in one of ``test_sets`` is also mirrored into f"{name}_{category}", so a category pools its targets
    across those sets. Returns (name, set of test sets, {target: category}); (None, set(), {}) when not configured."""
    cfg = (
        data_config.get("category_combined", None)
        if hasattr(data_config, "get")
        else None
    )
    if not cfg or not cfg.get("name", None):
        return None, set(), {}
    sets = cfg.get("test_sets", [])
    sets = set(sets.value if hasattr(sets, "value") else sets)
    return (
        cfg.name,
        sets,
        load_category_map(
            cfg.get("category_map", None), cfg.get("category_column", "category")
        ),
    )


class SimpleMetricAggregator(object):
    """A quite simple metrics calculator that only do simple metrics aggregation."""

    def __init__(
        self, aggregator_names=None, gather_before_calc=True, need_gather=True
    ):
        super(SimpleMetricAggregator, self).__init__()
        self.gather_before_calc = gather_before_calc
        self.need_gather = need_gather
        self._metric_data = {}

        self.aggregators = {name: common_aggregator[name] for name in aggregator_names}

    def add(self, key, value, namespace="default"):
        value_dict = self._metric_data.setdefault(namespace, {})
        value_dict.setdefault(key, [])
        if isinstance(value, (float, int)):
            # Check for NaN or inf in scalar values
            if not np.isfinite(value):
                return  # Skip this value
            value = np.array([value])
        elif isinstance(value, torch.Tensor):
            if value.dim() == 0:
                scalar_value = value.item()
                # Check for NaN or inf in scalar tensor
                if not np.isfinite(scalar_value):
                    return  # Skip this value
                value = np.array([scalar_value])
            else:
                value = value.detach().cpu().numpy()
                # Filter out NaN and inf values from array
                if not np.all(np.isfinite(value)):
                    value = value[np.isfinite(value)]
                    # If all values were invalid, skip entirely
                    if value.size == 0:
                        return
        elif isinstance(value, np.ndarray):
            # Filter out NaN and inf values from array
            if not np.all(np.isfinite(value)):
                value = value[np.isfinite(value)]
                # If all values were invalid, skip entirely
                if value.size == 0:
                    return
        else:
            raise ValueError(f"Unsupported type for metric data: {type(value)}")
        value_dict[key].append(value)

    def calc(self):
        metric_data, self._metric_data = self._metric_data, {}
        if self.need_gather and self.gather_before_calc:
            metric_data = gather_and_merge(
                metric_data, aggregation_func=lambda l: sum(l, [])
            )
        results = {}
        for agg_name, agg_func in self.aggregators.items():
            for namespace, value_dict in metric_data.items():
                for key, data in value_dict.items():
                    plain_key = f"{namespace}/{key}" if namespace != "default" else key
                    plain_key = f"{plain_key}.{agg_name}"
                    # Skip if no data collected for this metric
                    if not data:
                        continue
                    try:
                        concatenated_data = np.concatenate(data, axis=0)
                        # Final check: filter out any remaining NaN/inf values
                        finite_data = concatenated_data[np.isfinite(concatenated_data)]
                        # Only compute metric if we have valid data
                        if finite_data.size > 0:
                            results[plain_key] = agg_func(finite_data)
                    except (ValueError, TypeError) as e:
                        # Log but don't crash if aggregation fails
                        print(f"Warning: Failed to compute metric {plain_key}: {e}")
                        continue
        if self.need_gather and not self.gather_before_calc:  # need gather after calc
            results = gather_and_merge(results, aggregation_func=np.mean)
        return results
