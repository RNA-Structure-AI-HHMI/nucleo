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

"""Target bootstrap and the comparison of a run with the published numbers.

unit_boot() and cluster_boot() are the bootstrap of the paper's figure scripts: units resampled with replacement
(numpy default_rng(seed).integers), the statistic of the concatenated draw, 2.5 / 97.5 percentiles. cluster_boot()
with unit "target" first sorts the values, so a table's row order never changes an interval. The protocol's
`bootstrap.unit` is "target".

compare() pairs a run's per-target table with a reference table (the published one, evals/paper_results/) on the
targets both hold: means, paired difference, its target-bootstrap interval and better / worse counts. It never drops a
target silently: a target with a non-finite value on either side makes that metric not computable, and `note` names
it. Every row carries n, the number of targets it covers.
"""

from dataclasses import asdict, dataclass

import numpy as np

NOT_COMPUTABLE = "not computable (a value is missing)"


def unit_boot(values, units, n=10000, seed=0, stat=np.mean):
    """The 95% percentile interval of stat(values), resampling whole units with replacement."""
    values = np.asarray(values, float)
    units = np.asarray(units)
    uc = np.unique(units)
    idx = [np.where(units == u)[0] for u in uc]
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(uc), len(uc))
        out[i] = stat(np.concatenate([values[idx[j]] for j in pick]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def cluster_boot(values, clusters=None, n=10000, seed=0, stat=np.mean, unit="target"):
    """The interval of stat(values) with targets as units; unit "cluster" resamples whole clusters instead."""
    if unit == "cluster":
        return unit_boot(values, clusters, n=n, seed=seed, stat=stat)
    if unit != "target":
        raise ValueError(f"bootstrap unit {unit!r} is not target or cluster")
    values = np.sort(np.asarray(values, float))
    return unit_boot(values, np.arange(len(values)), n=n, seed=seed, stat=stat)


def boot(values, protocol_boot):
    """cluster_boot() with the protocol's bootstrap block {n, seed, unit}."""
    return cluster_boot(values, n=protocol_boot["n"], seed=protocol_boot["seed"], unit=protocol_boot["unit"])


@dataclass
class Comparison:
    """A run's mean against a reference table's mean on the same targets, with the paired difference."""
    metric: str
    n: int
    value: float  # the run's mean over the shared targets
    reference: float  # the reference table's mean over the same targets
    delta: float  # value - reference
    ci_lo: float
    ci_hi: float
    better: int  # targets that improved, in the metric's better direction
    worse: int
    note: str = ""

    def row(self):
        return asdict(self)


def compare(cand, ref, metrics, protocol_boot):
    """cand / ref: per-target DataFrames (column `target` + metric columns); metrics: {name: {higher_is_better}}.
    Returns one Comparison per metric over the targets both tables hold."""
    c, r = cand.set_index("target"), ref.set_index("target")
    t = sorted(c.index.intersection(r.index))
    out = []
    for m, mc in metrics.items():
        if not t or m not in c.columns or m not in r.columns:
            continue
        bad = [
            (x, side) for x in t for side, tab in (("run", c), ("reference", r)) if not np.isfinite(float(tab.at[x, m]))
        ]
        if bad:
            out.append(
                Comparison(
                    m,
                    len(t),
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    0,
                    0,
                    f"{NOT_COMPUTABLE}: " + ", ".join(f"{x} ({s})" for x, s in bad),
                )
            )
            continue
        d = c.loc[t, m].to_numpy(float) - r.loc[t, m].to_numpy(float)
        lo, hi = boot(d, protocol_boot)
        s = 1 if mc.get("higher_is_better", True) else -1
        out.append(
            Comparison(
                m,
                len(t),
                float(c.loc[t, m].mean()),
                float(r.loc[t, m].mean()),
                float(d.mean()),
                lo,
                hi,
                int((s * d > 0).sum()),
                int((s * d < 0).sum()),
            )
        )
    return out
