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

"""evals/lib/stats.py: the target bootstrap equals the paper scripts' cluster_boot / unit_boot (copied verbatim below as
the fixture's reference), and compare() pairs by target, counts better / worse and never drops a target silently."""

import numpy as np
import pandas as pd

from evals.lib import stats as S


def paper_unit_boot(values, units, n=10000, seed=0, stat=np.mean):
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


def paper_cluster_boot(values, clusters, n=10000, seed=0, stat=np.mean, unit="target"):
    if unit == "cluster":
        return paper_unit_boot(values, clusters, n=n, seed=seed, stat=stat)
    values = np.sort(np.asarray(values, float))
    return paper_unit_boot(values, np.arange(len(values)), n=n, seed=seed, stat=stat)


def test_cluster_boot_equals_paper():
    v = np.random.default_rng(3).normal(0.5, 0.2, 37)
    assert S.cluster_boot(v, n=2000) == paper_cluster_boot(v, None, n=2000)
    assert S.cluster_boot(v[::-1], n=2000) == S.cluster_boot(v, n=2000)  # row order never changes an interval
    cl = np.arange(37) % 5
    assert S.cluster_boot(v, cl, n=2000, unit="cluster") == paper_cluster_boot(v, cl, n=2000, unit="cluster")
    assert S.boot(v, {"n": 2000, "seed": 0, "unit": "target"}) == paper_cluster_boot(v, None, n=2000)


def test_compare():
    c = pd.DataFrame(
        {"target": ["a", "b", "c", "d"], "best5_tm": [0.5, 0.6, 0.7, 0.2], "best5_rmsd": [3.0, 2.0, 1.0, 9.0]}
    )
    r = pd.DataFrame(
        {"target": ["b", "a", "c", "e"], "best5_tm": [0.5, 0.5, 0.8, 0.9], "best5_rmsd": [3.0, 3.0, 1.0, 1.0]}
    )
    m = {"best5_tm": {"higher_is_better": True}, "best5_rmsd": {"higher_is_better": False}}
    out = {x.metric: x for x in S.compare(c, r, m, {"n": 500, "seed": 0, "unit": "target"})}
    tm, rmsd = out["best5_tm"], out["best5_rmsd"]
    assert tm.n == 3 and abs(tm.delta - (0.1 - 0.1) / 3) < 1e-12 and (tm.better, tm.worse) == (1, 1)
    assert (rmsd.better, rmsd.worse) == (1, 0)
    c.loc[0, "best5_tm"] = np.nan
    bad = {x.metric: x for x in S.compare(c, r, m, {"n": 100, "seed": 0, "unit": "target"})}["best5_tm"]
    assert np.isnan(bad.delta) and "a (run)" in bad.note
