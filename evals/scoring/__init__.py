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

"""The 3D scorer of the evals: benchmark/scoring's score_pair, copied in evals/lib/vendor/scoring/ (each file's line 1
names its source). The structure evals and calibration import it from here.

score_pair() here first asserts both tools: USalign 20241108 (the copy's own check) and OpenStructure 2.11.1.
values() flattens a record into {metric: value or None, metric__status: status}: a failed metric is None with its
status, never 0.0.
"""

from evals.lib.vendor.scoring import tools as _tools
from evals.lib.vendor.scoring.contract import MetricValue, ScoreRecord, Status
from evals.lib.vendor.scoring.exclusions import EXCLUDE
from evals.lib.vendor.scoring.score import score_pair as _score_pair

__all__ = [
    "EXCLUDE",
    "METRICS",
    "MetricValue",
    "OST_VERSION",
    "ScoreRecord",
    "Status",
    "assert_tools",
    "score_pair",
    "values",
]
OST_VERSION = "2.11.1"
METRICS = ("tm", "lddt_ost", "gdtts_ost", "rmsd_allatom_kabsch")


def assert_tools():
    ua, ost = _tools.assert_environment()
    if OST_VERSION not in ost.split():
        raise RuntimeError(f"{_tools.OST_BIN} reports {ost!r}, not OpenStructure {OST_VERSION}")
    return ua, ost


def score_pair(model, reference, **kw):
    if not kw.get("tm_only"):
        assert_tools()
    return _score_pair(model, reference, **kw)


def values(rec, metrics=METRICS):
    items = dict(rec.metric_items())
    out = {}
    for m in metrics:
        mv = items[m]
        out[m] = float(mv.value) if mv.is_ok else None
        out[f"{m}__status"] = mv.status.value
    return out
