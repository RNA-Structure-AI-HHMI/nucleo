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

"""structure_external: the eval_external cell (27 targets), every metric on relaxed structures. README.md has the
method and the failure table. tasks / collect / score / aggregate are the shared structure pipeline
(evals/scoring/pipeline.py; a fleet card through evals/scoring/fleet.py)."""

# Re-exported: evals/lib/context.eval_module reads the eval interface from this module.
# ruff: noqa: F401
from evals.scoring.pipeline import (
    aggregate,
    collect,
    expected,
    exports,
    failed_models,
    incomplete,
    score,
    score_shard_of,
    tasks,
)
from evals.structure_external.baseline import comparison, published
