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

"""structure_external's published rows: the per-target table of a system (nucleo_post_casp | nucleo_casp_fleet) on
eval_external, from evals/paper_results/ (lib/baseline.py). compare reads comparison(): the same rows on the targets a run
scored, with evals/compare_baseline/'s rows for the targets rescored against the shipped references."""

from evals.lib import baseline as B

CELL = "eval_external"


def published(model, only=None):
    return B.per_target(model, CELL, only)


def comparison(model, only=None):
    return B.compare_per_target(model, CELL, only)
