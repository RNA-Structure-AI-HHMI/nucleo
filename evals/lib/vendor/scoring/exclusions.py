# Copied from benchmark/scoring/exclusions.py by evals/lib/vendor/sync.py. Do not edit here: re-copy. Never run its main().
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

"""Targets dropped from every table, and why.

Kept in its own module with NO third-party imports so a submit script can read
it on the login node:

    python3 -m scoring.exclusions        # -> "9ZCC"

A list that decides what to spend GPU on and a list that decides what to report
must be the same list.
"""

from __future__ import annotations

EXCLUDE = {
    "9ZCC": "every uridine is 1-methylpseudouridine (B8H): the reference carries "
    "354 B8H and ZERO canonical U, and the input JSON flattens all of them "
    "to plain U, so the model cannot see the modification that defines the "
    "target. It is a synthetic RNA origami from Yadav et al. Nat Commun "
    "2026, a paper about how base modifications shift tertiary structure, "
    "and the deposited title says 'twist corrected'. Its scores show "
    "exactly that failure: correct local helices assembled at the wrong "
    "global twist (GDT-TS 0.122, 58 A RMSD at lDDT 0.720). Excluded on "
    "chemistry, not on a reference defect.",
}


if __name__ == "__main__":
    print(" ".join(sorted(EXCLUDE)))
