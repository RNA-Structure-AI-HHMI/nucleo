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

"""RNA pTM: pTM over the RNA tokens only, with US-align's RNA d0 and the RNA token count. The runners write it into
each structure's summary-confidence JSON beside `ptm` (key `ptm_rna`); the structure evals carry it in their
structures tables (evals/scoring/pipeline.py CONF), and calibration correlates it with TM-score.

check() holds calibration to an all-or-none rule per arm: RNA pTM on every structure, or on none (the RNA pTM rows
are then left out); a table with it on some structures only is refused, since a partial set would change the
population of the RNA pTM rows without saying so.
"""

import math

KEY = "ptm_rna"


def value(conf):
    """RNA pTM of a summary-confidence dict, or None when absent or not finite."""
    x = conf.get(KEY)
    return float(x) if x is not None and math.isfinite(float(x)) else None


def check(structures, arm=""):
    """True when every structure has an RNA pTM, False when none has; raises when only some have it."""
    have = structures[KEY].notna() if KEY in structures.columns else None
    if have is None or not have.any():
        return False
    if not have.all():
        raise SystemExit(
            f"calibration{' ' + arm if arm else ''}: RNA pTM on {int(have.sum())} of {len(have)} "
            f"structures; every structure or none"
        )
    return True
