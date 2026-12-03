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

"""calibration on a fleet's structures: the arms are the fleet and each member, every row carries its n, and the
PDB-2 arm read from the fleet's member rows (900 structures on the 60 targets) equals the published PDB-2 numbers."""

from types import SimpleNamespace

from evals.calibration import run as C
from evals.lib import baseline as B


def test_member_rows_reproduce_published():
    card = SimpleNamespace(id="nucleo_casp_fleet", kind="fleet")
    pub = C.published(card, sorted(B.targets().target))
    assert len(pub) == 4500 and (pub.member == "PDB-2").sum() == 900
    tab = C.table(pub, card, n=50)
    sm = B.summary().set_index(["analysis", "model", "group", "quantity"])
    for q, pq in (
        ("RNA pTM vs TM-score", "Spearman RNA pTM vs TM (structure)"),
        ("pLDDT vs lDDT", "Spearman pLDDT vs lDDT (structure)"),
    ):
        row = tab[(tab.arm == "PDB-2") & (tab.quantity == q) & (tab.statistic == "pooled")].iloc[0]
        assert row.n_structures == 900 and row.n_targets == 60 and (row.n_internal, row.n_external) == (33, 27)
        assert abs(row.value - sm.loc[("fleet_calibration", "PDB-2", "all", pq), "value"]) < 5e-5
    assert set(tab.arm) == {"nucleo_casp_fleet", "PDB-1", "PDB-2", "Distilled-1", "Distilled-2", "Distilled-3"}


def test_partial_rna_ptm_refused():
    card = SimpleNamespace(id="x", kind="checkpoint")
    d = C.published(SimpleNamespace(id="nucleo_post_casp", kind="checkpoint"), ["9cfn", "9e74"])
    d.loc[d.index[0], "ptm_rna"] = float("nan")
    try:
        C.table(d, card, n=10)
    except SystemExit as e:
        assert "every structure or none" in str(e)
    else:
        raise AssertionError("a partial RNA pTM set was not refused")
