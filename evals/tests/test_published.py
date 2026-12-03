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

"""The published tables recompute: the structure pipeline's per_target() on paper_results/structures.tsv reproduces
paper_results/per_target.tsv for both systems (the fleet with one structure per member), and the accuracy and Agentic
Folding summaries (lib/summary.accuracy, lib/summary.agentic) reproduce summary.tsv. The confidence rows need 10,000
bootstrap resamples per row: their check is `python -m evals summary --check` (an LSF CPU job of a few minutes)."""

import numpy as np
import pandas as pd

from evals.lib import baseline as B
from evals.lib import summary as SM
from evals.scoring.pipeline import per_target, ship_flags


def structures(model):
    s = B.structures(model)
    s = s.assign(part="all", member=s.member.fillna(""))
    for m in ("tm", "relaxed_tm", "relaxed_lddt_ost", "relaxed_gdtts_ost", "relaxed_rmsd_allatom_kabsch"):
        s[f"{m}__status"] = "OK"
    return s


def test_per_target_reproduces_published():
    for model, ship in (
        ("nucleo_post_casp", {"rank_by": "plddt", "top_n": 5}),
        ("nucleo_casp_fleet", {"rank_by": "plddt", "top_n": 5, "max_per_member": 1}),
    ):
        s = structures(model)
        got = per_target(s, 5, ship.get("max_per_member")).set_index("target")
        want = B.per_target(model).set_index("target")
        assert sorted(got.index) == sorted(want.index)
        for col in ("best5_tm", "best5_lddt", "best5_gdtts", "best5_rmsd", "top1_tm", "best5_tm_raw", "mean_plddt"):
            d = (got.loc[want.index, col].round(4) - want[col]).abs().max()
            assert d < 1.5e-4, (model, col, d)
        assert (got.loc[want.index, "n_structures"].to_numpy() == want.n_structures.to_numpy()).all()
        flags = ship_flags(s, ship)[0]
        assert (flags.to_numpy() == s.selected.astype(bool).to_numpy()).all(), model


def test_accuracy_summaries_reproduce():
    sm = B.summary().set_index(["analysis", "model", "group", "quantity"])
    rows = SM.accuracy(B.read("per_target.tsv"), B.targets())
    assert len(rows) == 36
    for r in rows:
        want = sm.loc[("accuracy", r["model"], r["group"], r["quantity"])]
        for f in ("value", "lo", "hi"):
            assert abs(r[f] - want[f]) < 5e-5, (r, f, want[f])
        assert r["n"] == want["n"]
        if "better" in r:
            assert (r["better"], r["worse"]) == (want["better"], want["worse"])


def test_agentic_summaries_reproduce():
    sm = B.summary().set_index(["analysis", "model", "group", "quantity"])
    rows = SM.agentic(B.targets())
    assert len(rows) == 48 and len(sm.loc["agentic"]) == 48
    for r in rows:
        want = sm.loc[("agentic", r["model"], r["group"], r["quantity"])]
        for f in ("value", "lo", "hi"):
            assert abs(r[f] - want[f]) < 5e-5, (r, f, want[f])
        assert r["n"] == want["n"]
        if not pd.isna(want["better"]):
            assert (r["better"], r["worse"]) == (want["better"], want["worse"])


def test_calibration_arms():
    st = B.read("structures.tsv").rename(columns=B.STRUCTURE_COLS)
    arms = SM.arms(st)
    assert len(arms["nucleo_post_casp"]) == 900 and len(arms["nucleo_casp_fleet"]) == 4500
    assert all(len(arms[m]) == 900 for m in SM.MEMBERS)
    sm = B.summary().set_index(["analysis", "model", "group", "quantity"])
    pdb2 = SM.confidence_arm(arms["PDB-2"], n=50)
    want = sm.loc[("fleet_calibration", "PDB-2", "all", "Spearman RNA pTM vs TM (structure)"), "value"]
    assert abs(pdb2["ptm_rna_tm"][0] - want) < 5e-5 and pdb2["ptm_rna_tm"][3] == 900
    post = SM.confidence_arm(arms["nucleo_post_casp"], n=50)
    want = sm.loc[("confidence", "nucleo_post_casp", "all", "Spearman ptm_rna vs TM"), "value"]
    assert abs(post["ptm_rna_tm"][0] - want) < 5e-5
    assert np.isfinite(post["partial_plddt_lddt"][0]) and np.isfinite(post["within_plddt_lddt"][0])
