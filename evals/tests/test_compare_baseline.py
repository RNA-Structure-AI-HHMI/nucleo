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

"""compare_baseline/: the published structures of the targets whose shipped reference differs from the paper's
preparation, rescored against the shipped file. Its per-target rows recompute from its structures; compare reads them
in place of the published rows, while paper_results/ (and every summary) stays as published."""

import hashlib
from types import SimpleNamespace

import pandas as pd

from evals.calibration import run as C
from evals.lib import baseline as B
from evals.lib.util import EVALS
from evals.scoring.pipeline import per_target
from evals.structure_internal import baseline as SI


def test_sums_and_targets():
    for line in (B.COMPARE_DIR / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        assert hashlib.sha256((B.COMPARE_DIR / name).read_bytes()).hexdigest() == sha, name
    assert B.rescored() == ["mol13", "mol14", "mol9"]
    t = pd.read_csv(EVALS / "structure_internal/targets.tsv", sep="\t", keep_default_na=False).set_index("target")
    assert all(t.at[x, "reference"] for x in B.rescored())


def test_rows_recompute_and_overlay():
    cs = B.read("structures.tsv", B.COMPARE_DIR)
    pub = B.read("structures.tsv")
    same = pub.set_index("structure_id").loc[cs.structure_id]
    keep = [c for c in cs.columns if not c.startswith(("raw_", "relaxed_")) or c == "relaxed_status"]
    assert (
        (cs.set_index("structure_id")[keep[1:]].fillna("").astype(str) == same[keep[1:]].fillna("").astype(str))
        .all()
        .all()
    )
    for model, mp in (("nucleo_post_casp", None), ("nucleo_casp_fleet", 1)):
        s = B.compare_structures(model, only=B.rescored())
        s = s.assign(part="x", member=s.member.fillna(""))
        for m in ("tm", "relaxed_tm", "relaxed_lddt_ost", "relaxed_gdtts_ost", "relaxed_rmsd_allatom_kabsch"):
            s[f"{m}__status"] = "OK"
        got = per_target(s, 5, mp).set_index("target")
        want = B.compare_per_target(model, only=B.rescored()).set_index("target")
        for col in ("best5_tm", "best5_lddt", "best5_gdtts", "best5_rmsd", "top1_tm", "best5_tm_raw"):
            assert (got.loc[want.index, col].round(4) - want[col]).abs().max() < 1.5e-4, (model, col)
        full = SI.comparison(model)
        assert len(full) == 33 and set(full.target) == set(B.per_target(model, "eval_internal").target)
        other = full[~full.target.isin(B.rescored())].set_index("target")
        assert other.equals(B.per_target(model, "eval_internal").set_index("target").loc[other.index])


def test_calibration_compare_reads_the_rescored_structures():
    card = SimpleNamespace(id="nucleo_post_casp", kind="checkpoint")
    a = C.published(card, ["mol9", "9cfn"])
    b = C.published(card, ["mol9", "9cfn"], rescored=True)
    assert len(a) == len(b) == 30
    m9a, m9b = a[a.target == "mol9"].relaxed_lddt_ost.to_numpy(), b[b.target == "mol9"].relaxed_lddt_ost.to_numpy()
    assert (m9a != m9b).any()
    assert (a[a.target == "9cfn"].relaxed_tm.to_numpy() == b[b.target == "9cfn"].relaxed_tm.to_numpy()).all()
