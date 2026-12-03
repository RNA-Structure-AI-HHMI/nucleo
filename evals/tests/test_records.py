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

"""The frozen records hold the same 60 targets (33 internal / 27 external, 35 natural / 25 synthetic): both targets.tsv
tables, categories/target_origin.tsv, scoring/reference_experiment.tsv, benchmark/data/target_rna_type.tsv and
paper_results/targets.tsv; benchmark/data/gt holds only the shipped references (27 external, 5 internal);
paper_results/SHA256SUMS holds."""

import hashlib

import pandas as pd

from evals.lib import baseline as B
from evals.lib.util import EVALS, REPO


def read(p):
    return pd.read_csv(p, sep="\t", keep_default_na=False, dtype=str)


def test_same_60_everywhere():
    paper = B.targets()
    assert len(paper) == 60 and (paper.cell == "eval_internal").sum() == 33
    assert dict(paper.group.value_counts()) == {"natural": 35, "synthetic": 25}
    want = set(paper.target)
    i, e = read(EVALS / "structure_internal/targets.tsv"), read(EVALS / "structure_external/targets.tsv")
    assert set(i.target) | set(e.target) == want and not set(i.target) & set(e.target)
    assert set(i.target) == set(paper.target[paper.cell == "eval_internal"])
    for p in (
        EVALS / "categories/target_origin.tsv",
        EVALS / "scoring/reference_experiment.tsv",
        REPO / "benchmark/data/target_rna_type.tsv",
    ):
        t = read(p)
        assert set(t.target) == want and len(t) == 60, p
    o = read(EVALS / "categories/target_origin.tsv").set_index("target")
    assert (o.loc[paper.target, "origin"].to_numpy() == paper.origin.to_numpy()).all()
    ty = read(REPO / "benchmark/data/target_rna_type.tsv").set_index("target")
    assert (ty.loc[paper.target, "group"].to_numpy() == paper.group.to_numpy()).all()


def test_loader_cells_match():
    for cell, n in (("eval_internal", 33), ("eval_external", 27)):
        ids = (REPO / f"configs/resources/{cell}_ids.txt").read_text().split()
        assert sorted(ids) == sorted(B.targets(cell).target) and len(ids) == n


def test_gt_holds_only_shipped_references():
    shipped = set()
    for ev in ("structure_internal", "structure_external"):
        t = read(EVALS / ev / "targets.tsv")
        shipped |= {r for r in t.reference if r}
    on_disk = {
        str(p.relative_to(REPO))
        for d in ("benchmark/data/gt", "benchmark/data/gt_public")
        for p in (REPO / d).rglob("*")
        if p.is_file()
    }
    assert on_disk == shipped and len(shipped) == 32


def test_paper_results_sums():
    for line in (EVALS / "paper_results/SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        assert hashlib.sha256((EVALS / "paper_results" / name).read_bytes()).hexdigest() == sha, name
