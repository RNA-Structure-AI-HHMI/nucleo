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

"""The README tables are the published summaries rendered by lib/render.py (never edited by hand), the result-file
READMEs document every column, and the vendor copy of benchmark/scoring is current."""

import json

import pandas as pd

from evals.lib import render as R
from evals.lib import results
from evals.lib.vendor import sync


def test_readme_blocks_current():
    for path, names in R.BLOCKS.items():
        text = path.read_text()
        for n in names:
            assert R.put(text, n, R.block(n)) == text, (path, n)


def test_headline_numbers():
    acc = R.accuracy()
    assert "| TM-score | 0.621 [0.568, 0.673] | 0.592 [0.540, 0.645] | +0.029 [+0.001, +0.060] | 32 / 28 |" in acc
    assert "| RNA pTM vs TM-score | 0.811 [0.688, 0.879] | 0.545 [0.412, 0.630] |" in R.confidence()


def test_results_readme_documents_every_column(tmp_path):
    pd.DataFrame(
        columns=[
            "target",
            "member",
            "seed",
            "sample",
            "model",
            "reference",
            "plddt",
            "ptm_rna",
            "shipped",
            "relaxed_tm",
            "relaxed_tm__status",
            "best5_tm",
        ]
    ).to_csv(tmp_path / "structures.tsv", sep="\t", index=False)
    (tmp_path / "run.json").write_text(json.dumps({}))
    from evals.lib.protocol import Protocol

    text = results.readme(tmp_path, "structure_external", "x", Protocol().eval("structure_external"))
    assert not results.undocumented(text) and "## run.json" in text


def test_vendor_current():
    assert sync.stale() == []
