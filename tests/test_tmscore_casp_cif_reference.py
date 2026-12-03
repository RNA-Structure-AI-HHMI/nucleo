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

"""tmscore_casp reference lookup (nucleo/metrics/tmscore_casp_metrics.py): a benchmark .cif reference is found like a
.pdb one instead of falling back to the eval-written ground truth, and .pdb wins when a target has both."""

import os
from pathlib import Path

import pytest
from ml_collections import ConfigDict

from nucleo.metrics import tmscore_casp_metrics
from nucleo.metrics.tmscore_casp_metrics import TMScoreCASPMetrics

GT = Path(__file__).resolve().parents[1] / "benchmark/data/gt"
CFG = ConfigDict({"metrics": {"complex_ranker_keys": ["plddt"]}})


@pytest.mark.skipif(bool(os.environ.get("NUCLEO_GT_ROOT")), reason="NUCLEO_GT_ROOT moves the internal references")
def test_benchmark_cif_reference_is_found():
    m = TMScoreCASPMetrics(CFG)
    assert m.reference_for("eval_internal", "tc19z", "/eval/gt.cif") == str(GT / "internal/tc19z.cif")
    assert m.reference_for("eval_internal", "mol9", "/eval/gt.cif") == str(GT / "internal/mol9.pdb")


def test_pdb_wins_over_cif(tmp_path, monkeypatch):
    for name in ("X1.cif", "X1.pdb", "X2.cif"):
        (tmp_path / name).write_text("")
    monkeypatch.setattr(tmscore_casp_metrics, "_BENCH_GT", {"rna_test_toy": (tmp_path,)})
    m = TMScoreCASPMetrics(CFG)
    assert m.reference_for("rna_test_toy", "x1", "/eval/gt.cif") == str(tmp_path / "X1.pdb")
    assert m.reference_for("rna_test_toy_selfss", "x2", "/eval/gt.cif") == str(tmp_path / "X2.cif")
