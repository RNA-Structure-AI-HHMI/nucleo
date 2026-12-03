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

"""tmscore_casp (nucleo/metrics/tmscore_casp_metrics.py): the reference lookup of the in-training TM-score and the
aggregate keys. eval_internal reads benchmark/data/gt/internal/ (or $NUCLEO_GT_ROOT/internal), eval_external
benchmark/data/gt/external/ and gt_public/ (the reference of every target in evals/structure_external/targets.tsv); a
target without a benchmark reference falls back to the eval-written ground truth; an
unscorable file is NaN, not an exception. Data-free except the shipped references; the scoring checks need USalign.
Run: PYTHONPATH=. python -m pytest tests/test_tmscore_casp.py
"""

import math
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch
from ml_collections import ConfigDict

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmark"))
from nucleo.metrics.tmscore_casp_metrics import TMScoreCASPMetrics  # noqa: E402

GT = REPO / "benchmark/data/gt"
CFG = ConfigDict({"metrics": {"complex_ranker_keys": ["plddt"]}})
needs_usalign = pytest.mark.skipif(
    not (os.environ.get("NUCLEO_USALIGN") or shutil.which("USalign")),
    reason="USalign not found (NUCLEO_USALIGN or PATH)",
)


@pytest.mark.skipif(bool(os.environ.get("NUCLEO_GT_ROOT")), reason="NUCLEO_GT_ROOT moves the internal references")
def test_reference_lookup():
    m = TMScoreCASPMetrics(CFG)
    assert m.reference_for("eval_internal", "mol9", "/eval/gt.cif") == str(GT / "internal/mol9.pdb")
    assert m.reference_for("eval_internal", "tc19z", "/eval/gt.cif") == str(GT / "internal/tc19z.cif")
    assert m.reference_for("eval_internal_selfss", "mol13", "x") == str(GT / "internal/mol13.pdb")
    assert m.reference_for("eval_external", "9cfn", "/eval/gt.cif") == str(GT / "external/9CFN.pdb")
    assert m.reference_for("eval_internal", "not_a_target", "/eval/gt.cif") == "/eval/gt.cif"
    assert m.reference_for("some_other_set", "mol9", "/eval/gt.cif") == "/eval/gt.cif"
    tt = [line.split("\t") for line in (REPO / "evals/structure_external/targets.tsv").read_text().splitlines()[1:]]
    assert len(tt) == 27
    for target, _, ref, _ in tt:
        assert m.reference_for("eval_external", target, "/eval/gt.cif") == str(REPO / ref), target


@needs_usalign
def test_values_and_aggregate():
    m = TMScoreCASPMetrics(CFG)
    ref = str(GT / "external/9CFN.pdb")
    out = m.compute_tmscore("/eval/gt.cif", [ref, "/nonexistent.cif"], torch.device("cpu"), "eval_external", "9cfn")
    assert out["reference"] == ref
    assert abs(out["rna"][0].item() - 1.0) < 1e-3 and math.isnan(out["rna"][1].item())
    agg, _ = m.aggregate_tmscore(out, [{"plddt": 1.0}, {"plddt": 0.0}])
    for k in ("best", "mean", "median", "plddt.rank1", "passrate@0.45", "frac_scored"):
        assert f"tmscore_casp/rna/{k}" in agg, (k, sorted(agg))
    assert abs(agg["tmscore_casp/rna/frac_scored"].item() - 0.5) < 1e-6
