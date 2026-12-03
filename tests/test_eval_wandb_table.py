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

"""The eval wandb table (runner/train_rna.py): the best sample by TM-score is shown, with its own TM / lDDT / RMSD, under
column names that say so; lDDT from the rna bucket; no always-N/A legacy TM-score column.
Run: PYTHONPATH=. python tests/test_eval_wandb_table.py   (CPU)
"""

import os
import sys
import tempfile
import traceback
from types import SimpleNamespace

import torch
import wandb

from runner.train_rna import AF3Trainer, best_sample_by_tm

MD = {
    "tmscore_casp": {"rna": torch.tensor([0.31, float("nan"), 0.72, 0.55])},
    "lddt": {"complex": torch.tensor([0.40, 0.41, 0.66, 0.50]), "rna": torch.tensor([0.45, 0.46, 0.70, 0.52])},
    "rmsd": {"complex": torch.tensor([12.0, 11.0, 4.5, 8.0])},
}


def test_best_sample_by_tm():
    i, m = best_sample_by_tm(MD)
    assert i == 2 and abs(m["tm"] - 0.72) < 1e-6 and abs(m["lddt"] - 0.70) < 1e-6 and m["rmsd"] == 4.5
    _, m = best_sample_by_tm({**MD, "lddt": {"complex": MD["lddt"]["complex"]}})
    assert abs(m["lddt"] - 0.66) < 1e-6  # no rna bucket: complex
    i, m = best_sample_by_tm({"lddt": MD["lddt"], "rmsd": MD["rmsd"]})
    assert i == 0 and m["tm"] is None
    i, m = best_sample_by_tm({**MD, "tmscore_casp": {"rna": torch.tensor([float("nan")] * 4)}})
    assert i == 0 and m["tm"] is None


def test_table_columns_and_best_structure():
    logged = {}
    wandb.init(mode="disabled")
    orig_log = wandb.log
    wandb.log = lambda d, step=None: logged.update(d)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            stub = SimpleNamespace(
                step=7,
                prediction_dir=tmp,
                gt_base_dir=tmp,
                structure_format="cif",
                gt_root=lambda test_name, sample_name: tmp,
                print=lambda m: None,
            )
            i, m = best_sample_by_tm(MD)
            row = {
                "sample_name": "t1",
                "test_name": "set",
                "ema_suffix": "",
                "step": 7,
                "index": 0,
                "metrics": m,
                "best_idx": i,
                "has_structure_data": True,
                "pred_1D": None,
                "gt_1D": None,
                "pred_2D": None,
                "gt_2D": None,
                "n_templates": 2,
                "n_msas": 30,
            }
            seen = []
            orig_exists = os.path.exists
            os.path.exists = lambda p: seen.append(p) or orig_exists(p)
            try:
                AF3Trainer.log_wandb_table(stub, [row], "set")
            finally:
                os.path.exists = orig_exists
    finally:
        wandb.log = orig_log
        wandb.finish()
    ((name, table),) = logged.items()
    assert name == "set_Step_7", name
    assert "TM-score" not in table.columns and "TM (best of N)" in table.columns, table.columns
    assert "Predicted_3D (best of N by TM)" in table.columns
    vals = dict(zip(table.columns, table.data[0]))
    assert abs(vals["TM (best of N)"] - 0.72) < 1e-6 and vals["RMSD (that sample)"] == 4.5
    assert any(p.endswith("_sample_2.pdb") or p.endswith("_sample_2.cif") for p in seen), seen


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
