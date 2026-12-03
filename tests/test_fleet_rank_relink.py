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

"""runner/rank_predictions.py fleet_rank_and_symlink (Phase 6 N12), CPU only: a re-rank into an existing
fleet_top_N folder leaves no link of the earlier run (here five members, then a re-rank of two)."""

import csv
import json
from pathlib import Path

from runner.rank_predictions import fleet_rank_and_symlink


def _member(out, cid, plddt):
    d = out / cid / "T1" / "seed_101" / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    (d / "T1_seed_101_sample_0.cif").write_text("data_x\n")
    (d / "T1_seed_101_summary_confidence_sample_0.json").write_text(json.dumps({"plddt": plddt}))


def test_rerank_clears_old_links(tmp_path):
    ids = [f"m{i}" for i in range(5)]
    for i, cid in enumerate(ids):
        _member(tmp_path, cid, 50 + i)
    m = fleet_rank_and_symlink(output_dir=tmp_path, sample_name="T1", ckpt_ids=ids, top_n=5, rank_by="plddt",
                               max_per_ckpt=1)
    top = Path(m).parent
    assert len(list(top.glob("rank_*"))) == 10  # cif + summary per rank
    m = fleet_rank_and_symlink(output_dir=tmp_path, sample_name="T1", ckpt_ids=ids[:2], top_n=5, rank_by="plddt",
                               max_per_ckpt=1)
    links = sorted(p.name for p in top.glob("rank_*"))
    assert links == ["rank_01_cif.cif", "rank_01_summary.json", "rank_02_cif.cif", "rank_02_summary.json"]
    rows = list(csv.DictReader(open(m), delimiter="\t"))
    assert [r["ckpt_id"] for r in rows] == ["m1", "m0"]
    assert (top / "rank_01_cif.cif").resolve() == Path(rows[0]["cif"]).resolve()
