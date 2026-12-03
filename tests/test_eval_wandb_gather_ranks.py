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

"""Eval wandb-table gather with more ranks than targets (runner/train_rna.py): AF3Trainer._evaluate on 3 gloo ranks
(CPU) with the model, loss, metrics and table logging stubbed. A rank with no target of a set still joins the table
all_gather, so every rank runs the same sequence of collectives; only rank 0 logs, and not an empty table. A rank that
skipped the gather would pair its next metric gather with the others' table gather and fail in
traverse_and_aggregate (TypeError: unhashable type: 'dict').
Run: PYTHONPATH=. python -m pytest -q tests/test_eval_wandb_gather_ranks.py   (spawns 3 processes)
"""

import json
import os
import socket
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORLD = 3
# set_a: 2 targets (rank 2 has none); set_b: 1 target without structures (no table rows on any rank); set_c: 4 targets
SETS = {"set_a": (["t1", "t2"], True), "set_b": (["u1"], False), "set_c": (["v1", "v2", "v3", "v4"], True)}

WORKER = """
import datetime, json, os, sys
import torch
from ml_collections import ConfigDict
from torch.utils.data import DistributedSampler

out, port, sets, tmp = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4]
rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
torch.distributed.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                                     timeout=datetime.timedelta(seconds=60))
import runner.train_rna as tr
from nucleo.utils.distributed import DIST_WRAPPER

calls, tables, logged = [], [], []
_gather = DIST_WRAPPER.all_gather_object
def gather(obj, group=None):
    calls.append(type(obj).__name__)
    return _gather(obj, group=group)
DIST_WRAPPER.all_gather_object = gather
tr.wandb.log = lambda d, step=None: logged.append(d)

class Loader:
    def __init__(self, names, structure):
        self.dataset, self.structure = names, structure
    def __iter__(self):
        for i in DistributedSampler(range(len(self.dataset)), num_replicas=world, rank=rank, shuffle=False):
            batch = {"sample_name": self.dataset[i]}
            yield (batch, None, {}) if self.structure else batch

MD = {"tmscore_casp": {"rna": torch.tensor([0.3, 0.7])}, "lddt": {"complex": torch.tensor([0.4, 0.6]), "rna": torch.tensor([0.4, 0.6])},
      "rmsd": {"complex": torch.tensor([9.0, 5.0])}}
t = tr.AF3Trainer.__new__(tr.AF3Trainer)
t.configs = ConfigDict({"use_wandb": True, "eval_fixed_seed": False, "save_eval_structures": True,
                        "train_confidence_only": False, "sample_diffusion": {"N_sample": 2},
                        "data": {"chemical_mapping": {"enable_1D": False, "enable_2D": False}}})
t.use_ddp, t.model, t.device, t.step, t.prediction_dir, t.structure_format = False, torch.nn.Identity(), "cpu", 3, tmp, "cif"
t.test_dls = {k: Loader(*v) for k, v in sets.items()}
t.print = lambda *a, **k: None
t.model_forward = lambda batch, mode="eval": (batch, None)
t.get_loss = lambda batch, mode="eval": (torch.tensor(1.0), {"loss": torch.tensor(float(rank))}, batch)
t.save_groundtruth_structure_once = t.save_predicted_structures = lambda *a, **k: None
t.gt_root = lambda test_name, sample_name: tmp
t.get_metrics = lambda batch, **kw: MD
t.extract_and_save_per_sample_metrics = lambda *a, **k: []
t.aggregate_metrics = lambda metrics_dict, batch: {"tm": torch.tensor(0.5)}
t.log_wandb_table = lambda data, test_name: tables.append([test_name, sorted(d["sample_name"] for d in data)])
t._evaluate()
json.dump({"calls": calls, "tables": tables, "logged": [sorted(d) for d in logged]}, open(out, "w"))
"""


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_every_rank_joins_the_table_gather(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(WORKER)
    port = str(_free_port())
    procs = []
    for r in range(WORLD):
        env = {
            **os.environ,
            "RANK": str(r),
            "WORLD_SIZE": str(WORLD),
            "LOCAL_RANK": str(r),
            "LOCAL_WORLD_SIZE": str(WORLD),
            "PYTHONPATH": REPO,
            "CUDA_VISIBLE_DEVICES": "",
            "WANDB_MODE": "disabled",
        }
        procs.append(
            subprocess.Popen(
                [sys.executable, str(script), str(tmp_path / f"r{r}.json"), port, json.dumps(SETS), str(tmp_path)],
                cwd=REPO,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
    logs = []
    for p in procs:
        try:
            logs.append(p.communicate(timeout=600)[0])
        except subprocess.TimeoutExpired:
            for q in procs:
                q.kill()
            raise
    bad = [f"rank {r} exited {p.returncode}:\n{logs[r][-1500:]}" for r, p in enumerate(procs) if p.returncode != 0]
    assert not bad, "\n".join(bad)
    res = [json.load(open(tmp_path / f"r{r}.json")) for r in range(WORLD)]
    # per set: the metric gather (a dict) then the table gather (a list), on every rank, empty or not
    assert all(x["calls"] == ["dict", "list"] * len(SETS) for x in res), [x["calls"] for x in res]
    assert res[0]["tables"] == [["set_a", ["t1", "t2"]], ["set_c", ["v1", "v2", "v3", "v4"]]]  # set_b: no empty table
    assert res[1]["tables"] == res[2]["tables"] == []
    assert [[k for k in d if k.endswith("/tm.avg")] for d in res[0]["logged"]] == [[f"{s}/tm.avg"] for s in SETS]
    assert res[1]["logged"] == res[2]["logged"] == []
