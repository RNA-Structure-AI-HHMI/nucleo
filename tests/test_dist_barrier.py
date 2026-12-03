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

"""DIST_WRAPPER.barrier(): nothing on one process; on two processes (gloo on the loopback, CPU) rank 0 waits until the
slower worker has finished its output, which runner/predict_rna.py needs before rank 0 scans the shared dump_dir.
Run: PYTHONPATH=. python -m pytest tests/test_dist_barrier.py"""

import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

WORKER = """
import os, sys, time
import torch
from nucleo.utils.distributed import DIST_WRAPPER
out = sys.argv[1]
torch.distributed.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{sys.argv[2]}", rank=DIST_WRAPPER.rank,
                                     world_size=DIST_WRAPPER.world_size)
if DIST_WRAPPER.rank == 1:
    time.sleep(3)
    open(out, "w").write("done")
DIST_WRAPPER.barrier()
if DIST_WRAPPER.rank == 0:
    assert os.path.exists(out), "rank 0 passed the barrier before rank 1 wrote its output"
"""


def test_single_process_barrier_is_a_noop():
    env = {**os.environ, "RANK": "0", "WORLD_SIZE": "1"}
    code = "from nucleo.utils.distributed import DIST_WRAPPER; DIST_WRAPPER.barrier(); print('ok')"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-500:]


def test_two_workers_rank0_waits():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "rank1.done"
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", WORKER, str(out), str(port)],
                env={**os.environ, "RANK": str(r), "WORLD_SIZE": "2", "LOCAL_RANK": "0"},
                stderr=subprocess.PIPE,
                text=True,
            )
            for r in (0, 1)
        ]
        codes = [p.wait(timeout=300) for p in procs]
        errs = [p.stderr.read()[-800:] for p in procs]
        assert codes == [0, 0], errs
