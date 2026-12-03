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

"""The local executor (`--executor local`): every task of a run, in order, on this host (its GPU for GPU tasks), in the
same run layout as the LSF executor.

The groups are those lsf.write() wrote (tasks/<group>.jsonl, jobs/<group>.sh); each element runs lsf.exec_task(), the
body an LSF array element runs, with its output in logs/<job name>.local.<index>.out, the log the GPU census reads.
A failed element does not stop the others; run() returns the failures, and the rerun stage handles them as under LSF.
"""

import sys

from evals.lib import lsf


def log_path(ctx, group, index):
    return ctx.log_dir / f"{lsf.job_name(ctx, group)}.local.{index}.out"


def run(ctx, written, indices=None, echo=True):
    """written: [(group, tasks file, job script)] from lsf.write(), run in that order. indices: {group: [1-based
    indices]} to run only those elements (the rerun stage). Returns {group: {index: exit code}} of the failed ones."""
    failed = {}
    ctx.log_dir.mkdir(parents=True, exist_ok=True)
    for g, tf, _ in written:
        want = (indices or {}).get(g.name)
        for i in range(1, len(g.tasks) + 1):
            if want is not None and i not in want:
                continue
            log = log_path(ctx, g.name, i)
            with open(log, "a") as fh:
                rc = lsf.exec_task(tf, i, ctx.card.path, ctx.protocol.path, stream=fh)
            if echo:
                print(f"[local] {g.name}[{i}] {g.tasks[i - 1].id}: exit {rc} ({log})", file=sys.stderr, flush=True)
            if rc != 0:
                failed.setdefault(g.name, {})[i] = rc
    return failed
