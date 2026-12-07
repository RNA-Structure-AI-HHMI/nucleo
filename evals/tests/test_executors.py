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

"""The two executors run the same task body (lib/lsf.exec_task) in the same run layout: tasks/<group>.jsonl and
jobs/<group>.sh from lib/lsf.write(), each element's provenance.json beside its outputs, logs/ with the census line.
CPU only: fake tasks that write a file."""

import json
import sys
from pathlib import Path

import pytest

from evals.lib import integrity, local, lsf
from evals.lib.card import load
from evals.lib.context import Ctx
from evals.lib.protocol import Protocol
from evals.lib.util import EVALS


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setenv("NUCLEO_EVALS_ROOT", str(tmp_path))
    return Ctx("structure_external", load(EVALS / "cards/nucleo_post_casp.yaml"), Protocol(), "local")


def fake_tasks(ctx, n=3, fail=None):
    out = []
    for i in range(n):
        d = ctx.run_dir / "fake" / f"t{i}"
        code = f"import pathlib; pathlib.Path({str(d / 'done.txt')!r}).write_text('{i}')"
        if i == fail:
            code = "raise SystemExit(4)"
        out.append(lsf.Task(f"fake_{i}", "fake", [sys.executable, "-c", code], str(d), gpu=False))
    return out


def test_local_runs_every_task_in_order(ctx):
    ctx.start()
    written = lsf.write(ctx, lsf.groups(fake_tasks(ctx), ctx))
    assert local.run(ctx, written, echo=False) == {}
    for i in range(3):
        d = ctx.run_dir / "fake" / f"t{i}"
        assert (d / "done.txt").read_text() == str(i)
        prov = json.loads((d / "provenance.json").read_text())
        assert prov["exit_code"] == 0 and prov["task"]["id"] == f"fake_{i}" and "head" in prov["code"]
    assert lsf.element_status(ctx.run_dir / "tasks" / "fake.jsonl") == {}
    logs = sorted(ctx.log_dir.glob("*.local.*.out"))
    assert len(logs) == 3 and all(lsf.GPU_LINE.match(l.read_text().splitlines()[0]) for l in logs)
    census, problems = integrity.gpu_census(ctx.log_dir, {f"fake_{i}": "external" for i in range(3)})
    assert not problems and sum(census.values()) == 3


def test_failure_recorded_and_rerun_once(ctx):
    ctx.start()
    written = lsf.write(ctx, lsf.groups(fake_tasks(ctx, fail=1), ctx))
    assert local.run(ctx, written, echo=False) == {"fake": {2: 4}}
    bad = lsf.element_status(ctx.run_dir / "tasks" / "fake.jsonl")
    assert list(bad) == [2]
    sub, void = lsf.plan_rerun(ctx, {"fake": bad})
    assert sub == {"fake": [2]} and not void
    lsf.record_rerun(ctx, "fake", [2], "local")
    sub, void = lsf.plan_rerun(ctx, {"fake": bad})
    assert not sub and list(void["fake"]) == [2]


def test_same_layout_as_lsf(ctx, tmp_path, monkeypatch):
    monkeypatch.setenv("NUCLEO_CPU_QUEUE", "cpuq")
    monkeypatch.setenv("NUCLEO_LSF_PROJECT", "proj")
    ctx.start()
    gs = lsf.groups(fake_tasks(ctx), ctx)
    ((g, tf, js),) = lsf.write(ctx, gs)
    lctx = Ctx(ctx.eval_name, ctx.card, ctx.protocol, "lsf")
    ((g2, tf2, js2),) = lsf.write(lctx, lsf.groups(fake_tasks(lctx), lctx))
    assert (tf, js) == (tf2, js2) and tf.read_text() == tf2.read_text()
    script = js.read_text()
    assert "python -m evals.lib.lsf exec" in script and '"$LSB_JOBINDEX"' in script
    argv = lsf.bsub_argv(lctx, g2, js2)
    assert argv[:5] == ["bsub", "-P", "proj", "-q", "cpuq"] and "-J" in argv and argv[-1] == str(js2)
    monkeypatch.delenv("NUCLEO_CPU_QUEUE")
    (g3,) = lsf.groups(fake_tasks(lctx), lctx)
    with pytest.raises(SystemExit, match="NUCLEO_CPU_QUEUE"):
        lsf.bsub_argv(lctx, g3, js2)


def test_gpu_census_lsf_and_local(tmp_path):
    (tmp_path / "a.out").write_text("[evals] task=t1 gpu=NVIDIA A100-SXM4-80GB queue=gpuq host=h1\n")
    (tmp_path / "b.out").write_text("[evals] task=t2 gpu=NVIDIA H200 queue= host=h2\n")
    parts = {"t1": "external", "t2": "external"}
    _, p = integrity.gpu_census(tmp_path, parts, {"external": "NVIDIA A100-SXM4-80GB"})
    assert len(p) == 1 and "t2" in p[0]
    _, p = integrity.gpu_census(tmp_path, parts, None)
    assert len(p) == 1 and "one GPU type" in p[0]
    _, p = integrity.gpu_census(tmp_path, {"t3": "external"}, None)
    assert p == ["task t3: no job log"]


def test_job_env_keeps_only_the_allowlist(monkeypatch):
    monkeypatch.setenv("TRIANGLE_ATTENTION", "torch")
    monkeypatch.setenv("NUCLEO_DATA_ROOT", "/data")
    env = lsf.job_env(Protocol(), {"X_TASK": "1"})
    assert "TRIANGLE_ATTENTION" not in env and env["NUCLEO_DATA_ROOT"] == "/data" and env["X_TASK"] == "1"
    assert env["NUCLEO_IGNORE_DOTENV"] == "1"


def test_job_env_triton_cache_per_task(monkeypatch):
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.setenv("TMPDIR", "/node_tmp")
    assert lsf.job_env(Protocol())["TRITON_CACHE_DIR"].startswith("/node_tmp/nucleo_triton_")
    monkeypatch.setenv("TRITON_CACHE_DIR", "/mine")
    assert lsf.job_env(Protocol())["TRITON_CACHE_DIR"] == "/mine"


def test_runners_skip_dotenv_under_the_harness():
    for f in ("runner/inference_rna.py", "runner/train_rna.py"):
        lines = (EVALS.parent / f).read_text().splitlines()
        i = lines.index('    dotenv.load_dotenv(".env")')
        assert lines[i - 1].startswith('if not os.environ.get("NUCLEO_IGNORE_DOTENV"):'), f


def test_attempt_dir_per_attempt(ctx):
    ctx.start()
    root = ctx.run_dir / "fake_attempts"
    code = "import os, pathlib; pathlib.Path(os.environ['OUT'], 'x.txt').write_text('1')"
    t = lsf.Task(
        "fake_0",
        "fake",
        [sys.executable, "-c", code],
        str(root / "_task"),
        gpu=False,
        env={"OUT": "{attempt_dir}"},
        attempts=str(root),
    )
    written = lsf.write(ctx, lsf.groups([t], ctx))
    assert local.run(ctx, written, echo=False) == {}
    assert local.run(ctx, written, echo=False) == {}
    assert sorted(p.name for p in root.glob("attempt_*/x.txt")) == ["x.txt", "x.txt"]
    prov = json.loads((root / "_task" / "provenance.json").read_text())
    assert prov["attempt_dir"].endswith("attempt_2") and prov["env"]["OUT"].endswith("attempt_2")


def test_refusal_before_the_task_ran(ctx, tmp_path):
    ctx.start()
    t = fake_tasks(ctx, n=1)[0]
    ((g, tf, _),) = lsf.write(ctx, lsf.groups([t], ctx))
    rc = lsf.exec_task(tf, 1, tmp_path / "no_card.yaml", ctx.protocol.path, stream=open(tmp_path / "log", "w"))
    prov = json.loads((Path(t.out_dir) / "provenance.json").read_text())
    assert rc == 3 and prov["refused"].startswith("before the task ran") and prov["exit_code"] == 3


def test_index_lists():
    assert lsf.index_spec([7, 1, 2, 3, 9, 10]) == "1-3,7,9-10"
    chunks = lsf.index_chunks(list(range(1, 200, 2)), max_ranges=40)
    assert all(len(lsf.index_spec(c).split(",")) <= 40 for c in chunks) and sum(map(len, chunks)) == 100
