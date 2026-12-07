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

"""Tasks, the LSF executor and the task body both executors share.

A run's tasks are grouped into arrays (one per eval part, or a CPU stage); write() puts each group's tasks.jsonl and
job script under the run dir. Under LSF each array element runs `python -m evals.lib.lsf exec <tasks.jsonl>
$LSB_JOBINDEX <card> <protocol>` from the repository root; the local executor (evals/lib/local.py) calls the same
exec_task() for each element in order. exec_task() records provenance, prints one `[evals] task=... gpu=... queue=...
host=...` line (the GPU census reads it), re-checks the task's input sha256s and the weights, then runs the task's argv
with job_env()'s environment. A task with `attempts` set runs each attempt in a new folder, <attempts>/attempt_<n>
(`{attempt_dir}` in its env values names it), so a retry never overwrites an earlier attempt's outputs. Nothing goes through `bsub -env` (commas split it) or `eval`, and a job script is never
rewritten once written (LSF reads it at exec time). The failure policy's rerun (element_status, plan_rerun,
record_rerun) resubmits failed elements once with the same job script and an index list.
"""

import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from evals.lib.util import REPO, sha256_file

GPU_LINE = re.compile(r"^\[evals\] task=(\S+) gpu=(.*) queue=(\S*) host=(\S*)$")
# the parts of the submitting environment a task keeps: shell, locale, LSF, CUDA device and module paths, conda /
# mamba, and the data, run and tool roots. Nothing that steers the model passes through from the shell.
KEEP = {
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "HOSTNAME",
    "LANG",
    "LANGUAGE",
    "TERM",
    "TZ",
    "TMPDIR",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_HOME",
    "LD_LIBRARY_PATH",
    "MANPATH",
    "LOADEDMODULES",
    "_LMFILES_",
    "MODULEPATH",
    "MODULESHOME",
    "TRITON_PTXAS_PATH",
    "TRITON_CACHE_DIR",
    "NUCLEO_DATA_ROOT",
    "NUCLEO_PDB_MMCIF_DIR",
    "NUCLEO_GT_ROOT",
    "NUCLEO_EVAL_GT_ROOT",
    "NUCLEO_EVALS_ROOT",
    "NUCLEO_INTERNAL_EVAL_DIR",
    "NUCLEO_KERNEL_CACHE",
    "NUCLEO_USALIGN",
    "NUCLEO_OST",
    "DSSR_BIN",
}
KEEP_PREFIX = ("LC_", "LSF_", "LSB_", "CONDA_", "MAMBA_", "_CE_")


@dataclass
class Task:
    """One task of a run: a command, the array it belongs to and its output folder."""
    id: str  # unique within the run, e.g. internal_s101
    group: str  # the array it belongs to: a protocol part name, or a CPU stage (preflight, score)
    cmd: list  # argv, run from the repository root
    out_dir: str  # the task's output dir; provenance.json is written there
    gpu: bool = True
    env: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)  # {path: sha256}, re-checked before the task runs
    attempts: str = ""  # a folder: each attempt runs in a new attempt_<n> under it ({attempt_dir} in env values)


@dataclass
class Group:
    name: str
    queue: str
    slots: int
    walltime: str
    gpu: bool
    tasks: list
    limit: int = None


def groups(tasks, ctx):
    """Tasks grouped into arrays: GPU tasks by part (the run's LSF queue for the part; slots and walltime from the
    protocol's executors.lsf.parts; a fleet task the part's fleet_walltime), CPU tasks by group."""
    ex = ctx.protocol.executor("lsf")
    out = {}
    for t in tasks:
        if t.group not in out:
            if t.gpu:
                part = t.group
                p = ex["parts"][part]
                wall = p.get("fleet_walltime", p["walltime"]) if ctx.card.kind == "fleet" else p["walltime"]
                out[t.group] = Group(
                    t.group, ctx.queue(part), p.get("slots", 8), wall, True, [], p.get("max_concurrent")
                )
            else:
                cpu = ex.get("cpu_queue") if ctx.executor == "lsf" else None
                out[t.group] = Group(t.group, cpu, ex.get("cpu_slots", 1), ex.get("cpu_walltime", "3:00"), False, [])
        if out[t.group].gpu != t.gpu:
            raise ValueError(f"group {t.group} mixes GPU and CPU tasks")
        out[t.group].tasks.append(t)
    return list(out.values())


def job_name(ctx, group):
    return f"ev_{ctx.eval_name}_{ctx.card.id}_{group}"


def job_script(ctx, tasks_file):
    """The job runs in the environment it was submitted from (bsub copies it): activate the nucleo env first."""
    return "\n".join(
        [
            "#!/bin/bash",
            f"# evals job script (evals/lib/lsf.py): {ctx.eval_name} / {ctx.card.id}. Never edit while its jobs are pending.",
            f"cd {REPO}",
            f"export PYTHONPATH={REPO}",
            f'exec python -m evals.lib.lsf exec {tasks_file} "$LSB_JOBINDEX" {ctx.card.path} {ctx.protocol.path}',
            "",
        ]
    )


def index_spec(indices):
    """An LSF array index list with consecutive runs collapsed (1,2,3,7 -> 1-3,7): a long comma list makes the
    job name too long for LSF ("Bad job name")."""
    idx, out = sorted(set(int(i) for i in indices)), []
    for i in idx:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return ",".join(f"{a}-{b}" if b > a else str(a) for a, b in out)


def index_chunks(indices, max_ranges=40):
    """indices split so each chunk's index_spec has at most max_ranges entries (one bsub per chunk)."""
    idx, chunks, cur = sorted(set(int(i) for i in indices)), [], []
    for i in idx:
        if cur and len(index_spec(cur + [i]).split(",")) > max_ranges:
            chunks.append(cur)
            cur = []
        cur.append(i)
    return chunks + ([cur] if cur else [])


def bsub_argv(ctx, g, script, depend=None, indices=None):
    """indices: resubmit only these array elements (1-based; the rerun stage), same job script, no dependency."""
    if g.gpu:
        ctx.protocol.check_queue(g.queue, f"array {g.name}")
    elif not g.queue or "$" in str(g.queue):
        raise SystemExit(f"array {g.name}: no CPU queue (set NUCLEO_CPU_QUEUE)")
    project = ctx.protocol.executor("lsf").get("project") or ""
    name = job_name(ctx, g.name)
    span = index_spec(indices) if indices else f"1-{len(g.tasks)}"
    return (
        [
            "bsub",
            *(["-P", project] if project and "$" not in project else []),
            "-q",
            g.queue,
            "-J",
            f"{name}[{span}]" + (f"%{g.limit}" if g.limit else ""),
            "-n",
            str(g.slots),
            "-W",
            g.walltime,
        ]
        + (["-gpu", "num=1"] if g.gpu else [])
        + ["-o", f"{ctx.log_dir}/{name}.%J.%I.out"]
        + (["-w", depend] if depend else [])
        + ["bash", str(script)]
    )


def write(ctx, gs):
    """Write each group's tasks.jsonl and job script under the run dir; return [(group, tasks file, job script)]."""
    out = []
    for g in gs:
        tf, js = ctx.run_dir / "tasks" / f"{g.name}.jsonl", ctx.run_dir / "jobs" / f"{g.name}.sh"
        text = {tf: "".join(json.dumps(asdict(t)) + "\n" for t in g.tasks), js: job_script(ctx, tf)}
        for f, body in text.items():
            if f.exists() and f.read_text() != body:
                raise SystemExit(f"{f} exists with other content: never rewrite a submitted job's files")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(body)
        out.append((g, tf, js))
    return out


def submit(argv):
    r = subprocess.run(argv, capture_output=True, text=True)
    m = re.search(r"Job <(\d+)>", r.stdout)
    if r.returncode or not m:
        raise SystemExit(f"bsub failed: {r.stdout}{r.stderr}")
    return m.group(1)


def read_tasks(tasks_file):
    return [Task(**json.loads(x)) for x in Path(tasks_file).read_text().splitlines()]


def element_status(tasks_file):
    """{1-based index: why it failed} of one array's elements: no provenance.json, a refusal or a non-zero exit."""
    bad = {}
    for i, t in enumerate(read_tasks(tasks_file), 1):
        p = Path(t.out_dir) / "provenance.json"
        pr = json.loads(p.read_text()) if p.exists() else None
        if pr is None:
            bad[i] = "no provenance.json (never ran, or died before its record)"
        elif pr.get("refused"):
            bad[i] = f"refused: {pr['refused'][:200]}"
        elif pr.get("exit_code") != 0:
            bad[i] = f"exit {pr.get('exit_code')}"
    return bad


def reruns_path(ctx):
    return ctx.run_dir / "reruns.json"


def reruns(ctx):
    """{group: {index (str): attempts}} of the run's resubmissions (the failure policy allows one per element)."""
    p = reruns_path(ctx)
    return json.loads(p.read_text()) if p.exists() else {}


def plan_rerun(ctx, failed):
    """failed: {group: {index: why}}. (to_submit {group: [indices]}, void {group: {index: why}}): an element that was
    already resubmitted once and failed again voids the run (refuse, rerun, refuse)."""
    done, sub, void = reruns(ctx), {}, {}
    for g, items in failed.items():
        for i, why in sorted(items.items()):
            if done.get(g, {}).get(str(i), 0) >= 1:
                void.setdefault(g, {})[i] = why
            else:
                sub.setdefault(g, []).append(i)
    return sub, void


def record_rerun(ctx, group, indices, job):
    r = reruns(ctx)
    g = r.setdefault(group, {})
    for i in indices:
        g[str(i)] = g.get(str(i), 0) + 1
    r.setdefault("_jobs", []).append({"group": group, "indices": list(indices), "job": job})
    reruns_path(ctx).write_text(json.dumps(r, indent=1) + "\n")


def job_env(protocol, extra=None):
    """Environment of a task: the allowlisted part of this process's environment (KEEP / KEEP_PREFIX), then the
    harness's own settings and `extra` (the task's env), in that order. Everything else is dropped."""
    env = {k: v for k, v in os.environ.items() if k in KEEP or k.startswith(KEEP_PREFIX)}
    # NUCLEO_IGNORE_DOTENV: the runners skip the checkout's .env, so it cannot reach a task past the allowlist
    env.update({"PYTHONPATH": str(REPO), "NUCLEO_ROOT_DIR": str(REPO), "NUCLEO_IGNORE_DOTENV": "1", **(extra or {})})
    # Triton's compile cache defaults to ~/.triton, shared by every element on a network home: concurrent elements
    # then fail on "Stale file handle". Each task process gets its own node-local cache unless one is set.
    env.setdefault(
        "TRITON_CACHE_DIR", os.path.join(os.environ.get("TMPDIR") or "/tmp", f"nucleo_triton_{os.getpid()}")
    )
    return env


ATTEMPT = re.compile(r"^attempt_(\d+)$")


def attempt_dirs(root):
    """The attempt folders under a task's `attempts` root, oldest first."""
    root = Path(root)
    found = [(int(m.group(1)), d) for d in root.iterdir() if (m := ATTEMPT.match(d.name))] if root.is_dir() else []
    return [d for _, d in sorted(found)]


def new_attempt(root):
    """A new, empty attempt folder under root: attempt_<n>, n one more than the last."""
    old = attempt_dirs(root)
    n = int(ATTEMPT.match(old[-1].name).group(1)) + 1 if old else 1
    d = Path(root) / f"attempt_{n}"
    d.mkdir(parents=True)
    return d


def exec_task(tasks_file, index, card_path, protocol_path, stream=None):
    """The body of one array element, under either executor (see the module docstring). Returns the exit code."""
    import datetime
    import socket

    from evals.lib import provenance
    from evals.lib.card import load
    from evals.lib.protocol import Protocol

    out_stream = stream or sys.stdout
    task = read_tasks(tasks_file)[int(index) - 1]
    out = Path(task.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prov = {"task": asdict(task), "gpu": None, "host": socket.gethostname()}
    rc, env = 3, None
    try:
        card, protocol = load(card_path), Protocol(protocol_path)
        env = job_env(protocol, task.env)
        prov.update(provenance.collect(REPO, card, protocol, task.cmd, weights_sha=task.gpu), task=asdict(task))
        if task.attempts:
            adir = new_attempt(task.attempts)
            prov["attempt_dir"] = str(adir)
            env = {k: v.replace("{attempt_dir}", str(adir)) for k, v in env.items()}
        prov["env"] = provenance.redact(env)
    except Exception as e:  # noqa: BLE001 - recorded as a refusal; the rerun stage handles it
        prov["refused"] = f"before the task ran: {type(e).__name__}: {e}"
    print(
        f"[evals] task={task.id} gpu={prov['gpu']} queue={os.environ.get('LSB_QUEUE', '')} " f"host={prov['host']}",
        file=out_stream,
        flush=True,
    )
    try:
        if prov.get("refused"):
            raise SystemExit(prov["refused"])
        bad = [p for p, sha in task.inputs.items() if not Path(p).is_file() or sha256_file(p) != sha]
        if bad:
            raise SystemExit(f"{len(bad)} inputs changed since submit (sha256), e.g. {bad[:3]}")
        if task.gpu:
            wrong = [w["path"] for w in prov["weights"] if w["sha256"] != w["declared_sha256"]]
            if wrong:
                raise SystemExit(f"weights differ from the card's sha256: {wrong}")
        (out / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
        print("[evals] run: " + shlex.join(task.cmd), file=out_stream, flush=True)
        rc = subprocess.run(
            task.cmd, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT if stream else None
        ).returncode
    except SystemExit as e:
        prov["refused"] = str(e)
        print(f"[evals] REFUSED: {e}", file=out_stream, flush=True)
    prov.update(exit_code=rc, end=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    (out / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    print(f"[evals] exit {rc}", file=out_stream, flush=True)
    return rc


if __name__ == "__main__":
    if sys.argv[1] != "exec":
        raise SystemExit("usage: python -m evals.lib.lsf exec <tasks.jsonl> <index> <card.yaml> <protocol.yaml>")
    sys.exit(exec_task(*sys.argv[2:6]))
