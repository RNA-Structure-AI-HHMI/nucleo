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

"""The CPU tier imports on a host without a GPU: every module of nucleo.config, nucleo.data, evals (its tests
excluded) and scripts/ loads in a fresh subprocess with CUDA_VISIBLE_DEVICES="" and no NUCLEO_* variable set. The
GPU modules (nucleo.model.tri_attention and the model code that needs a device) import only in gpu tests."""

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOTS = ("nucleo/config", "nucleo/data", "evals", "scripts")
EXCLUDE = ("evals/tests/",)

CHILD = r"""
import importlib, importlib.util, json, sys
from pathlib import Path
repo = Path(sys.argv[1])
sys.path.insert(0, str(repo))
fails = {}
for rel in json.loads(sys.stdin.read()):
    try:
        if rel.startswith("scripts/"):   # a script, loaded as `python <script>` would see it: its folder first on sys.path
            path = repo / rel
            sys.path.insert(0, str(path.parent))
            spec = importlib.util.spec_from_file_location("cpu_import_" + rel[:-3].replace("/", "_"), path)
            mod = sys.modules[spec.name] = importlib.util.module_from_spec(spec)   # as __main__ is registered
            spec.loader.exec_module(mod)
        else:
            name = rel[:-3].replace("/", ".")
            importlib.import_module(name[: -len(".__init__")] if name.endswith(".__init__") else name)
    except BaseException as e:  # every failure kind is a result here
        fails[rel] = (type(e).__name__ + ": " + str(e).splitlines()[0][:200]) if str(e) else type(e).__name__
print("CPU_IMPORT_RESULT " + json.dumps(fails))
"""


def cpu_tier_files():
    out = []
    for root in ROOTS:
        for p in sorted((REPO / root).rglob("*.py")):
            rel = p.relative_to(REPO).as_posix()
            if not rel.startswith(EXCLUDE) and "__pycache__" not in rel:
                out.append(rel)
    return out


def test_cpu_tier_imports_without_gpu_or_site_variables():
    files = cpu_tier_files()
    assert any(f.startswith("nucleo/data/") for f in files) and any(f.startswith("scripts/") for f in files)
    env = {k: v for k, v in os.environ.items() if not k.startswith("NUCLEO_")}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(
        [sys.executable, "-c", CHILD, str(REPO)],
        input=json.dumps(files),
        env=env,
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert r.returncode == 0, r.stderr[-3000:]
    line = next(x for x in reversed(r.stdout.splitlines()) if x.startswith("CPU_IMPORT_RESULT "))
    fails = json.loads(line[len("CPU_IMPORT_RESULT ") :])
    assert not fails, f"{len(fails)} of {len(files)} CPU-tier modules fail to import on CPU:\n" + "\n".join(
        f"  {k}: {v}" for k, v in sorted(fails.items())
    )
