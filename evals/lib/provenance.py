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

"""Provenance of a run and of each of its tasks.

git_state() records the code a run used: `git rev-parse HEAD`, whether tracked files differ from it (`dirty`) and
the sha256 of `git diff HEAD`. A tree without git metadata (a release tarball or `git archive`) records the revision
named by $NUCLEO_CODE_REV or by the first line of `<repo>/.nucleo_rev` (dirty unknown), else "unknown". Each task
writes provenance.json beside its outputs (collect(): the code, the card, the weights' sha256, argv, GPU, host, LSF
job, conda env, the protocol's sha256); aggregate packs a run's records into <run_dir>/provenance.tar.gz (archive()).
"""

import datetime
import os
import platform
import re
import socket
import subprocess
from importlib import metadata
from pathlib import Path

from evals.lib.util import sha256_file, sha256_text

SECRET = re.compile(r"TOKEN|SECRET|PASSW|KEY|CREDENTIAL|AUTH", re.I)
UNKNOWN = "unknown"


def _git(repo, *args):
    try:
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    except OSError:
        return None
    return r.stdout if r.returncode == 0 else None


def code_rev(repo):
    """The revision of a tree without git metadata: $NUCLEO_CODE_REV, else line 1 of <repo>/.nucleo_rev, else None."""
    rev = os.environ.get("NUCLEO_CODE_REV", "").strip()
    if not rev:
        try:
            rev = Path(repo, ".nucleo_rev").read_text().splitlines()[0].strip()
        except (OSError, IndexError):
            rev = ""
    return rev or None


def git_state(repo):
    """{head, dirty, diff_sha256}; without git metadata, head from code_rev() (else "unknown") and dirty None."""
    head = _git(repo, "rev-parse", "HEAD")
    if head is None:
        return {"head": code_rev(repo) or UNKNOWN, "dirty": None, "diff_sha256": None}
    diff = _git(repo, "diff", "HEAD") or ""
    return {"head": head.strip(), "dirty": bool(diff), "diff_sha256": sha256_text(diff)}


def redact(env):
    """The environment as recorded: names and values, with values of secret-looking names withheld."""
    return {k: "<redacted>" if SECRET.search(k) else v for k, v in sorted(env.items())}


def gpu_name():
    """The name of the GPU a task runs on: the first device of CUDA_VISIBLE_DEVICES (an index or a UUID), else the
    first GPU nvidia-smi lists."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    rows = (
        [[c.strip() for c in line.split(",", 2)] for line in r.stdout.strip().splitlines()] if r.returncode == 0 else []
    )
    rows = [x for x in rows if len(x) == 3]
    if not rows:
        return None
    want = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")[0].strip()
    return next((name for idx, uuid, name in rows if want and want in (idx, uuid)), rows[0][2])


def conda_env():
    """The active conda environment: name, prefix, Python version and a sha256 over its installed packages."""
    dists = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    return {
        "name": os.environ.get("CONDA_DEFAULT_ENV"),
        "prefix": os.environ.get("CONDA_PREFIX"),
        "python": platform.python_version(),
        "packages_sha256": sha256_text("\n".join(dists)),
        "n_packages": len(dists),
    }


def lsf_job():
    return {k: os.environ.get(k) for k in ("LSB_JOBID", "LSB_JOBINDEX", "LSB_QUEUE", "LSB_JOBNAME")}


def weights_of(card):
    """[(path, declared sha256)] of the files a card's GPU task loads."""
    if card.kind == "fleet":
        return [(str(Path(m["weights"]["path"])), m["weights"]["sha256"]) for m in card.raw["members"].values()]
    return [(str(card.weights), card.sha256)]


def collect(repo, card, protocol, argv, weights_sha=True):
    """The provenance record of a task about to run `argv` for `card` under `protocol`."""
    from evals.lib.util import repo_path

    weights = [
        {"path": p, "declared_sha256": s, "sha256": sha256_file(repo_path(p)) if weights_sha else None}
        for p, s in weights_of(card)
    ]
    return {
        "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "code": git_state(repo),
        "card": {"id": card.id, "path": str(card.path), "sha256": sha256_file(card.path)},
        "weights": weights,
        "argv": list(argv),
        "gpu": gpu_name(),
        "host": socket.gethostname(),
        "lsf": lsf_job(),
        "conda": conda_env(),
        "protocol": {"path": str(protocol.path), "sha256": protocol.sha256, "version": protocol.version},
    }


def archive(records, dst):
    """Pack {name: path of a task's provenance.json} into dst (gzip'd tar, members provenance/<name>.json), byte-
    reproducible: members sorted, mtime / uid / gid / names zeroed, gzip header without a timestamp."""
    import gzip
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in sorted(records):
            data = Path(records[name]).read_bytes()
            info = tarfile.TarInfo(f"provenance/{name}.json")
            info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = (
                len(data),
                0,
                0o644,
                0,
                0,
                "",
                "",
            )
            tar.addfile(info, io.BytesIO(data))
    with open(dst, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
        gz.write(buf.getvalue())
    return len(records)
