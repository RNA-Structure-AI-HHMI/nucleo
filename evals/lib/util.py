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

"""Paths and hashing shared by evals/lib.

REPO is the repository that holds this evals/ package and EVALS its evals/ folder. Relative paths in the protocol, a
card or a targets table resolve against REPO.
"""

import hashlib
import json
import os
import re
from pathlib import Path

EVALS = Path(__file__).resolve().parents[1]
REPO = EVALS.parent
UNSET = re.compile(r"\$\{?(\w+)")


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


def sha256_json(obj):
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":")))


def expand_vars(obj):
    """A copy of a protocol value with $VAR / ${VAR} expanded in every string. An unset variable stays as written, and
    resolve() refuses it when the path is read."""
    if isinstance(obj, dict):
        return {k: expand_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_vars(v) for v in obj]
    if isinstance(obj, str) and "$" in obj:
        return re.sub(r"(?<!:)/{2,}", "/", os.path.expandvars(obj))
    return obj


class Unset(ValueError):
    """A setting that needs an environment variable the shell does not set (the CLI prints it without a traceback)."""


def resolve(p):
    """A path string with $VARS expanded; a variable left unset is an error."""
    s = expand_vars(str(p))
    m = UNSET.search(s)
    if m:
        raise Unset(f"{p}: set {m.group(1)}")
    return s


def repo_path(p):
    """A path after resolve(): absolute as given, else relative to the repository."""
    p = Path(resolve(p))
    return p if p.is_absolute() else REPO / p
