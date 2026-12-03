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

"""The eval targets: evals/<eval>/targets.tsv, one public table per structure eval.

Columns: target, deposit, reference, reference_sha256.
  target            the eval's target id (lower case; the loader's sample name)
  deposit           the PDB deposit of a target predicted as one copy of a two-copy deposit (9g4qmono -> 9g4q); blank
                    elsewhere
  reference         a repository path for the references that ship; blank for the internal targets whose references
                    are not released
  reference_sha256  sha256 of every target's reference, shipped or not

A blank reference resolves through a private manifest, $NUCLEO_INTERNAL_EVAL_DIR/references.tsv (target, file,
sha256; `file` relative to that folder or absolute). Every resolved reference must match reference_sha256: a missing
or mismatched reference stops a run that needs it, and the check is never turned off.

`part` (internal | external) comes from the eval folder, so (part, target) keys stay unique across the two evals.
"""

import os
from pathlib import Path

import pandas as pd

from evals.lib.util import EVALS, repo_path, sha256_file

COLUMNS = ["target", "deposit", "reference", "reference_sha256"]
PART = {"structure_internal": "internal", "structure_external": "external"}
PRIVATE = "NUCLEO_INTERNAL_EVAL_DIR"
NOT_AVAILABLE = "reference not available"


def path(eval_name):
    return EVALS / eval_name / "targets.tsv"


def read(eval_name, sha256=None):
    """The eval's targets table with `part`; with sha256, refused unless the file matches."""
    p = path(eval_name)
    if sha256 is not None and sha256_file(p) != sha256:
        raise SystemExit(f"{p} differs from the protocol's targets_sha256")
    tt = pd.read_csv(p, sep="\t", keep_default_na=False, dtype=str)
    if list(tt.columns) != COLUMNS:
        raise SystemExit(f"{p}: columns {list(tt.columns)}, want {COLUMNS}")
    if tt.target.duplicated().any():
        raise SystemExit(f"{p}: duplicate targets {sorted(tt.target[tt.target.duplicated()])}")
    return tt.assign(part=PART[eval_name])


def private_manifest():
    """{target: (file, sha256)} of $NUCLEO_INTERNAL_EVAL_DIR/references.tsv, or {} when the variable is unset."""
    root = os.environ.get(PRIVATE)
    if not root:
        return {}
    p = Path(root) / "references.tsv"
    if not p.exists():
        raise SystemExit(f"{PRIVATE}={root} holds no references.tsv")
    m = pd.read_csv(p, sep="\t", keep_default_na=False, dtype=str)
    if list(m.columns) != ["target", "file", "sha256"]:
        raise SystemExit(f"{p}: columns {list(m.columns)}, want ['target', 'file', 'sha256']")
    return {
        r.target: (Path(r.file) if Path(r.file).is_absolute() else Path(root) / r.file, r.sha256)
        for r in m.itertuples()
    }


def references(eval_name, sha256=None):
    """{target: (path or None, why)}: each target's reference file after the hash check, or None and the reason it is
    not available. A shipped reference that is missing or changed, or a private one whose file or sha256 disagrees
    with the table, stops here (SystemExit): those are integrity failures, never a missing reference."""
    tt, priv, out, bad = read(eval_name, sha256), private_manifest(), {}, []
    for r in tt.itertuples():
        if r.reference:
            p = repo_path(r.reference)
            if not p.is_file():
                bad.append(f"{r.target}: {r.reference} missing")
            elif sha256_file(p) != r.reference_sha256:
                bad.append(f"{r.target}: {r.reference} differs from targets.tsv's sha256")
            out[r.target] = (p, "")
        elif r.target in priv:
            p, s = priv[r.target]
            if s != r.reference_sha256:
                bad.append(
                    f"{r.target}: {PRIVATE}/references.tsv sha256 {s[:12]} != targets.tsv {r.reference_sha256[:12]}"
                )
            elif not p.is_file():
                bad.append(f"{r.target}: {p} missing")
            elif sha256_file(p) != r.reference_sha256:
                bad.append(f"{r.target}: {p} differs from targets.tsv's sha256")
            out[r.target] = (p, "")
        else:
            out[r.target] = (None, NOT_AVAILABLE)
    if bad:
        raise SystemExit(f"{eval_name}: {len(bad)} references fail their integrity check:\n  " + "\n  ".join(bad))
    return out


def available(eval_name, sha256=None):
    """The targets whose reference resolves."""
    return sorted(t for t, (p, _) in references(eval_name, sha256).items() if p is not None)
