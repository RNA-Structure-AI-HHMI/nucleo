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

"""evals/lib/targets.py, the targets adapter: the public tables, the private reference manifest, and the hash checks
(three cases: no private folder, a complete one, a mismatched hash)."""

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from evals.lib import targets as T
from evals.lib.protocol import Protocol

P = Protocol()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def no_private(monkeypatch):
    monkeypatch.delenv(T.PRIVATE, raising=False)


def test_tables(no_private):
    i = T.read("structure_internal", P.eval("structure_internal")["targets_sha256"])
    e = T.read("structure_external", P.eval("structure_external")["targets_sha256"])
    assert (len(i), len(e)) == (33, 27)
    assert set(i.part) == {"internal"} and set(e.part) == {"external"}
    assert (i.reference != "").sum() == 5 and (e.reference != "").sum() == 27
    assert dict(zip(e.target[e.deposit != ""], e.deposit[e.deposit != ""])) == {
        "9g4qmono": "9g4q",
        "9hrdmono": "9hrd",
        "9m6cmono": "9m6c",
        "9m6dmono": "9m6d",
    }
    assert (i.reference_sha256.str.len() == 64).all() and (e.reference_sha256.str.len() == 64).all()


def test_sha_pin_refuses_another_table(no_private):
    with pytest.raises(SystemExit):
        T.read("structure_internal", "0" * 64)


def test_without_private_folder(no_private):
    r = T.references("structure_internal")
    have = sorted(t for t, (p, _) in r.items() if p is not None)
    assert have == ["mol11bamhidimer", "mol13", "mol14", "mol9", "tc19z"]
    assert {why for t, (p, why) in r.items() if p is None} == {T.NOT_AVAILABLE}
    assert len(T.available("structure_external")) == 27


def _private(tmp_path, tt, mutate=None):
    rows = []
    for r in tt[tt.reference == ""].itertuples():
        f = tmp_path / f"{r.target}.pdb"
        f.write_text(f"REMARK {r.target}\n")
        rows.append((r.target, f.name, sha(f)))
    if mutate:
        mutate(rows)
    pd.DataFrame(rows, columns=["target", "file", "sha256"]).to_csv(tmp_path / "references.tsv", sep="\t", index=False)
    return rows


def test_complete_private_folder(tmp_path, monkeypatch):
    tt = T.read("structure_internal")
    rows = _private(tmp_path, tt)
    fake = tt.copy()
    fake.loc[fake.reference == "", "reference_sha256"] = [s for _, _, s in rows]
    monkeypatch.setattr(T, "read", lambda name, sha256=None: fake)
    monkeypatch.setenv(T.PRIVATE, str(tmp_path))
    r = T.references("structure_internal")
    assert all(p is not None for p, _ in r.values()) and len(r) == 33


def test_mismatched_hash_refused(tmp_path, monkeypatch):
    tt = T.read("structure_internal")
    _private(tmp_path, tt)  # the private files do not have the table's hashes
    monkeypatch.setenv(T.PRIVATE, str(tmp_path))
    with pytest.raises(SystemExit, match="integrity"):
        T.references("structure_internal")


def test_changed_shipped_reference_refused(tmp_path, monkeypatch, no_private):
    tt = T.read("structure_external")
    bad = tt.copy()
    f = tmp_path / "x.pdb"
    f.write_text("changed\n")
    bad.loc[0, "reference"] = str(f)
    monkeypatch.setattr(T, "read", lambda name, sha256=None: bad)
    with pytest.raises(SystemExit, match="differs"):
        T.references("structure_external")
