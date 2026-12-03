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

"""benchmark/scoring/score.py batch cache (Phase 6 S2), CPU only, with a stub scorer: an id is skipped only when one of
its rows scores the same model and reference (paths and sha256 of both); a changed reference file, a new reference
path, an error row or a row from an older scorer (no hashes) is scored again; batch exits 1 when a row it wrote is an
error. blind_eval/summarize.py pick_row uses the same check, so a stale score is never reported."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmark"))
from scoring import score as S  # noqa: E402


class _Rec:
    def __init__(self, tm):
        self.tm = tm

    def to_row(self):
        return {"tm": self.tm}


def _setup(tmp_path, monkeypatch, fail=False):
    calls = []

    def fake(model, reference, **kw):
        calls.append((model, reference))
        if fail:
            raise RuntimeError("no OST")
        return _Rec(round(len(Path(reference).read_text()) / 100, 3))

    monkeypatch.setattr(S, "score_pair", fake)
    return calls


def _list(tmp_path, model, ref):
    p = tmp_path / "list.tsv"
    with open(p, "w") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "model", "reference"], delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerow(dict(id="arm/T1/rank_01", model=str(model), reference=str(ref)))
    return p


def _rows(out):
    return [json.loads(l) for f in sorted(out.glob("scores_*.jsonl")) for l in open(f)]


def test_cache_keyed_on_paths_and_hashes(tmp_path, monkeypatch):
    calls = _setup(tmp_path, monkeypatch)
    m, ref, ref2, out = tmp_path / "m.cif", tmp_path / "ref.cif", tmp_path / "ref2.cif", tmp_path / "scores"
    m.write_text("model\n")
    ref.write_text("reference one\n")
    ref2.write_text("reference two, longer\n")
    assert S.batch(_list(tmp_path, m, ref), out) == 0 and len(calls) == 1
    r = _rows(out)[-1]
    assert r["model_sha256"] == S.file_sha256(m) and r["reference_sha256"] == S.file_sha256(ref)
    assert S.batch(_list(tmp_path, m, ref), out) == 0 and len(calls) == 1  # current: skipped
    ref.write_text("reference one, replaced\n")  # same path, new content
    assert S.batch(_list(tmp_path, m, ref), out) == 0 and len(calls) == 2
    assert S.batch(_list(tmp_path, m, ref2), out) == 0 and len(calls) == 3  # another reference path
    assert S.batch(_list(tmp_path, m, ref2), out) == 0 and len(calls) == 3


def test_old_rows_and_errors_rescored(tmp_path, monkeypatch):
    m, ref, out = tmp_path / "m.cif", tmp_path / "ref.cif", tmp_path / "scores"
    m.write_text("model\n")
    ref.write_text("reference\n")
    out.mkdir()
    old = {"tm": 0.9, "id": "arm/T1/rank_01", "model_path": str(m), "reference_path": str(ref)}  # no hashes
    (out / "scores_000.jsonl").write_text(json.dumps(old) + "\n")
    _setup(tmp_path, monkeypatch, fail=True)
    assert S.batch(_list(tmp_path, m, ref), out) == 1  # an error row written: exit 1
    assert _rows(out)[-1]["error"].startswith("RuntimeError")
    calls = _setup(tmp_path, monkeypatch)
    assert S.batch(_list(tmp_path, m, ref), out) == 0 and len(calls) == 1  # the error row is retried


def test_report_ignores_stale_rows(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("blind_eval_summarize", REPO / "blind_eval/summarize.py")
    su = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(su)
    _setup(tmp_path, monkeypatch)
    m, ref, out = tmp_path / "m.cif", tmp_path / "ref.cif", tmp_path / "scores"
    m.write_text("model\n")
    ref.write_text("reference\n")
    S.batch(_list(tmp_path, m, ref), out)
    rows = su.scored(out)["arm/T1/rank_01"]
    assert su.pick_row(rows, str(m), str(ref))["tm"] == 0.1
    ref.write_text("a changed reference\n")
    assert su.pick_row(rows, str(m), str(ref)) == {}  # the score of the old reference is not shown
    assert su.pick_row(rows, str(m), str(tmp_path / "other.cif")) == {}
