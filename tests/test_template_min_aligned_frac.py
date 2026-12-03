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

"""Length-aware min-aligned template gate (template_min_aligned_frac, base_info key of the same name).

Effective floor per chain file = min(template_min_aligned, ceil(frac * L)), L = the file's row count (query length).
Off when frac is None/0 or template_min_aligned is 0. Fail-closed: with frac set, a file without n_aligned_k columns
passes NO slot (the plain template_min_aligned passes every slot of such a file). A slot whose n_aligned_k
is NaN is dropped in either mode (the loader fills NaN with -1e8 before gating).
Files are written with the MMseqs driver's own writer (scripts/templates/mmseqs_templates.py).
Run: PYTHONPATH=. python tests/test_template_min_aligned_frac.py
"""

import importlib.util
import math
import os
import random
import tempfile
from fractions import Fraction

import numpy as np
import pandas as pd

from nucleo.data.per_chain_template_featurizer import PerChainTemplateFeaturizer, build_template_featurizer

_DRIVER = os.path.join(os.path.dirname(__file__), "..", "scripts", "templates", "mmseqs_templates.py")
_spec = importlib.util.spec_from_file_location("mmseqs_templates", _DRIVER)
mmseqs_templates = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mmseqs_templates)

DECIDED = dict(
    min_similarity=0.9, template_gate_feature="local_identity", template_min_aligned=25, template_min_aligned_frac=0.8
)


def _write(tmpdir, qid, L, n_aligned_per_slot, local_identity=1.0):
    """Slot k (1-based) fills its first n_aligned_per_slot[k-1] rows with x = k, at the given local identity."""
    slots = []
    for k, n in enumerate(n_aligned_per_slot, start=1):
        X = np.full((L, 3), np.nan)
        X[:n] = k
        n_ident = int(round(local_identity * n))
        st = {"n_ident": n_ident, "n_paired": n, "n_resolved": n}
        slots.append((X, *mmseqs_templates.hit_quality(st, L)))
    mmseqs_templates.write_chain(tmpdir, qid, ("ACGU" * L)[:L], slots)
    return os.path.join(tmpdir, f"{qid}.templates.csv.gz")


def _ranks(templates):
    return [int(t["coords"][t["coords_mask"] == 1][0, 0]) for t in templates]


def _inf(d, **kw):
    return PerChainTemplateFeaturizer(templates_dir=d, max_templates=40, inference_mode=True, **kw)


def test_short_chain_keeps_full_length_template():
    # 23 nt: effective floor min(25, ceil(0.8 * 23) = ceil(18.4) = 19) = 19.
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1SHT_A", 23, [23, 19, 18, 25 - 2])
        assert _ranks(_inf(d, **DECIDED)._load_chain_templates("1SHT", "A")) == [1, 2, 4]
        # Without the frac (plain template_min_aligned 25) the 23-nt chain loses every slot.
        old = {k: v for k, v in DECIDED.items() if k != "template_min_aligned_frac"}
        assert _ranks(_inf(d, **old)._load_chain_templates("1SHT", "A")) == []


def test_long_chain_needs_25():
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1LNG_A", 100, [100, 24, 25, 26, 80])
        assert _ranks(_inf(d, **DECIDED)._load_chain_templates("1LNG", "A")) == [1, 3, 4, 5]


def test_effective_floor_is_exact_ceiling():
    """Slot k has n_aligned = k, so the first passing rank IS the effective floor. Checked against exact rational
    arithmetic for every L in 1..40 and for frac 0.8, 0.7, 0.35 (at frac 0.8, L >= 32 gives 25)."""
    for frac, m in ((0.8, 25), (0.7, 25), (0.35, 40)):
        with tempfile.TemporaryDirectory() as d:
            for L in range(1, 41):
                _write(d, f"{L:04d}_A", L, list(range(1, L + 1)))
                want = min(m, math.ceil(Fraction(str(frac)) * L))
                got = _ranks(
                    _inf(d, template_min_aligned=m, template_min_aligned_frac=frac)._load_chain_templates(
                        f"{L:04d}", "A"
                    )
                )
                assert got and got[0] == want, (frac, L, got[:3], want)
                assert got == list(range(want, min(L, 40) + 1))


def test_local_identity_condition_still_applies():
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1LID_A", 23, [23, 23], local_identity=0.87)  # 20/23
        assert _ranks(_inf(d, **DECIDED)._load_chain_templates("1LID", "A")) == []
        assert _ranks(_inf(d, **{**DECIDED, "min_similarity": 0.8})._load_chain_templates("1LID", "A")) == [1, 2]


def test_fail_closed_without_n_aligned_columns():
    with tempfile.TemporaryDirectory() as d:
        p = _write(d, "1OLD_A", 60, [60, 60, 10])
        df = pd.read_csv(p)
        df[[c for c in df.columns if not c.startswith(("local_identity_", "n_aligned_"))]].to_csv(p, index=False)
        f = _inf(d, **DECIDED)
        assert _ranks(f._load_chain_templates("1OLD", "A")) == []
        assert "n_aligned" in f._warned_missing_gate_cols
        # The plain min_aligned passes every slot of a file without the column.
        old = {k: v for k, v in DECIDED.items() if k != "template_min_aligned_frac"}
        assert _ranks(_inf(d, **old)._load_chain_templates("1OLD", "A")) == [1, 2, 3]


def test_nan_n_aligned_slot_is_dropped():
    with tempfile.TemporaryDirectory() as d:
        p = _write(d, "1NAN_A", 60, [60, 60, 60])
        df = pd.read_csv(p)
        df["n_aligned_2"] = np.nan
        df.to_csv(p, index=False)
        for kw in (DECIDED, {k: v for k, v in DECIDED.items() if k != "template_min_aligned_frac"}):
            assert _ranks(_inf(d, **kw)._load_chain_templates("1NAN", "A")) == [1, 3]


def test_off_switches_and_validation():
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1OFF_A", 23, [23, 5])
        # frac without template_min_aligned: no aligned condition at all
        assert _ranks(_inf(d, template_min_aligned_frac=0.8)._load_chain_templates("1OFF", "A")) == [1, 2]
        for frac in (None, 0, 0.0):
            f = _inf(d, template_min_aligned=25, template_min_aligned_frac=frac)
            assert f.min_aligned_frac is None
            assert _ranks(f._load_chain_templates("1OFF", "A")) == []  # plain 25 > 23
    for bad in (1.5, -0.2):
        try:
            PerChainTemplateFeaturizer(templates_dir=None, template_min_aligned=25, template_min_aligned_frac=bad)
        except ValueError:
            continue
        raise AssertionError(f"frac {bad} accepted")


def test_training_pool_after_length_aware_gate():
    # 23 nt; ranks 2, 4, 6 fail (n_aligned 10 < 19); pool 10 = the first 10 passing ranks.
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1POL_A", 23, [10 if k in (2, 4, 6) else 23 for k in range(1, 41)])
        random.seed(0)
        tr = PerChainTemplateFeaturizer(templates_dir=d, max_templates=4, max_template_pool=10, **DECIDED)
        seen = set()
        for _ in range(600):
            got = _ranks(tr._load_chain_templates("1POL", "A"))
            assert 1 <= len(got) <= 4
            seen.update(got)
        assert seen == {1, 3, 5, 7, 8, 9, 10, 11, 12, 13}, sorted(seen)


def test_build_template_featurizer_plumbs_frac():
    class _Cfg(dict):
        __getattr__ = dict.__getitem__

    with tempfile.TemporaryDirectory() as d:
        base = {"templates_dir_mmseqs": d}
        assert build_template_featurizer(base, _Cfg(enable_3D=True)).min_aligned_frac is None
        f = build_template_featurizer(
            {
                **base,
                "template_min_aligned": 25,
                "template_min_aligned_frac": 0.8,
                "template_gate_feature": "local_identity",
                "template_min_similarity": 0.9,
                "template_pool_size": 10,
            },
            _Cfg(enable_3D=True),
        )
        assert (f.min_aligned, f.min_aligned_frac, f.max_template_pool) == (25, 0.8, 10)
        f = build_template_featurizer(
            base, _Cfg(enable_3D=True, template_min_aligned=25, template_min_aligned_frac=0.8), inference_mode=True
        )
        assert (f.min_aligned, f.min_aligned_frac) == (25, 0.8)


if __name__ == "__main__":
    test_short_chain_keeps_full_length_template()
    test_long_chain_needs_25()
    test_effective_floor_is_exact_ceiling()
    test_local_identity_condition_still_applies()
    test_fail_closed_without_n_aligned_columns()
    test_nan_n_aligned_slot_is_dropped()
    test_off_switches_and_validation()
    test_training_pool_after_length_aware_gate()
    test_build_template_featurizer_plumbs_frac()
    print("OK")
