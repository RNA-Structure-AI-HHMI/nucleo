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

"""Training-time template pool (max_template_pool / base_info.template_pool_size) + quality gate.

Synthetic 40-slot files are written with the MMseqs driver's own writer
(scripts/templates/mmseqs_templates.py: x/y/z_k + identity_k + qcov_k + local_identity_k + n_aligned_k).
Slot k carries x = k so a returned template can be traced back to its rank.
_write_file: slot 2 is an all-NaN hit (skipped before the pool); slots 3, 5, 7 have identity 0.2.
_write_gate_file (L = 60): slot 2 all-NaN; slot 3 a 20-position fragment with local identity 1.0 (global identity
0.33); slot 4 a 6-position exact match (spurious); slot 5 full-length at local identity 0.5.
Run: PYTHONPATH=. python tests/test_template_pool.py
"""

import importlib.util
import os
import random
import tempfile

import numpy as np

from nucleo.data.per_chain_template_featurizer import PerChainTemplateFeaturizer, build_template_featurizer

_DRIVER = os.path.join(os.path.dirname(__file__), "..", "scripts", "templates", "mmseqs_templates.py")
_spec = importlib.util.spec_from_file_location("mmseqs_templates", _DRIVER)
mmseqs_templates = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mmseqs_templates)

L = 12
LOW_IDENTITY = {3, 5, 7}


def _write_file(tmpdir):
    slots = []
    for k in range(1, 41):
        X = np.zeros((L, 3))
        X[:, 0] = k
        X[-2:] = np.nan  # unaligned tail
        if k == 2:
            X[:] = np.nan
        ident = 0.2 if k in LOW_IDENTITY else 0.9
        n_al = int((~np.isnan(X[:, 0])).sum())
        slots.append((X, ident, n_al / L, ident, n_al))
    mmseqs_templates.write_chain(tmpdir, "1ABC_A", "ACGUACGUACGU", slots)


def _ranks(templates):
    return [int(t["coords"][0, 0]) for t in templates]


def _draw_many(feat, n=600):
    seen = set()
    for _ in range(n):
        got = _ranks(feat._load_chain_templates("1ABC", "A"))
        assert 1 <= len(got) <= feat.max_templates, got
        seen.update(got)
    return seen


def test_pool_limits_training_ranks():
    with tempfile.TemporaryDirectory() as d:
        _write_file(d)
        random.seed(0)
        feat = PerChainTemplateFeaturizer(templates_dir=d, max_templates=4, max_template_pool=10)
        seen = _draw_many(feat)
        # first 10 non-empty slots = ranks 1, 3..11 (rank 2 is all-NaN)
        assert seen == {1, 3, 4, 5, 6, 7, 8, 9, 10, 11}, sorted(seen)


def test_no_pool_is_unchanged():
    with tempfile.TemporaryDirectory() as d:
        _write_file(d)
        random.seed(0)
        feat = PerChainTemplateFeaturizer(templates_dir=d, max_templates=4)
        assert feat.max_template_pool is None
        assert max(_draw_many(feat)) > 30


def test_inference_takes_top4_regardless_of_pool():
    with tempfile.TemporaryDirectory() as d:
        _write_file(d)
        for pool in (None, 10, 2):
            feat = PerChainTemplateFeaturizer(
                templates_dir=d, max_templates=4, inference_mode=True, max_template_pool=pool
            )
            assert _ranks(feat._load_chain_templates("1ABC", "A")) == [1, 3, 4, 5]


def test_identity_gate_applies_before_pool():
    with tempfile.TemporaryDirectory() as d:
        _write_file(d)
        random.seed(0)
        kw = dict(templates_dir=d, max_templates=4, min_similarity=0.5, template_gate_feature="identity")
        feat = PerChainTemplateFeaturizer(max_template_pool=10, **kw)
        seen = _draw_many(feat)
        # gate drops 3, 5, 7; NaN slot 2 skipped; pool = next 10 survivors
        assert seen == {1, 4, 6, 8, 9, 10, 11, 12, 13, 14}, sorted(seen)
        inf = PerChainTemplateFeaturizer(inference_mode=True, max_template_pool=10, **kw)
        assert _ranks(inf._load_chain_templates("1ABC", "A")) == [1, 4, 6, 8]


def test_build_template_featurizer_plumbs_pool_size():
    class _Cfg(dict):
        __getattr__ = dict.__getitem__

    cfg = _Cfg(enable_3D=True)
    with tempfile.TemporaryDirectory() as d:
        base = {"templates_dir_mmseqs": d}
        assert build_template_featurizer(base, cfg).max_template_pool is None
        f = build_template_featurizer({**base, "template_pool_size": 10}, cfg)
        assert f.max_template_pool == 10 and not f.inference_mode
        f = build_template_featurizer({**base, "template_pool_size": 10}, cfg, inference_mode=True)
        assert f.max_template_pool == 10 and f.inference_mode


GL = 60


def _write_gate_file(tmpdir, drop_new_cols=False):
    """slot k: (rows filled, n_paired, n_ident); default = 58 rows at local identity 57/58."""
    special = {
        2: (slice(0, 0), 60, 57),
        3: (slice(10, 30), 20, 20),
        4: (slice(40, 46), 6, 6),
        5: (slice(0, 60), 60, 30),
    }
    slots = []
    for k in range(1, 41):
        rows, n_paired, n_ident = special.get(k, (slice(0, 58), 58, 57))
        X = np.full((GL, 3), np.nan)
        X[rows] = k
        st = {"n_ident": n_ident, "n_paired": n_paired, "n_resolved": int((~np.isnan(X[:, 0])).sum())}
        slots.append((X, *mmseqs_templates.hit_quality(st, GL)))
    mmseqs_templates.write_chain(tmpdir, "2GAT_A", "ACGU" * 15, slots)
    if drop_new_cols:
        import pandas as pd

        p = os.path.join(tmpdir, "2GAT_A.templates.csv.gz")
        df = pd.read_csv(p)
        df = df[[c for c in df.columns if not c.startswith(("local_identity_", "n_aligned_"))]]
        df.to_csv(p, index=False)


def _gate_ranks(templates):
    return [int(t["coords"][t["coords_mask"] == 1][0, 0]) for t in templates]


def _gate_feats(d, **kw):
    """(training featurizer with pool 10, inference featurizer) with the same gate settings."""
    return (
        PerChainTemplateFeaturizer(templates_dir=d, max_templates=4, max_template_pool=10, **kw),
        PerChainTemplateFeaturizer(templates_dir=d, max_templates=4, inference_mode=True, **kw),
    )


def _gate_seen(feat, n=600):
    seen = set()
    for _ in range(n):
        seen.update(_gate_ranks(feat._load_chain_templates("2GAT", "A")))
    return seen


def test_gate_file_columns():
    import pandas as pd

    with tempfile.TemporaryDirectory() as d:
        _write_gate_file(d)
        df = pd.read_csv(os.path.join(d, "2GAT_A.templates.csv.gz"))
        assert (df.local_identity_3 == 1.0).all() and (df.n_aligned_3 == 20).all() and (df.identity_3 == 0.3333).all()
        assert (df.n_aligned_4 == 6).all() and (df.local_identity_5 == 0.5).all() and (df.n_aligned_2 == 0).all()


def test_local_identity_gate_keeps_fragment_drops_spurious():
    with tempfile.TemporaryDirectory() as d:
        _write_gate_file(d)
        random.seed(0)
        kw = dict(min_similarity=0.9, template_gate_feature="local_identity", template_min_aligned=15)
        train, inf = _gate_feats(d, **kw)
        # all-NaN 2 skipped; fragment 3 kept; spurious 4 (n_aligned 6) and low-identity 5 gated; pool = next 10
        assert _gate_ranks(inf._load_chain_templates("2GAT", "A")) == [1, 3, 6, 7]
        assert _gate_seen(train) == {1, 3, 6, 7, 8, 9, 10, 11, 12, 13}
        # global identity_k (identical / L) would wrongly drop the fragment
        _, inf_g = _gate_feats(d, min_similarity=0.9, template_gate_feature="identity", template_min_aligned=15)
        assert _gate_ranks(inf_g._load_chain_templates("2GAT", "A")) == [1, 6, 7, 8]


def test_each_gate_condition_alone():
    with tempfile.TemporaryDirectory() as d:
        _write_gate_file(d)
        _, inf = _gate_feats(d, min_similarity=0.9, template_gate_feature="local_identity")
        assert _gate_ranks(inf._load_chain_templates("2GAT", "A")) == [1, 3, 4, 6]  # spurious 4 passes
        _, inf = _gate_feats(d, template_min_aligned=15)
        assert _gate_ranks(inf._load_chain_templates("2GAT", "A")) == [1, 3, 5, 6]  # only 4 dropped
        _, inf = _gate_feats(d, template_min_aligned=20)
        assert _gate_ranks(inf._load_chain_templates("2GAT", "A")) == [1, 3, 5, 6]  # 20 >= 20 passes
        _, inf = _gate_feats(d, template_min_aligned=21)
        assert _gate_ranks(inf._load_chain_templates("2GAT", "A")) == [1, 5, 6, 7]


def test_gate_back_compat_without_new_columns():
    with tempfile.TemporaryDirectory() as d:
        _write_gate_file(d, drop_new_cols=True)
        random.seed(0)
        train, inf = _gate_feats(d, min_similarity=0.9, template_gate_feature="local_identity", template_min_aligned=15)
        assert _gate_ranks(inf._load_chain_templates("2GAT", "A")) == [1, 3, 4, 5]
        assert _gate_seen(train) == {1, 3, 4, 5, 6, 7, 8, 9, 10, 11}
        assert inf._warned_missing_gate_cols == {"local_identity", "n_aligned"}
    with tempfile.TemporaryDirectory() as d:
        _write_gate_file(d)  # quality columns present, gate off (defaults): every non-empty slot passes
        _, inf = _gate_feats(d)
        assert inf.min_aligned == 0
        assert _gate_ranks(inf._load_chain_templates("2GAT", "A")) == [1, 3, 4, 5]
        assert not inf._warned_missing_gate_cols


def test_build_template_featurizer_plumbs_min_aligned():
    class _Cfg(dict):
        __getattr__ = dict.__getitem__

    with tempfile.TemporaryDirectory() as d:
        base = {"templates_dir_mmseqs": d}
        assert build_template_featurizer(base, _Cfg(enable_3D=True)).min_aligned == 0
        f = build_template_featurizer(
            {
                **base,
                "template_min_aligned": 25,
                "template_gate_feature": "local_identity",
                "template_min_similarity": 0.9,
            },
            _Cfg(enable_3D=True),
            inference_mode=True,
        )
        assert f.min_aligned == 25 and f.gate_feature == "local_identity" and f.min_similarity == 0.9
        assert build_template_featurizer(base, _Cfg(enable_3D=True, template_min_aligned=15)).min_aligned == 15


if __name__ == "__main__":
    test_pool_limits_training_ranks()
    test_no_pool_is_unchanged()
    test_inference_takes_top4_regardless_of_pool()
    test_identity_gate_applies_before_pool()
    test_build_template_featurizer_plumbs_pool_size()
    test_gate_file_columns()
    test_local_identity_gate_keeps_fragment_drops_spurious()
    test_each_gate_condition_alone()
    test_gate_back_compat_without_new_columns()
    test_build_template_featurizer_plumbs_min_aligned()
    print("OK")
