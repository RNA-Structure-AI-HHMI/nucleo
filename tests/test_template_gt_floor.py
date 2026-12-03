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

"""Training-only GT-agreement floor + identical-copy dedup of per-chain templates.

base_info keys (both off by default): template_gt_floor = {lddt30_min, tm_min, rmsd_max, rescue_tm_min,
rescue_n_common_min}: keep a gate-passing slot iff (gt_lddt30_cov_k >= lddt30_min AND (gt_tm_c_k >= tm_min OR
gt_rmsd_k <= rmsd_max)) OR (gt_tm_c_k >= rescue_tm_min AND gt_n_common_k >= rescue_n_common_min), NaN failing its
clause; training only (skipped in inference_mode, refused by build_template_featurizer on an eval set); a file without
the columns raises. template_dedup_identical: one slot per dup_of_k group (first surviving slot). Order: identity gate
-> GT floor -> dedup -> training pool of 10.
A missing column raises TemplateGTColumnsError, a DataContractError that BaseSingleDataset.__getitem__ re-raises instead
of resampling; with the floor on, BaseSingleDataset.__init__ runs check_gt_floor_pool
(GT_MANIFEST.tsv, every per-chain file of the pool listed, a row per pool PDB with an RNA unit, GT columns in sampled
headers), so an unscored dir fails at construction. Real cells (skipped without the data): the floor on the r3 dirs fails at
init with random_sample_if_failed on; forced past init, the first draw raises without a resample; r4gt passes.
Toy files: the MMseqs driver's own writer (scripts/templates/mmseqs_templates.py write_chain), then the revision
writer's own annotate_lines (scripts/templates/template_gt_agreement.py). Slot k carries x = k (traceable).
Run: PYTHONHASHSEED=0 PYTHONPATH=. python tests/test_template_gt_floor.py [toy]
For mutation testing, GT_FLOOR_FEATURIZER=<file> loads that featurizer in place of the repo's and
GT_FLOOR_AGREEMENT=<file> does the same for template_gt_agreement.py.
"""

import gzip
import importlib.util
import math
import os
import random
import sys
import tempfile
import traceback
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if os.environ.get("GT_FLOOR_FEATURIZER"):
    import nucleo.data  # noqa: F401  (parent package)

    pctf = _load("nucleo.data.per_chain_template_featurizer", os.environ["GT_FLOOR_FEATURIZER"])
else:
    import nucleo.data.per_chain_template_featurizer as pctf
agr = _load(
    "template_gt_agreement", os.environ.get("GT_FLOOR_AGREEMENT") or REPO / "scripts/templates/template_gt_agreement.py"
)
mmseqs_templates = _load("mmseqs_templates", REPO / "scripts/templates/mmseqs_templates.py")
PerChainTemplateFeaturizer, build_template_featurizer = pctf.PerChainTemplateFeaturizer, pctf.build_template_featurizer
TemplateGTColumnsError = pctf.TemplateGTColumnsError
from nucleo.data.data_contract import DataContractError  # noqa: E402

L = 60
NAN = float("nan")
FLOOR = {"lddt30_min": 0.6, "tm_min": 0.5, "rmsd_max": 5.0, "rescue_tm_min": 0.8, "rescue_n_common_min": 100}
GATE = dict(
    min_similarity=0.9, template_gate_feature="local_identity", template_min_aligned=25, template_min_aligned_frac=0.8
)
GOOD = (0.9, 0.9, 1.0, 60)
# (gt_lddt30_cov, gt_tm_c, gt_rmsd, gt_n_common) per slot; every other slot GOOD.
CLAUSES = {
    2: (0.599999, 0.9, 1.0, 60),  # local just below 0.6; rescue needs n >= 100 -> drop
    3: (0.6, 0.5, 9.0, 60),  # local == 0.6 and tm == 0.5: inclusive -> keep
    4: (0.6, 0.4999, 5.0, 60),  # rmsd == 5.0: inclusive -> keep
    5: (0.6, 0.4999, 5.000001, 60),  # tm below and rmsd just above -> drop
    6: (0.5, 0.8, 9.0, 100),  # rescue at both bounds -> keep
    7: (0.5, 0.7999, 9.0, 200),  # rescue tm just below -> drop
    8: (0.5, 0.9, 9.0, 99),  # rescue n just below -> drop
    9: (NAN, NAN, NAN, NAN),  # not scored -> drop
    10: (NAN, 0.9, NAN, 150),  # local NaN fails only its clause; rescue keeps
    11: (0.9, NAN, NAN, 60),  # global clause NaN -> drop
}
GATE_FAIL = {12}  # local identity 0.5: dropped by the identity gate whatever its GT values
KEPT = [1, 3, 4, 6, 10] + list(range(13, 41))


def _write(d, qid, gt=None, dup=None, gate_fail=GATE_FAIL, annotate=True, drop=()):
    """One 40-slot file; gt: {k: (lddt, tm, rmsd, n)} (default GOOD), dup: {k: root}; drop: column names to omit."""
    slots = []
    for k in range(1, 41):
        X = np.full((L, 3), np.nan)
        X[:, 0], X[:, 1], X[:, 2] = k, np.arange(L), 0.0
        st = {"n_ident": 30 if k in gate_fail else 60, "n_paired": 60, "n_resolved": 60}
        slots.append((X, *mmseqs_templates.hit_quality(st, L)))
    mmseqs_templates.write_chain(d, qid, ("ACGU" * L)[:L], slots)
    p = os.path.join(d, f"{qid}.templates.csv.gz")
    if annotate:
        g = {k: GOOD for k in range(1, 41)}
        g.update(gt or {})
        vals = {}
        for k, v in g.items():
            for col, x in zip(("gt_lddt30_cov", "gt_tm_c", "gt_rmsd", "gt_n_common"), v):
                if not math.isnan(x):
                    vals[(col, k)] = agr.FMT[col] % x
        for k, j in (dup or {}).items():
            vals[("dup_of", k)] = "%d" % j
        text = agr.annotate_lines(gzip.decompress(open(p, "rb").read()).decode(), 40, vals)
        if drop:
            import io

            import pandas as pd

            df = pd.read_csv(io.StringIO(text))
            text = df[[c for c in df.columns if c not in set(drop)]].to_csv(index=False)
        with open(p, "wb") as fh:
            fh.write(gzip.compress(text.encode(), mtime=0))
    return p


def _ranks(templates):
    return [int(t["coords"][t["coords_mask"] == 1][0, 0]) for t in templates]


def _train(d, **kw):
    return PerChainTemplateFeaturizer(templates_dir=d, max_templates=4, max_template_pool=10, **GATE, **kw)


def _inf(d, n=40, **kw):
    return PerChainTemplateFeaturizer(templates_dir=d, max_templates=n, inference_mode=True, **GATE, **kw)


def _seen(feat, pdb="1GTF", ch="A", n=800):
    seen = set()
    for _ in range(n):
        got = _ranks(feat._load_chain_templates(pdb, ch))
        assert len(got) <= feat.max_templates
        seen.update(got)
    return seen


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _err(fn):
    """The message of the TemplateGTColumnsError fn raises (any other outcome fails)."""
    try:
        fn()
    except TemplateGTColumnsError as e:
        return str(e)
    raise AssertionError("expected TemplateGTColumnsError")


# ------------------------------------------------------------------------------------------------ the floor
def test_floor_each_clause_and_boundaries():
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1GTF_A", CLAUSES)
        f = _train(d, template_gt_floor=FLOOR)
        assert _ranks(f._read_chain_file("1GTF", "A")) == KEPT, _ranks(f._read_chain_file("1GTF", "A"))
        assert [t["slot"] for t in f._read_chain_file("1GTF", "A")] == KEPT
        random.seed(0)
        assert _seen(f) == set(KEPT[:10]), sorted(_seen(f))


def test_rescue_clause_is_what_keeps_6_and_10():
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1GTF_A", CLAUSES)
        no_rescue = dict(FLOOR, rescue_tm_min=2.0)
        assert _ranks(_train(d, template_gt_floor=no_rescue)._read_chain_file("1GTF", "A")) == [1, 3, 4] + KEPT[5:]
        no_n = dict(FLOOR, rescue_n_common_min=101)  # slot 6 (n = 100) now fails, slot 10 (n = 150) still passes
        assert _ranks(_train(d, template_gt_floor=no_n)._read_chain_file("1GTF", "A")) == [1, 3, 4, 10] + KEPT[5:]


def test_floor_applies_before_pool_so_later_slots_refill():
    bad = (0.3, 0.2, 15.0, 60)
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1GTF_A", {k: bad for k in range(1, 11)}, gate_fail=set())
        f = _train(d, template_gt_floor=FLOOR)
        random.seed(0)
        assert _seen(f) == set(range(11, 21)), sorted(_seen(f))
        # without the floor the pool is slots 1-10
        random.seed(0)
        assert _seen(_train(d)) == set(range(1, 11))


def test_inference_skips_the_floor():
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1GTF_A", CLAUSES)
        gated = [k for k in range(1, 41) if k not in GATE_FAIL]
        assert _ranks(_inf(d, template_gt_floor=FLOOR)._load_chain_templates("1GTF", "A")) == gated
        assert _ranks(_inf(d, n=4, template_gt_floor=FLOOR)._load_chain_templates("1GTF", "A")) == [1, 2, 3, 4]
    with tempfile.TemporaryDirectory() as d:  # no columns: inference neither raises nor filters
        _write(d, "1GTF_A", annotate=False)
        assert _ranks(_inf(d, n=4, template_gt_floor=FLOOR)._load_chain_templates("1GTF", "A")) == [1, 2, 3, 4]


def test_missing_columns_raise_in_training():
    # a data-contract error, not a ValueError: __getitem__ resamples a ValueError but never a DataContractError
    assert issubclass(TemplateGTColumnsError, DataContractError) and not issubclass(TemplateGTColumnsError, ValueError)
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1GTF_A", annotate=False)
        assert _raises(lambda: _train(d, template_gt_floor=FLOOR)._read_chain_file("1GTF", "A"), TemplateGTColumnsError)
    with tempfile.TemporaryDirectory() as d:  # one column family missing
        _write(d, "1GTF_A", CLAUSES, drop=[f"gt_tm_c_{k}" for k in range(1, 41)])
        assert _raises(lambda: _train(d, template_gt_floor=FLOOR)._read_chain_file("1GTF", "A"), TemplateGTColumnsError)
    with tempfile.TemporaryDirectory() as d:  # one slot's column missing
        _write(d, "1GTF_A", CLAUSES, drop=["gt_rmsd_37"])
        assert _raises(lambda: _train(d, template_gt_floor=FLOOR)._read_chain_file("1GTF", "A"), TemplateGTColumnsError)


def test_defaults_ignore_the_columns():
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        _write(d1, "1GTF_A", annotate=False)
        _write(d2, "1GTF_A", CLAUSES, dup={13: 1, 14: 1})
        for mk in (_train, _inf):
            a, b = mk(d1)._read_chain_file("1GTF", "A"), mk(d2)._read_chain_file("1GTF", "A")
            assert mk(d2).gt_floor is None and not mk(d2).dedup_identical
            assert len(a) == len(b) == 39
            for x, y in zip(a, b):
                assert np.array_equal(x["coords"], y["coords"]) and np.array_equal(x["coords_mask"], y["coords_mask"])
                assert x["res_id_to_row"] == y["res_id_to_row"] and x["slot"] == y["slot"]
        random.seed(5)
        s1 = [_ranks(_train(d1)._load_chain_templates("1GTF", "A")) for _ in range(50)]
        random.seed(5)
        s2 = [_ranks(_train(d2)._load_chain_templates("1GTF", "A")) for _ in range(50)]
        assert s1 == s2


# ------------------------------------------------------------------------------------------------ dedup
DUP = {2: 1, 3: 1, 14: 13, 15: 13, 20: 5}


def test_dedup_first_surviving_slot_per_group():
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1GTF_A", dup=DUP, gate_fail=set())
        f = _inf(d, template_dedup_identical=True)
        assert _ranks(f._load_chain_templates("1GTF", "A")) == [k for k in range(1, 41) if k not in DUP]
        assert _ranks(_inf(d, n=4, template_dedup_identical=True)._load_chain_templates("1GTF", "A")) == [1, 4, 5, 6]
        tr = _train(d, template_dedup_identical=True)
        random.seed(0)
        assert _seen(tr) == {1, 4, 5, 6, 7, 8, 9, 10, 11, 12}
    with tempfile.TemporaryDirectory() as d:  # the root fails the gate / the floor: the first surviving copy stays
        _write(d, "1GTF_A", {13: (0.3, 0.2, 15.0, 60)}, dup=DUP, gate_fail={1})
        f = _train(d, template_gt_floor=FLOOR, template_dedup_identical=True)
        assert _ranks(f._read_chain_file("1GTF", "A"))[:4] == [2, 4, 5, 6]
        assert 14 in _ranks(f._read_chain_file("1GTF", "A")) and 15 not in _ranks(f._read_chain_file("1GTF", "A"))


def test_order_gate_floor_dedup_pool():
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1GTF_A", CLAUSES, dup={14: 13, 15: 13, 16: 2, 17: 4})
        f = _train(d, template_gt_floor=FLOOR, template_dedup_identical=True)
        # gate drops 12; floor drops 2, 5, 7, 8, 9, 11; dedup drops 14, 15 (copies of 13) and 17 (copy of 4), keeps
        # 16 (its root 2 failed the floor); pool = first 10 survivors
        exp = [1, 3, 4, 6, 10, 13, 16, 18, 19, 20]
        assert _ranks(f._read_chain_file("1GTF", "A"))[:10] == exp
        random.seed(0)
        assert _seen(f) == set(exp)


def test_dedup_missing_column_raises_in_both_modes():
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1GTF_A", CLAUSES, drop=[f"dup_of_{k}" for k in range(1, 41)])
        assert _raises(
            lambda: _inf(d, template_dedup_identical=True)._read_chain_file("1GTF", "A"), TemplateGTColumnsError
        )
        assert _raises(
            lambda: _train(d, template_dedup_identical=True)._read_chain_file("1GTF", "A"), TemplateGTColumnsError
        )
        assert len(_train(d, template_gt_floor=FLOOR)._read_chain_file("1GTF", "A")) == len(KEPT)  # floor alone fine


# ------------------------------------------------------------------------------------------------ factory
class _Cfg(dict):
    __getattr__ = dict.__getitem__


def test_factory_plumbs_training_and_refuses_eval():
    with tempfile.TemporaryDirectory() as d:
        base = {"templates_dir_mmseqs": d}
        f = build_template_featurizer(base, _Cfg(enable_3D=True))
        assert f.gt_floor is None and not f.dedup_identical
        f = build_template_featurizer(
            {**base, "template_gt_floor": FLOOR, "template_dedup_identical": True}, _Cfg(enable_3D=True)
        )
        assert f.gt_floor == {k: float(v) for k, v in FLOOR.items()} and f.dedup_identical and not f.inference_mode
        assert _raises(
            lambda: build_template_featurizer(
                {**base, "template_gt_floor": FLOOR}, _Cfg(enable_3D=True), inference_mode=True
            )
        )
        # eval sets may carry dedup
        f = build_template_featurizer(
            {**base, "template_dedup_identical": True}, _Cfg(enable_3D=True), inference_mode=True
        )
        assert f.dedup_identical and f.gt_floor is None
        # never read from the global template config
        f = build_template_featurizer(
            base, _Cfg(enable_3D=True, template_gt_floor=FLOOR, template_dedup_identical=True)
        )
        assert f.gt_floor is None and not f.dedup_identical
        for bad in (
            {k: v for k, v in FLOOR.items() if k != "rescue_tm_min"},
            {**FLOOR, "tm_max": 1.0},
            {**FLOOR, "lddt30_min": float("nan")},
            {},
        ):
            assert _raises(lambda: build_template_featurizer({**base, "template_gt_floor": bad}, _Cfg(enable_3D=True)))


# ------------------------------------------------------------------------------------------------ revision writer
def _rot(X, seed):
    q = np.random.default_rng(seed).normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return X @ R.T + np.array([30.0, -12.0, 7.0])


def test_dup_groups_entry_mask_tolerance():
    rng = np.random.default_rng(1)
    X = rng.normal(scale=15.0, size=(50, 3))
    m = np.ones(50, bool)
    m2 = m.copy()
    m2[7] = False
    copy = np.round(_rot(X, 2), 3)  # a rigid copy written with 3 decimals
    near = _rot(X + rng.normal(scale=0.1, size=X.shape), 3)  # 0.1 A away: a real NCS copy, not identical
    slots = {
        1: (np.round(X, 3), m),
        2: (copy, m),
        3: (near, m),
        4: (np.round(_rot(X, 4), 3), m),
        5: (np.round(_rot(X, 5), 3), m2),
        6: (np.round(_rot(X, 6), 3), m),
        7: (np.full((50, 3), _INV), ~m),
    }
    entries = {1: "1AAA", 2: "1AAA", 3: "1AAA", 4: "2BBB", 5: "1AAA", 6: "1AAA", 7: "1AAA"}
    dup, pairs, amb = agr.dup_groups(slots, entries, agr.DUP_TOL)
    assert dup == {1: None, 2: 1, 3: None, 4: None, 5: None, 6: 1}, dup
    assert amb == 0
    cross = [p for p in pairs if not p[2]]
    assert cross and all(p[4] < 0.002 for p in cross if 4 in p[:2] and (1 in p[:2] or 2 in p[:2] or 6 in p[:2]))
    assert not any(5 in p[:2] for p in pairs)  # a different mask is never compared
    r12 = [p[4] for p in pairs if p[:2] == (1, 2)][0]
    r13 = [p[4] for p in pairs if p[:2] == (1, 3)][0]
    assert r12 < 0.002 and 0.05 < r13 < 0.2, (r12, r13)


_INV = -1e8


def test_annotate_lines_keeps_original_bytes():
    with tempfile.TemporaryDirectory() as d:
        p = _write(d, "1GTF_A", annotate=False)
        old = gzip.decompress(open(p, "rb").read()).decode()
        new = agr.annotate_lines(old, 40, {("gt_tm_c", 3): "0.5000", ("dup_of", 4): "2"})
        o, n = old.split("\n"), new.split("\n")
        assert len(o) == len(n) and all(b.startswith(a + ",") for a, b in zip(o[:-1], n[:-1])) and n[-1] == ""
        assert n[0].endswith(",dup_of_40") and n[0].count(",") == o[0].count(",") + 200


def test_write_and_check_revision_cli():
    """write: CSVs extended (original bytes a prefix of every line), other files relative links, manifest; the featurizer
    reads the new dir; check passes; a second write and a changed source are refused; check catches a tampered value."""
    import subprocess

    import pandas as pd

    script = os.environ.get("GT_FLOOR_AGREEMENT") or str(REPO / "scripts/templates/template_gt_agreement.py")
    with tempfile.TemporaryDirectory() as t:
        src, sc, rev = (
            os.path.join(t, "templates_mmseqs_r3"),
            os.path.join(t, "score"),
            os.path.join(t, "templates_mmseqs_r4gt"),
        )
        os.makedirs(src)
        os.makedirs(sc)
        for q in ("1GTF_A", "2GTF_B"):
            _write(src, q, annotate=False)
            open(os.path.join(src, f"{q}.hits.tsv"), "w").write("slot\ttemplate_id\tgate_pass\n1\t9XYZ_A\t1\n")
        open(os.path.join(src, "TEMPLATES_PROVENANCE.md"), "w").write("r3\n")
        slots, chains = [], []
        for q in ("1GTF_A", "2GTF_B"):
            p, a = q.split("_")
            for k in range(1, 41):
                g = int(k not in GATE_FAIL)
                v = CLAUSES.get(k, GOOD) if q == "1GTF_A" else GOOD
                slots.append(
                    {
                        "set": "toy",
                        "pdb": p,
                        "auth": a,
                        "slot": k,
                        "gate": g,
                        "dup_of": 1 if k == 2 else None,
                        "lddt30_cov": v[0] if g else None,
                        "tm_c": v[1] if g else None,
                        "rmsd": v[2] if g else None,
                        "n_common": v[3] if g else None,
                    }
                )
            chains.append(
                {
                    "set": "toy",
                    "pdb": p,
                    "auth": a,
                    "file": f"{q}.templates.csv.gz",
                    "n_slots_in_file": 40,
                    "n_gate": 39,
                    "file_sha256": agr.sha256(os.path.join(src, f"{q}.templates.csv.gz")),
                }
            )
        pd.DataFrame(slots).to_csv(os.path.join(sc, "slots_toy_000_of_1.tsv"), sep="\t", index=False)
        pd.DataFrame(chains).to_csv(os.path.join(sc, "chains_toy_000_of_1.tsv"), sep="\t", index=False)
        run = lambda *a: subprocess.run([sys.executable, script, *a], capture_output=True, text=True)  # noqa: E731
        r = run("write", "--templates-dir", src, "--scores", sc, "--set", "toy", "--out", rev)
        assert r.returncode == 0, r.stderr
        assert os.path.islink(os.path.join(rev, "1GTF_A.hits.tsv"))
        assert os.readlink(os.path.join(rev, "1GTF_A.hits.tsv")) == "../templates_mmseqs_r3/1GTF_A.hits.tsv"
        assert os.path.islink(os.path.join(rev, "TEMPLATES_PROVENANCE.md"))
        assert not os.path.islink(os.path.join(rev, "1GTF_A.templates.csv.gz"))
        r = run("check", "--templates-dir", src, "--scores", sc, "--set", "toy", "--rev", rev)
        assert r.returncode == 0, r.stdout + r.stderr
        f = _train(rev, template_gt_floor=FLOOR, template_dedup_identical=True)
        assert _ranks(f._read_chain_file("1GTF", "A")) == [k for k in KEPT]  # slot 2 (dup of 1) already floor-dropped
        assert _ranks(f._read_chain_file("2GTF", "B")) == [1] + list(range(3, 12)) + list(range(13, 41))
        # the construction-time check reads the writer's own manifest: the revision passes, its source does not
        pool = _pool(("1gtf", "rna", ""), ("2gtf", "rna", "prot"))
        assert os.path.isfile(os.path.join(rev, pctf.GT_MANIFEST_NAME))
        f.check_gt_floor_pool(pool)
        assert pctf.GT_MANIFEST_NAME in _err(lambda: _train(src, template_gt_floor=FLOOR).check_gt_floor_pool(pool))
        assert run("write", "--templates-dir", src, "--scores", sc, "--set", "toy", "--out", rev).returncode != 0
        # a tampered value is caught
        p = os.path.join(rev, "2GTF_B.templates.csv.gz")
        txt = gzip.decompress(open(p, "rb").read()).decode().replace(",0.90000000,", ",0.95000000,", 1)
        open(p, "wb").write(gzip.compress(txt.encode(), mtime=0))
        assert run("check", "--templates-dir", src, "--scores", sc, "--set", "toy", "--rev", rev).returncode != 0
        # a source changed since scoring is refused
        _write(src, "1GTF_A", annotate=False, gate_fail=set())
        r = run("write", "--templates-dir", src, "--scores", sc, "--set", "toy", "--out", rev + "_2")
        assert r.returncode != 0 and "source changed" in r.stderr, r.stderr[-300:]


def test_write_and_check_on_a_link_farm_source():
    """A snapshot's templates_mmseqs/ may be a farm of links into the source revision: write links each non-CSV file
    to its farm entry, check accepts it (same real file), and a link retargeted to
    another file still fails the check."""
    import subprocess

    import pandas as pd

    script = os.environ.get("GT_FLOOR_AGREEMENT") or str(REPO / "scripts/templates/template_gt_agreement.py")
    with tempfile.TemporaryDirectory() as t:
        r3, farm = os.path.join(t, "20261001/templates_mmseqs_r3"), os.path.join(t, "20261002/templates_mmseqs")
        sc, rev = os.path.join(t, "score"), os.path.join(t, "20261002/templates_mmseqs_gt")
        for d in (r3, farm, sc):
            os.makedirs(d)
        _write(r3, "1GTF_A", annotate=False)
        open(os.path.join(r3, "1GTF_A.hits.tsv"), "w").write("slot\ttemplate_id\tgate_pass\n1\t9XYZ_A\t1\n")
        open(os.path.join(r3, "TEMPLATES_PROVENANCE.md"), "w").write("r3\n")
        for f in os.listdir(r3):
            os.symlink(os.path.join(r3, f), os.path.join(farm, f))
        slots = [
            {
                "set": "toy",
                "pdb": "1GTF",
                "auth": "A",
                "slot": k,
                "gate": int(k not in GATE_FAIL),
                "dup_of": None,
                "lddt30_cov": GOOD[0] if k not in GATE_FAIL else None,
                "tm_c": GOOD[1] if k not in GATE_FAIL else None,
                "rmsd": GOOD[2] if k not in GATE_FAIL else None,
                "n_common": GOOD[3] if k not in GATE_FAIL else None,
            }
            for k in range(1, 41)
        ]
        chains = [
            {
                "set": "toy",
                "pdb": "1GTF",
                "auth": "A",
                "file": "1GTF_A.templates.csv.gz",
                "n_slots_in_file": 40,
                "n_gate": 39,
                "file_sha256": agr.sha256(os.path.join(farm, "1GTF_A.templates.csv.gz")),
            }
        ]
        pd.DataFrame(slots).to_csv(os.path.join(sc, "slots_toy_000_of_1.tsv"), sep="\t", index=False)
        pd.DataFrame(chains).to_csv(os.path.join(sc, "chains_toy_000_of_1.tsv"), sep="\t", index=False)
        run = lambda *a: subprocess.run([sys.executable, script, *a], capture_output=True, text=True)  # noqa: E731
        r = run("write", "--templates-dir", farm, "--scores", sc, "--set", "toy", "--out", rev)
        assert r.returncode == 0, r.stderr
        h = os.path.join(rev, "1GTF_A.hits.tsv")
        assert os.readlink(h) == "../templates_mmseqs/1GTF_A.hits.tsv"
        assert os.path.realpath(h) == os.path.realpath(os.path.join(r3, "1GTF_A.hits.tsv"))
        r = run("check", "--templates-dir", farm, "--scores", sc, "--set", "toy", "--rev", rev)
        assert r.returncode == 0, r.stdout + r.stderr
        os.unlink(h)
        os.symlink(os.path.join(r3, "TEMPLATES_PROVENANCE.md"), h)
        r = run("check", "--templates-dir", farm, "--scores", sc, "--set", "toy", "--rev", rev)
        assert r.returncode != 0 and "not a link to the source" in r.stdout, r.stdout[-500:]


def test_floor_keep_matches_featurizer_rule():
    for k, (l_, t, r, n) in CLAUSES.items():
        assert agr.floor_keep(l_, t, r, n, FLOOR) == (k in KEPT), k
    assert agr.DECIDED_FLOOR == FLOOR


# ------------------------------------------------------------------------------------------------ never resampled
def test_getitem_reraises_contract_errors():
    """random_sample_if_failed resamples an ordinary failure, never a DataContractError: the floor's missing-column
    error and the strip's invariant error both reach the trainer from the first draw."""
    from nucleo.data.pipeline.dataset import BaseSingleDataset, StripInvariantError

    class Probe(BaseSingleDataset):
        def __init__(self, exc):
            self.random_sample_if_failed = True
            self.return_atom_token_array = False
            self.error_dir = None
            self.indices_list = list(range(5))
            self.exc, self.calls = exc, 0

        def process_one(self, idx, return_atom_token_array=False):
            self.calls += 1
            if self.calls == 1:
                raise self.exc
            return {"idx": idx}

    p = Probe(ValueError("ordinary"))
    assert "idx" in p[0] and p.calls == 2
    assert issubclass(StripInvariantError, DataContractError)
    for exc in (TemplateGTColumnsError("no GT columns"), StripInvariantError("invariant")):
        p = Probe(exc)
        assert _raises(lambda: p[0], type(exc)) and p.calls == 1, (type(exc).__name__, p.calls)


# ------------------------------------------------------------------------------------------------ construction check
def _pool(*rows):
    """A pool frame with the indices CSV's columns the check reads: (pdb_id, sub_mol_1_type, sub_mol_2_type) per unit."""
    import pandas as pd

    return pd.DataFrame(list(rows), columns=["pdb_id", "sub_mol_1_type", "sub_mol_2_type"])


def _manifest(d, files):
    import pandas as pd

    pd.DataFrame({"file": files, "sha256": ["0" * 64] * len(files)}).to_csv(
        os.path.join(d, pctf.GT_MANIFEST_NAME), sep="\t", index=False, lineterminator="\n"
    )


POOL = _pool(("1gtf", "rna", ""), ("1gtf", "rna", "prot"), ("2gtf", "rna", ""), ("3prt", "prot", ""))
FILES = ["1GTF_A.templates.csv.gz", "1GTF_B.templates.csv.gz", "2GTF_A.templates.csv.gz"]


def test_init_check_toy():
    """check_gt_floor_pool: a no-op unless the floor is on in training; then GT_MANIFEST.tsv, every per-chain file of a
    pool PDB listed (any name the reader opens), a row for every pool PDB with an RNA unit, and the GT columns (+ dup_of
    with dedup) in the sampled headers; files and rows of PDBs outside the pool are ignored."""

    def chk(f, pool=POOL):
        return f.check_gt_floor_pool(pool)

    with tempfile.TemporaryDirectory() as d:
        for q in FILES:
            _write(d, q.split(".")[0], dup={2: 1})
        for f in (
            _train(d),
            _inf(d, template_gt_floor=FLOOR),
            _train(d, template_dedup_identical=True),
            PerChainTemplateFeaturizer(templates_dir=None, template_gt_floor=FLOOR),
        ):
            assert chk(f) is None  # off: no manifest needed
        assert "has no GT_MANIFEST.tsv" in _err(lambda: chk(_train(d, template_gt_floor=FLOOR)))
        _manifest(d, FILES)
        chk(_train(d, template_gt_floor=FLOOR))
        chk(_train(d, template_gt_floor=FLOOR, template_dedup_identical=True))
        _write(d, "9OUT_A", annotate=False)  # outside the pool, unscored, unlisted: ignored
        chk(_train(d, template_gt_floor=FLOOR))
        for extra in ("2GTF_B.templates.csv.gz", "2GTF_C.templates.csv"):
            open(os.path.join(d, extra), "w").close()
            msg = _err(lambda: chk(_train(d, template_gt_floor=FLOOR)))
            assert "1 of 4 per-chain files of this pool" in msg and extra in msg, msg
            os.remove(os.path.join(d, extra))
        open(os.path.join(d, "2GTF_D.csv"), "w").close()  # not a name the reader opens: ignored
        chk(_train(d, template_gt_floor=FLOOR))
        os.remove(os.path.join(d, "2GTF_D.csv"))
        # a pool PDB with an RNA unit and no row (a revision of another pkl set); one without an RNA unit needs none
        msg = _err(lambda: chk(_train(d, template_gt_floor=FLOOR), _pool(("1gtf", "rna", ""), ("4new", "prot", "rna"))))
        assert "1 of 2 pool PDBs with an RNA chain have no row" in msg and "4NEW" in msg, msg
        chk(_train(d, template_gt_floor=FLOOR), _pool(("1gtf", "rna", ""), ("4new", "prot", "dna")))
        # the anchor rule's other RNA types (modified RNA, DNA-RNA hybrid) need a row too, on either side of a unit
        for sub in ("modified_rna", "dna_rna_hybrid"):
            for unit in (("4new", sub, ""), ("4new", "prot", sub)):
                msg = _err(lambda: chk(_train(d, template_gt_floor=FLOOR), _pool(("1gtf", "rna", ""), unit)))
                assert "1 of 2 pool PDBs with an RNA chain have no row" in msg and "4NEW" in msg, (unit, msg)
        # a listed file without the columns
        _write(d, "2GTF_A", annotate=False)
        msg = _err(lambda: chk(_train(d, template_gt_floor=FLOOR)))
        assert "1 of 3 sampled per-chain files" in msg and "2GTF_A" in msg, msg
        _write(d, "2GTF_A", drop=["gt_rmsd_37"])
        assert "gt_rmsd_37" in _err(lambda: chk(_train(d, template_gt_floor=FLOOR)))
        _write(d, "2GTF_A", drop=[f"dup_of_{k}" for k in range(1, 41)])  # the floor's columns, no dup_of
        chk(_train(d, template_gt_floor=FLOOR))
        assert "dup_of_1" in _err(lambda: chk(_train(d, template_gt_floor=FLOOR, template_dedup_identical=True)))


# ------------------------------------------------------------------------------------------------ real cells
from configs.configs_data import DATA_ROOT_DIR as D  # noqa: E402

_NEEDS_DATA = unittest.skipUnless(os.path.isdir(f"{D}/rna_pdb_core"), f"rna_pdb_core not found under the data root {D!r}")
REAL = {"core": ["1evv", "6e80"], "recent": ["9hrd", "9zy0"]}
# base_info keys of train_pdb that _real_dataset keeps (it sets the others itself)
VEHICLE_KEYS = (
    "mmcif_dir",
    "random_sample_if_failed",
    "max_n_token",
    "reassign_continuous_chain_ids",
    "allowed_mol_types",
    "require_rna_anchor",
)
_CONFIGS = []


def _real_configs():
    if not _CONFIGS:
        argv = sys.argv
        sys.argv = [
            "t",
            "--project",
            "p",
            "--run_name",
            "r",
            "--base_dir",
            tempfile.mkdtemp(),
            "--eval_interval",
            "1",
            "--log_interval",
            "1",
            "--max_steps",
            "1",
            "--model_name",
            "protenix_base_default_v1.0.0",
            "--data.num_dl_workers",
            "0",
            "--data.train_sets",
            "train_pdb",
            "--data.train_sampler.train_sample_weights",
            "1",
            "--data.test_sets",
            "none",
            "--train_crop_size",
            "512",
            "--data.msa.enable",
            "false",
            "--data.msa.enable_rna_msa",
            "false",
            "--data.template.enable_3D",
            "true",
            "--data.template.leak_gt_probability",
            "0.0",
            "--data.template.explicit_dropout_3D",
            "0.0",
            "--data.chemical_mapping.enable_1D",
            "false",
            "--data.chemical_mapping.enable_2D",
            "false",
        ]
        from ml_collections.config_dict import ConfigDict
        from configs.configs_base import configs as cb
        from configs.configs_data import data_configs
        from configs.configs_model_type import model_configs
        from nucleo.config import parse_configs, parse_sys_args

        configs = parse_configs({**cb, **{"data": data_configs}}, parse_sys_args())
        configs.update(ConfigDict(model_configs[configs.model_name]))
        sys.argv = argv
        _CONFIGS.append(configs)
    return _CONFIGS[0]


def _real_dataset(cell, tpl):
    """train_pdb's entry with its base_info cut to VEHICLE_KEYS, re-pointed in memory at the cell's r3 pkls /
    indices, restricted to REAL[cell], MMseqs templates from `tpl` with the release gate, pool 10 and GT floor;
    random_sample_if_failed ON (the training setting); MSA off and the GT leak / template dropout at 0, so every draw
    reads the template files."""
    import copy

    import nucleo.data.dataloader_rna as dlr

    root = {"core": f"{D}/rna_pdb_core", "recent": f"{D}/rna_pdb_recent/20261001"}[cell]
    c = copy.deepcopy(_real_configs())
    from ml_collections.config_dict import ConfigDict

    cfg = c.data.train_pdb
    with tempfile.TemporaryDirectory() as t:
        lst = os.path.join(t, "pdbs.txt")
        open(lst, "w").write("\n".join(REAL[cell]) + "\n")
        with cfg.unlocked():
            cfg.base_info = ConfigDict({k: cfg.base_info[k] for k in VEHICLE_KEYS})
            cfg.msa = ConfigDict({"rna": dict(cfg.msa.rna)})
            bi = cfg.base_info
            bi.mmcif_dir = os.environ.get("NUCLEO_PDB_MMCIF_DIR", "") + "/"
            bi.bioassembly_dict_dir = f"{root}/train_processed_r3/"
            bi.indices_fpath = f"{root}/train_processed_indices_r3.csv"
            bi.pdb_list = lst
            bi.random_sample_if_failed = True
            bi.templates_dir_mmseqs = f"{root}/{tpl}"
            for k, v in {
                "template_pool_size": 10,
                "template_gate_feature": "local_identity",
                "template_min_similarity": 0.9,
                "template_min_aligned": 25,
                "template_min_aligned_frac": 0.8,
                "template_gt_floor": dict(FLOOR),
            }.items():
                bi[k] = v
            cfg.cluster_based_sample_reweighting.enable = False
        return dlr._build_complex_dataset(c, "train_pdb", mol_types={"rna", "dna"}, mode="train").base_dataset


def _count_calls(ds):
    calls, orig = [0], ds.process_one

    def counted(idx, return_atom_token_array=False):
        calls[0] += 1
        return orig(idx, return_atom_token_array=return_atom_token_array)

    ds.process_one = counted
    return calls


def _seed(s):
    import torch

    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


@_NEEDS_DATA
def test_real_floor_on_r3_fails_at_init():
    """At construction: a real training cell with the floor on the r3 dir (no GT columns) and random_sample_if_failed
    on fails with TemplateGTColumnsError (not a ValueError, which every draw would resample); on r4gt the same cell
    builds and draws without a resample."""
    for cell in ("core", "recent"):
        msg = _err(lambda: _real_dataset(cell, "templates_mmseqs_r3"))
        assert "has no GT_MANIFEST.tsv" in msg and "templates_mmseqs_r3" in msg, msg
        ds = _real_dataset(cell, "templates_mmseqs_r4gt")
        assert ds.random_sample_if_failed and ds.template_featurizer.gt_floor == {k: float(v) for k, v in FLOOR.items()}
        calls = _count_calls(ds)
        n = min(4, len(ds))
        for i in range(n):
            _seed(i)
            assert "input_feature_dict" in ds[i]
        assert calls[0] == n, (cell, calls, n)


@_NEEDS_DATA
def test_real_forced_past_init_raises_on_first_draw():
    """Forced past the construction check (stubbed out), the floor on the core r3 dir raises TemplateGTColumnsError on
    the first draw with random_sample_if_failed on: one process_one call, never resampled."""
    orig = PerChainTemplateFeaturizer.check_gt_floor_pool
    PerChainTemplateFeaturizer.check_gt_floor_pool = lambda self, pool: None
    try:
        ds = _real_dataset("core", "templates_mmseqs_r3")
    finally:
        PerChainTemplateFeaturizer.check_gt_floor_pool = orig
    assert ds.random_sample_if_failed and len(ds)
    calls = _count_calls(ds)
    _seed(0)
    msg = _err(lambda: ds[0])
    assert calls[0] == 1 and "lacks" in msg and "templates_mmseqs_r3" in msg, (calls, msg)


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    if sys.argv[1:] == ["toy"]:
        TESTS = [t for t in TESTS if not t.__name__.startswith("test_real_")]
    failed = []
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except unittest.SkipTest as e:
            print(f"SKIP {t.__name__}: {e}")
        except Exception:  # noqa: BLE001 - report every failing test
            failed.append(t.__name__)
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}")
    print(f"{len(TESTS) - len(failed)}/{len(TESTS)} passed" + (f"; failed: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)
