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

"""Homolog fallback of per-chain MMseqs templates.

base_info key template_homolog_fallback = {enabled, min_query_len, min_local_identity, min_coverage} (None or enabled
False = off). A chain longer than min_query_len (L = rows) with no non-empty gate-passing slot of qcov_k >=
min_coverage (NaN qcov counts as covering) also admits the non-empty slots with min_local_identity <= local_identity_k
< the gate threshold, n_aligned_k >= the live aligned rule and qcov_k >= min_coverage (NaN fails each). Inference: the
homologs first (file order), then the gate-passing slots; training: gate-passing slots, then homologs. GT floor, dedup
and the pool of 10 act afterwards, unchanged. Every other chain is unchanged.
Toy files: the MMseqs driver's own writer (scripts/templates/mmseqs_templates.py write_chain) + the GT revision
writer's annotate_lines (template_gt_agreement.py). Slot k carries x = k (traceable). Real-data tests (skipped without
the data root): the internal eval feed of the config entry, and the F150 training revisions vs their _ss sources.
Run: PYTHONHASHSEED=0 PYTHONPATH=. python tests/test_template_homolog_fallback.py [toy]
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
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


import nucleo.data.per_chain_template_featurizer as pctf  # noqa: E402

agr = _load("template_gt_agreement", REPO / "scripts/templates/template_gt_agreement.py")
mmseqs_templates = _load("mmseqs_templates", REPO / "scripts/templates/mmseqs_templates.py")
PerChainTemplateFeaturizer, build_template_featurizer = pctf.PerChainTemplateFeaturizer, pctf.build_template_featurizer

NAN = float("nan")
FLOOR = {"lddt30_min": 0.6, "tm_min": 0.5, "rmsd_max": 5.0, "rescue_tm_min": 0.8, "rescue_n_common_min": 100}
GATE = dict(
    min_similarity=0.9, template_gate_feature="local_identity", template_min_aligned=25, template_min_aligned_frac=0.8
)
FB = {"enabled": True, "min_query_len": 150, "min_local_identity": 0.7, "min_coverage": 0.3}
GOOD = (0.9, 0.9, 1.0, 60)
# L = 200: {k: (local_identity, n_aligned)}; qcov = n_aligned / L. Unlisted slots are empty.
SPEC = {
    1: (1.0, 30),  # live fragment (qcov 0.15)
    2: (0.95, 40),  # live fragment (qcov 0.20)
    3: (0.8, 120),  # homolog -> admitted
    4: (0.65, 150),  # identity below 0.7 -> not admitted
    5: (0.85, 50),  # coverage 0.25 -> not admitted
    6: (0.7, 60),  # identity 0.7 and qcov 0.3 exactly (inclusive) -> admitted
    7: (0.9, 20),  # identity 0.9 but n_aligned 20 < 25: fails the gate, not in the homolog window -> neither
    8: (0.89, 100),  # homolog -> admitted
    10: (0.92, 26),  # live fragment
}
LIVE, HOM = [1, 2, 10], [3, 6, 8]


def _write(d, qid, spec=SPEC, L=200, gt=None, dup=None, annotate=True, empty=(), drop=()):
    """One 40-slot file; spec {k: (local_identity, n_aligned)} (NaN allowed; a third element overrides qcov); slots
    in `empty` keep their quality values but no coordinates; gt {k: (lddt, tm, rmsd, n)} (default GOOD); dup {k: root};
    drop: column names to omit."""
    slots = []
    for k in range(1, 41):
        X = np.full((L, 3), np.nan)
        if k in spec:
            li, n = spec[k][:2]
            qc = spec[k][2] if len(spec[k]) > 2 else (n / L if not math.isnan(n) else NAN)
            nrow = 30 if math.isnan(n) else int(n)
            if k not in empty:
                X[:nrow, 0], X[:nrow, 1], X[:nrow, 2] = k, np.arange(nrow), 0.0
            slots.append((X, li * qc if not math.isnan(li * qc) else NAN, qc, li, n))
        else:
            slots.append((X, NAN, NAN, NAN, NAN))
    mmseqs_templates.write_chain(d, qid, ("ACGU" * L)[:L], slots)
    p = os.path.join(d, f"{qid}.templates.csv.gz")
    text = gzip.decompress(open(p, "rb").read()).decode()
    if annotate:
        g = {k: GOOD for k in spec}
        g.update(gt or {})
        vals = {}
        for k, v in g.items():
            for col, x in zip(("gt_lddt30_cov", "gt_tm_c", "gt_rmsd", "gt_n_common"), v):
                if not math.isnan(x):
                    vals[(col, k)] = agr.FMT[col] % x
        for k, j in (dup or {}).items():
            vals[("dup_of", k)] = "%d" % j
        text = agr.annotate_lines(text, 40, vals)
    if drop:
        import io

        df = pd.read_csv(io.StringIO(text))
        text = df[[c for c in df.columns if c not in set(drop)]].to_csv(index=False)
    with open(p, "wb") as fh:
        fh.write(gzip.compress(text.encode(), mtime=0))
    return p


def _ranks(templates):
    return [int(t["coords"][t["coords_mask"] == 1][0, 0]) for t in templates]


def _inf(d, n=40, **kw):
    return PerChainTemplateFeaturizer(templates_dir=d, max_templates=n, inference_mode=True, **GATE, **kw)


def _train(d, **kw):
    return PerChainTemplateFeaturizer(templates_dir=d, max_templates=4, max_template_pool=10, **GATE, **kw)


def _same(a, b):
    assert len(a) == len(b), (_ranks(a), _ranks(b))
    for x, y in zip(a, b):
        assert x["slot"] == y["slot"] and x["res_id_to_row"] == y["res_id_to_row"]
        assert np.array_equal(x["coords"], y["coords"]) and np.array_equal(x["coords_mask"], y["coords_mask"])


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


# ------------------------------------------------------------------------------------------------ toy rule
def test_off_is_identical_to_no_key():
    """None, enabled False and the key absent give the same lists (both modes, floor + dedup on or off) and the same
    training draws, on firing, covered, short and NaN files."""
    files = {
        "1AAA_A": dict(),
        "1BBB_A": dict(spec={**SPEC, 2: (0.95, 60)}),
        "1CCC_A": dict(L=150),
        "1DDD_A": dict(spec={**SPEC, 3: (NAN, 120), 6: (0.7, 60, NAN), 1: (1.0, 30, NAN)}),
        "1EEE_A": dict(gt={3: (NAN,) * 4}, dup={8: 3, 2: 1}),
    }
    off = {"enabled": False, "min_query_len": 150, "min_local_identity": 0.7, "min_coverage": 0.3}
    with tempfile.TemporaryDirectory() as d:
        for qid, kw in files.items():
            _write(d, qid, **kw)
        for extra in ({}, {"template_gt_floor": FLOOR, "template_dedup_identical": True}):
            for mk in (_inf, _train):
                base = mk(d, **extra)
                for fb in (None, off):
                    other = mk(d, template_homolog_fallback=fb, **extra)
                    assert other.homolog_fallback is None
                    for qid in files:
                        _same(base._read_chain_file(*qid.split("_")), other._read_chain_file(*qid.split("_")))
            for fb in (None, off):
                random.seed(3)
                s1 = [_ranks(_train(d, **extra)._load_chain_templates("1AAA", "A")) for _ in range(40)]
                random.seed(3)
                s2 = [
                    _ranks(_train(d, template_homolog_fallback=fb, **extra)._load_chain_templates("1AAA", "A"))
                    for _ in range(40)
                ]
                assert s1 == s2


def test_fires_eval_homologs_first_training_after():
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1AAA_A")
        assert _ranks(_inf(d)._read_chain_file("1AAA", "A")) == LIVE
        assert _ranks(_inf(d, template_homolog_fallback=FB)._read_chain_file("1AAA", "A")) == HOM + LIVE
        # the 4-slot eval budget goes to the homologs first
        assert _ranks(_inf(d, n=4, template_homolog_fallback=FB)._load_chain_templates("1AAA", "A")) == [3, 6, 8, 1]
        tr = _train(d, template_homolog_fallback=FB, template_gt_floor=FLOOR, template_dedup_identical=True)
        assert _ranks(tr._read_chain_file("1AAA", "A")) == LIVE + HOM
        random.seed(0)
        seen = set()
        for _ in range(400):
            seen.update(_ranks(tr._load_chain_templates("1AAA", "A")))
        assert seen == set(LIVE + HOM), sorted(seen)


def test_training_pool_takes_live_first():
    """Twelve live fragments + 3 homologs: the training pool of 10 holds only live slots (homologs come after them);
    at eval the homologs still lead."""
    spec = {k: (1.0, 26) for k in range(1, 13)}
    spec.update({20: (0.8, 120), 21: (0.75, 70), 22: (0.72, 90)})
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1AAA_A", spec=spec)
        tr = _train(d, template_homolog_fallback=FB, template_gt_floor=FLOOR)
        assert _ranks(tr._read_chain_file("1AAA", "A")) == list(range(1, 13)) + [20, 21, 22]
        random.seed(1)
        seen = set()
        for _ in range(400):
            seen.update(_ranks(tr._load_chain_templates("1AAA", "A")))
        assert seen == set(range(1, 11)), sorted(seen)
        assert _ranks(_inf(d, n=4, template_homolog_fallback=FB)._load_chain_templates("1AAA", "A")) == [20, 21, 22, 1]


def test_covering_live_slot_keeps_the_chain_unchanged():
    for cov_n, fires in ((60, False), (59, True)):  # qcov 0.30 covers; 0.295 does not
        with tempfile.TemporaryDirectory() as d:
            _write(d, "1AAA_A", spec={**SPEC, 2: (0.95, cov_n)})
            got = _ranks(_inf(d, template_homolog_fallback=FB)._read_chain_file("1AAA", "A"))
            assert got == (HOM + LIVE if fires else LIVE), (cov_n, got)
            got = _ranks(_train(d, template_homolog_fallback=FB, template_gt_floor=FLOOR)._read_chain_file("1AAA", "A"))
            assert got == (LIVE + HOM if fires else LIVE), (cov_n, got)
    with tempfile.TemporaryDirectory() as d:  # a covering slot that fails the gate (identity 0.85) does not count
        _write(d, "1AAA_A", spec={**SPEC, 5: (0.85, 180)})
        assert _ranks(_inf(d, template_homolog_fallback=FB)._read_chain_file("1AAA", "A")) == [3, 5, 6, 8] + LIVE


def test_length_cutoff_is_strict():
    """Same slots at L = 150 / 151 / 100: only L > 150 fires (at 151 slot 5, 50 nt, now covers 33% and is admitted)."""
    for L, exp in ((150, LIVE), (151, [3, 5, 6, 8] + LIVE), (100, LIVE)):
        with tempfile.TemporaryDirectory() as d:
            _write(d, "1AAA_A", L=L, spec={k: (li, min(n, L)) for k, (li, n) in SPEC.items()})
            got = _ranks(_inf(d, template_homolog_fallback=FB)._read_chain_file("1AAA", "A"))
            assert got == exp, (L, got)
    with tempfile.TemporaryDirectory() as d:  # min_query_len is a parameter
        _write(d, "1AAA_A")
        assert (
            _ranks(_inf(d, template_homolog_fallback={**FB, "min_query_len": 200})._read_chain_file("1AAA", "A"))
            == LIVE
        )
        assert (
            _ranks(_inf(d, template_homolog_fallback={**FB, "min_query_len": 199})._read_chain_file("1AAA", "A"))
            == HOM + LIVE
        )


def test_no_live_slot_at_all():
    """A chain with no gate-passing slot (newly templated, e.g. 9E74_A): the homologs alone, in file order."""
    spec = {k: v for k, v in SPEC.items() if k not in LIVE}
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1AAA_A", spec=spec)
        assert _ranks(_inf(d)._read_chain_file("1AAA", "A")) == []
        assert _ranks(_inf(d, template_homolog_fallback=FB)._read_chain_file("1AAA", "A")) == HOM
        assert (
            _ranks(_train(d, template_homolog_fallback=FB, template_gt_floor=FLOOR)._read_chain_file("1AAA", "A"))
            == HOM
        )


def test_nan_handling():
    cases = [
        ({3: (NAN, 120)}, [6, 8]),  # homolog identity NaN -> not admitted
        ({3: (0.8, NAN, 0.6)}, [6, 8]),  # homolog n_aligned NaN -> not admitted
        ({3: (0.8, 120, NAN)}, [6, 8]),  # homolog qcov NaN -> not admitted
        ({1: (1.0, 30, NAN)}, None),  # a live slot of unknown coverage counts as covering -> unchanged
        ({1: (1.0, 30, NAN), 2: (0.95, 40)}, None),
    ]
    for over, exp in cases:
        with tempfile.TemporaryDirectory() as d:
            _write(d, "1AAA_A", spec={**SPEC, **over})
            got = _ranks(_inf(d, template_homolog_fallback=FB)._read_chain_file("1AAA", "A"))
            assert got == (exp + LIVE if exp is not None else _ranks(_inf(d)._read_chain_file("1AAA", "A"))), (
                over,
                got,
            )
    with tempfile.TemporaryDirectory() as d:  # empty homolog slots (e.g. same-study blanked) are skipped first
        _write(d, "1AAA_A", empty=(3, 8))
        assert _ranks(_inf(d, template_homolog_fallback=FB)._read_chain_file("1AAA", "A")) == [6] + LIVE
    with tempfile.TemporaryDirectory() as d:  # a file without qcov columns: no homolog is admitted
        _write(d, "1AAA_A", drop=[f"qcov_{k}" for k in range(1, 41)])
        assert _ranks(_inf(d, template_homolog_fallback=FB)._read_chain_file("1AAA", "A")) == LIVE
    with tempfile.TemporaryDirectory() as d:  # training: an unscored homolog (NaN GT) fails the floor
        _write(d, "1AAA_A", gt={3: (NAN,) * 4, 8: (NAN, NAN, NAN, 60)})
        tr = _train(d, template_homolog_fallback=FB, template_gt_floor=FLOOR)
        assert _ranks(tr._read_chain_file("1AAA", "A")) == LIVE + [6]
        # GT unscored for every homolog (a store without the F150 re-score): the fallback is inert in training
        _write(d, "1AAA_A", gt={k: (NAN,) * 4 for k in HOM})
        assert _ranks(tr._read_chain_file("1AAA", "A")) == LIVE
        assert _ranks(_inf(d, template_homolog_fallback=FB)._read_chain_file("1AAA", "A")) == HOM + LIVE


def test_dedup_in_the_new_order():
    """dup_of groups are deduped in the mode's order: at eval a homolog copy of an earlier homolog drops; training keeps
    the first surviving copy."""
    with tempfile.TemporaryDirectory() as d:
        _write(d, "1AAA_A", dup={8: 6, 2: 1})
        ev = _inf(d, template_homolog_fallback=FB, template_dedup_identical=True)
        assert _ranks(ev._read_chain_file("1AAA", "A")) == [3, 6, 1, 10]
        tr = _train(d, template_homolog_fallback=FB, template_dedup_identical=True, template_gt_floor=FLOOR)
        assert _ranks(tr._read_chain_file("1AAA", "A")) == [1, 10, 3, 6]


def test_featurize_from_paths_and_factory():
    with tempfile.TemporaryDirectory() as d:
        p = _write(d, "1AAA_A")
        f = _inf(d, n=4, template_homolog_fallback=FB)
        out = f.featurize_from_paths({"A": p}, ["A"] * 200, list(range(1, 201)), ["rna"] * 200, 200)
        m = np.asarray(out["template_coords_mask"])
        c = np.asarray(out["template_coords"])
        assert [int(c[j][m[j] == 1][0, 0]) for j in range(4)] == [3, 6, 8, 1]
        from ml_collections.config_dict import ConfigDict

        cfg = ConfigDict(
            {
                "enable_3D": True,
                "enable_contact": False,
                "template_homolog_fallback": {**FB, "min_query_len": 9999},
            }
        )
        bi = {
            "templates_dir_mmseqs": d,
            "template_gate_feature": "local_identity",
            "template_min_similarity": 0.9,
            "template_min_aligned": 25,
            "template_min_aligned_frac": 0.8,
        }
        for mode in (True, False):
            g = build_template_featurizer({**bi, "template_homolog_fallback": ConfigDict(FB)}, cfg, inference_mode=mode)
            assert g.homolog_fallback == {"min_query_len": 150, "min_local_identity": 0.7, "min_coverage": 0.3}
            assert build_template_featurizer(bi, cfg, inference_mode=mode).homolog_fallback is None  # base_info only


def test_config_validation():
    with tempfile.TemporaryDirectory() as d:
        assert _raises(lambda: _inf(d, template_homolog_fallback={**FB, "extra": 1}))
        assert _raises(lambda: _inf(d, template_homolog_fallback={k: v for k, v in FB.items() if k != "enabled"}))
        assert _raises(lambda: _inf(d, template_homolog_fallback={**FB, "min_coverage": 0.0}))
        assert _raises(lambda: _inf(d, template_homolog_fallback={**FB, "min_local_identity": 0.9}))  # not < the gate
        assert _raises(
            lambda: PerChainTemplateFeaturizer(
                templates_dir=d,
                inference_mode=True,
                min_similarity=0.62,
                template_gate_feature="similarity",
                template_homolog_fallback=FB,
            )
        )
        assert _inf(d, template_homolog_fallback={**FB, "enabled": False}).homolog_fallback is None


# ------------------------------------------------------------------------------------------------ real data
from configs.configs_data import DATA_ROOT_DIR as D  # noqa: E402

_NEEDS_DATA = unittest.skipUnless(os.path.isdir(D), f"Nucleo data root not found: {D!r} (set NUCLEO_DATA_ROOT)")
TAIT = ["9QTJ_1", "8K0P_A", "8K0Q_A", "8K0R_A"]
REVS = {
    "core": (f"{D}/rna_pdb_core/templates_mmseqs_r4gt_ss", f"{D}/rna_pdb_core/templates_mmseqs_r4gt_ss_f150"),
    "recent": (
        f"{D}/rna_pdb_recent/templates_mmseqs_gt_ss_20261003",
        f"{D}/rna_pdb_recent/templates_mmseqs_gt_ss_f150_20261003",
    ),
}
# the 13 drawable chains F150 changes in training
CHANGED13 = {
    "core": [
        "8K0P_A",
        "8K0P_C",
        "8K0Q_A",
        "8K0Q_C",
        "8K0R_A",
        "8K0R_C",
        "8K0S_A",
        "8K0S_C",
        "9CXF_A",
        "9MCW_A",
        "9MCW_B",
    ],
    "recent": ["9E74_A", "9K32_B"],
}


def test_real_internal_eval_feed():
    """The eval_internal entry's featurizer (config keys, dedup store): both TaitIntron targets are fed 9QTJ_1,
    8K0P_A, 8K0Q_A, 8K0R_A (the homologs, deduped, ahead of the 47-nt fragments); every other internal chain is fed
    exactly what the fallback-off featurizer feeds."""
    from configs.configs_data import data_configs

    bi = dict(data_configs["eval_internal"]["base_info"])
    if not os.path.isfile(os.path.join(bi["templates_dir_mmseqs"], "TAITINTRONRNA_A.hits.tsv")):
        raise unittest.SkipTest("the full 33-target eval_internal set not found (the public set holds 5 targets)")
    from ml_collections.config_dict import ConfigDict

    cfg = ConfigDict({"enable_3D": True, "enable_contact": False})
    on = build_template_featurizer(bi, cfg, mol_types={"rna", "dna"}, inference_mode=True)
    off = build_template_featurizer(
        {k: v for k, v in bi.items() if k != "template_homolog_fallback"},
        cfg,
        mol_types={"rna", "dna"},
        inference_mode=True,
    )
    assert on.homolog_fallback == {"min_query_len": 150, "min_local_identity": 0.7, "min_coverage": 0.3}
    d = Path(bi["templates_dir_mmseqs"])
    changed = []
    for f in sorted(p.name for p in d.iterdir() if p.name.endswith(".templates.csv.gz")):
        pdb, auth = f[: -len(".templates.csv.gz")].split("_", 1)
        a = on._select_templates(on._read_chain_file(pdb, auth))
        b = off._select_templates(off._read_chain_file(pdb, auth))
        if [t["slot"] for t in a] != [t["slot"] for t in b]:
            changed.append(pdb)
            h = pd.read_csv(d / f.replace(".templates.csv.gz", ".hits.tsv"), sep="\t")
            tid = dict(zip(h.slot, h.template_id))
            assert [tid[t["slot"]] for t in a] == TAIT, (pdb, [tid[t["slot"]] for t in a])
        else:
            _same(a, b)
    assert changed == ["TAITINTRONFIXIEP", "TAITINTRONRNA"], changed


@_NEEDS_DATA
def test_real_training_revisions():
    """The F150 training revisions vs their _ss sources, with the cells' training template keys: in every rewritten
    file the fallback-on list = the source's fallback-off list + the admitted homologs (all now GT-scored) in file
    order; the 13 drawable chains of CHANGED13 are among them; on a sample of the other files both lists are equal;
    on the source store (homologs unscored) the fallback is inert."""
    if not all(os.path.isdir(p) for v in REVS.values() for p in v):
        print("  (no data or revisions: skipped)")
        return
    from configs.configs_data import data_configs

    bi = data_configs["train_pdb"]["base_info"]
    kw = dict(
        max_templates=4,
        mol_types={"rna", "dna"},
        max_template_pool=int(bi["template_pool_size"]),
        min_similarity=bi["template_min_similarity"],
        template_gate_feature=bi["template_gate_feature"],
        template_min_aligned=bi["template_min_aligned"],
        template_min_aligned_frac=bi["template_min_aligned_frac"],
        template_gt_floor=dict(bi["template_gt_floor"]),
        template_dedup_identical=bi["template_dedup_identical"],
    )
    fb = dict(bi["template_homolog_fallback"])
    for cell, (src, rev) in REVS.items():
        old = PerChainTemplateFeaturizer(templates_dir=src, **kw)
        old_fb = PerChainTemplateFeaturizer(templates_dir=src, template_homolog_fallback=fb, **kw)
        new = PerChainTemplateFeaturizer(templates_dir=rev, template_homolog_fallback=fb, **kw)
        F = pd.read_csv(os.path.join(rev, "F150_FILES.tsv"), sep="\t", dtype=str, keep_default_na=False)
        rewritten = set(F.file)
        assert {f"{c}.templates.csv.gz" for c in CHANGED13[cell]} <= rewritten
        for f in sorted(rewritten):
            pdb, auth = f[: -len(".templates.csv.gz")].split("_", 1)
            a, b = old._read_chain_file(pdb, auth), new._read_chain_file(pdb, auth)
            hom = [int(k) for k in F.loc[F.file == f, "slots"].iloc[0].split(",")]
            assert [t["slot"] for t in b][: len(a)] == [t["slot"] for t in a], f
            _same(a, b[: len(a)])
            added = [t["slot"] for t in b][len(a) :]
            assert set(added) <= set(hom) and added == sorted(added), (f, added, hom)
            if f[: -len(".templates.csv.gz")] in CHANGED13[cell]:
                assert added, f
            _same(a, old_fb._read_chain_file(pdb, auth))
        others = sorted(n for n in os.listdir(src) if n.endswith(".templates.csv.gz") and n not in rewritten)
        for f in others[:: max(1, len(others) // 150)]:
            pdb, auth = f[: -len(".templates.csv.gz")].split("_", 1)
            _same(old._read_chain_file(pdb, auth), new._read_chain_file(pdb, auth))


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    if sys.argv[1:] == ["toy"]:
        TESTS = [t for t in TESTS if not t.__name__.startswith("test_real_")]
    failed = []
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:  # noqa: BLE001 - report every failing test
            failed.append(t.__name__)
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}")
    print(f"{len(TESTS) - len(failed)}/{len(TESTS)} passed" + (f"; failed: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)
