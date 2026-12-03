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

"""RNA-anchored pool + intra-cell weights: copy-chain cluster lookup, aid-ligand anchor drop, small-PDB unit collapse.

(1) Assembly copies X.N are absent from the cluster CSV, so X.N looks up its base chain X first (a seq: singleton
would count 2YDH's A.1 as a second fold). (2) RNA units anchored on cobalt /
iridium hexammine or an AF3 excluded ligand re-draw the same RNA once per bound copy; base_info
drop_aid_ligand_anchors drops them (default off). (3) When the assembly fits in one crop every unit yields the same
crop; base_info collapse_small_pdb_units gives such a PDB one draw at its max unit weight (default off). (4) Rebalance:
base_info large_pdb_unit_cap k caps a PDB above the crop size at max unit weight x
min(n_units, k) (default None = off).
(5) Per-PDB label-quality multipliers (base_info method_weights, em_resolution_threshold +
em_low_res_weight, pdb_method_tsv; default off) scale each PDB's total after the collapse and the cap.
Run: PYTHONPATH=. python tests/test_rna_anchor_sampling.py
"""

import math
import os
import tempfile
import unittest

import pandas as pd
from ml_collections import ConfigDict

from nucleo.data.dataloader_rna import _rna_anchor_intra_weights
from nucleo.data.pipeline.dataset import BaseSingleDataset

from configs.configs_data import TRAIN_PDB_DIR as D

CORE = (f"{D}/train_processed_indices.csv", f"{D}/cluster_mmseqs.csv")
_NEEDS_DATA = unittest.skipUnless(
    all(os.path.isfile(p) for p in CORE), f"train_pdb data not found: {D!r} (set NUCLEO_DATA_ROOT)"
)
COLS = [
    "entity_1_id",
    "chain_1_id",
    "mol_1_type",
    "cluster_1_id",
    "entity_2_id",
    "chain_2_id",
    "mol_2_type",
    "cluster_2_id",
    "cluster_id",
    "pdb_id",
    "assembly_id",
    "release_date",
    "num_tokens",
    "num_prot_chains",
    "resolution",
    "type",
    "mol_type_group",
    "sub_mol_1_type",
    "sub_mol_2_type",
    "eval_type",
]


def _cfg(cluster_csv):
    return ConfigDict(
        dict(
            enable=True,
            cluster_csv_fpath=cluster_csv,
            pdb_id_col="pdb_id",
            chain_id_col="chain_id",
            threshold="mmseqs_0.900",
            sqrt_cluster_size=True,
            seq_fallback=True,
            beta_interface=1.0,
            beta_chain=1.0,
        )
    )


def _pool(indices_csv, pdbs=None, drop_aid=False):
    class _Stub:
        pass

    s = _Stub()
    s.pdb_list, s.max_n_token, s.min_n_token, s.limits = pdbs, 2048, -1, -1
    s.require_rna_anchor, s.drop_aid_ligand_anchors = True, drop_aid
    s.allowed_mol_types, s.exclusion_dict = set(), {}
    s.group_by_pdb_id = s.sort_by_n_token = s.find_eval_chain_interface = False
    s.name = None
    s.print_data_stats = lambda df: BaseSingleDataset.print_data_stats(s, df)
    s.read_pdb_list = BaseSingleDataset.read_pdb_list
    return BaseSingleDataset.read_indices_list(s, indices_csv)


def _diag_int(diag, key):
    return int(diag.split(f"{key}=")[1].split()[0])


@_NEEDS_DATA
def test_copy_chain_uses_base_chain_cluster():
    for (indices, clusters), pdb in ((CORE, "2ydh"),):
        df = _pool(indices, [pdb])
        w, diag = _rna_anchor_intra_weights(df, _cfg(clusters))
        assert _diag_int(diag, "seq_fallback") == 0 and _diag_int(diag, "n_folds") == 1, diag
        # A and A.1 are two members of one cluster: every unit weighs 1/sqrt(2) (two singletons would weigh 1.0 each)
        assert all(abs(x - 1 / math.sqrt(2)) < 1e-12 for x in w), (pdb, w)


def test_aid_ligand_anchor_drop():
    rows = [
        ("A", "", "nuc", "GGAA", "chain", "intra_rna", "rna", ""),
        ("A", "B", "ligand", "NCO", "interface", "ligand_nuc", "rna", "non_bonded_ligand"),
        ("C", "A", "ligand", "IRI", "interface", "ligand_nuc", "non_bonded_ligand", "rna"),
        ("A", "D", "ligand", "SPM", "interface", "ligand_nuc", "rna", "excluded_ligand"),
        ("A", "E", "ligand", "GTP", "interface", "ligand_nuc", "rna", "non_bonded_ligand"),
        ("A", "F", "ions", "MG", "interface", "ions_nuc", "rna", "ions"),
    ]
    recs = []
    for c1, c2, lig_mol, code, typ, evt, s1, s2 in rows:
        first_is_lig = s1 != "rna"
        recs.append(
            {k: "" for k in COLS}
            | {
                "chain_1_id": c1,
                "chain_2_id": c2,
                "type": typ,
                "eval_type": evt,
                "sub_mol_1_type": s1,
                "sub_mol_2_type": s2,
                "pdb_id": "1abc",
                "cluster_id": "k",
                "num_tokens": 40,
                "num_prot_chains": 0,
                "mol_1_type": lig_mol if first_is_lig else "nuc",
                "mol_2_type": "" if typ == "chain" else ("nuc" if first_is_lig else lig_mol),
                "cluster_1_id": code if first_is_lig else "GGAA",
                "cluster_2_id": "" if typ == "chain" else ("GGAA" if first_is_lig else code),
            }
        )
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "indices.csv")
        pd.DataFrame(recs, columns=COLS).to_csv(path, index=False)
        off = _pool(path)
        on = _pool(path, drop_aid=True)

    def kept(df):
        return {(r.chain_1_id, r.chain_2_id if isinstance(r.chain_2_id, str) else "") for r in df.itertuples()}

    # default: only the rna-ion unit goes (the require_rna_anchor rule)
    assert kept(off) == {("A", ""), ("A", "B"), ("C", "A"), ("A", "D"), ("A", "E")}, kept(off)
    assert kept(on) == {("A", ""), ("A", "E")}, kept(on)


def test_small_pdb_collapse():
    with tempfile.TemporaryDirectory() as d:
        clusters = os.path.join(d, "clusters.csv")
        pd.DataFrame(
            {
                "pdb_id": ["1AAA", "1AAA", "2BBB", "3CCC", "4DDD", "4DDD"],
                "chain_id": ["A", "B", "A", "A", "A", "B"],
                "mmseqs_0.900": ["c1", "c2", "c1", "c1", "c3", "c1"],
            }
        ).to_csv(clusters, index=False)

        def unit(pdb, c1, c2, tok):
            typ = "interface" if c2 else "chain"
            return {
                "pdb_id": pdb,
                "chain_1_id": c1,
                "chain_2_id": c2,
                "num_tokens": tok,
                "type": typ,
                "mol_1_type": "nuc",
                "mol_2_type": "nuc" if c2 else "",
                "sub_mol_1_type": "rna",
                "sub_mol_2_type": "rna" if c2 else "",
                "cluster_1_id": "S" + c1,
                "cluster_2_id": "S" + c2,
                "eval_type": "nuc_nuc" if c2 else "intra_rna",
            }

        df = pd.DataFrame(
            [
                unit("1aaa", "A", "", 100),
                unit("1aaa", "B", "", 100),
                unit("1aaa", "A", "B", 100),
                unit("2bbb", "A", "", 100),
                unit("3ccc", "A", "", 900),
                unit("4ddd", "A", "", 900),
                unit("4ddd", "B", "", 900),
                unit("4ddd", "A", "B", 900),
            ]
        )
        w0, _ = _rna_anchor_intra_weights(df, _cfg(clusters))
        w1, diag = _rna_anchor_intra_weights(df, _cfg(clusters), collapse_crop_size=512)
    # |c1| = 4 members (1AAA_A 2BBB_A 3CCC_A 4DDD_B) -> 1/2; |c2| = |c3| = 1 -> 1.0; interfaces take the rarer
    c1, c2 = 1 / math.sqrt(4), 1.0
    assert w0 == [c1, c2, c2, c1, c1, c2, c1, c2], w0
    # 1AAA (100 tokens, 3 units) collapses to max(c1, c2, c2) = 1.0 split 3 ways; 2BBB has one unit; 900-token PDBs keep theirs
    assert w1 == [1 / 3, 1 / 3, 1 / 3, c1, c1, c2, c1, c2], w1
    assert "collapsed_pdbs=1 " in diag

    # large_pdb_unit_cap k: 4DDD (900 tokens, units c2 c1 c2, total 2.5) is capped at max 1.0 x min(3, k), scaled
    # together; 3CCC (one unit) and the collapsed small PDBs are untouched; k >= n_units is a no-op.
    with tempfile.TemporaryDirectory() as d:
        clusters = os.path.join(d, "clusters.csv")
        pd.DataFrame(
            {
                "pdb_id": ["1AAA", "1AAA", "2BBB", "3CCC", "4DDD", "4DDD"],
                "chain_id": ["A", "B", "A", "A", "A", "B"],
                "mmseqs_0.900": ["c1", "c2", "c1", "c1", "c3", "c1"],
            }
        ).to_csv(clusters, index=False)
        caps = {
            k: _rna_anchor_intra_weights(df, _cfg(clusters), collapse_crop_size=512, large_pdb_unit_cap=k)
            for k in (1, 1.5, 2, 3, 5)
        }
        try:
            _rna_anchor_intra_weights(df, _cfg(clusters), large_pdb_unit_cap=3)
            raise AssertionError("cap without collapse must raise")
        except ValueError:
            pass
    head = [1 / 3, 1 / 3, 1 / 3, c1, c1]
    for k, scale in ((1, 1.0 / 2.5), (1.5, 1.5 / 2.5), (2, 2.0 / 2.5)):
        w, diag = caps[k]
        assert all(abs(a - b) < 1e-12 for a, b in zip(w, head + [c2 * scale, c1 * scale, c2 * scale])), (k, w)
        assert abs(sum(w[5:]) - k * 1.0) < 1e-12 and "capped_pdbs=1 " in diag, (k, w, diag)
    for k in (3, 5):
        assert caps[k][0] == w1 and "capped_pdbs=0 " in caps[k][1], (k, caps[k])


def _raises(exc, fn, needle):
    try:
        fn()
    except exc as e:
        assert needle in str(e), (needle, str(e))
        return
    raise AssertionError(f"expected {exc.__name__}: {needle}")


def test_quality_multipliers():
    # NMR and coarse EM (>= 8 A) down-weighted per PDB, after the collapse and the cap.
    # 1AAA NMR (small, 3 units), 2BBB X-ray, 3CCC EM 9.0 A (large, 1 unit), 4DDD EM 3.0 A (large, 3 units),
    # 5EEE EM exactly 8.0 A (small) -> the threshold is inclusive; 6FFF X-ray 9.0 A -> the EM rule ignores non-EM.
    with tempfile.TemporaryDirectory() as d:
        clusters, methods = os.path.join(d, "clusters.csv"), os.path.join(d, "methods.tsv")
        pd.DataFrame(
            {
                "pdb_id": ["1AAA", "1AAA", "2BBB", "3CCC", "4DDD", "4DDD", "5EEE", "6FFF"],
                "chain_id": ["A", "B", "A", "A", "A", "B", "A", "A"],
                "mmseqs_0.900": ["c1", "c2", "c1", "c1", "c3", "c1", "c4", "c5"],
            }
        ).to_csv(clusters, index=False)
        pd.DataFrame(
            {
                "pdb_id": ["1AAA", "2BBB", "3CCC", "4DDD", "5EEE", "6FFF", "9ZZZ"],
                "method": ["NMR", "X-ray", "EM", "EM", "EM", "X-ray", "Other"],
            }
        ).to_csv(methods, sep="\t", index=False)

        def unit(pdb, c1, c2, tok, res):
            typ = "interface" if c2 else "chain"
            return {
                "pdb_id": pdb,
                "chain_1_id": c1,
                "chain_2_id": c2,
                "num_tokens": tok,
                "type": typ,
                "resolution": res,
                "mol_1_type": "nuc",
                "mol_2_type": "nuc" if c2 else "",
                "sub_mol_1_type": "rna",
                "sub_mol_2_type": "rna" if c2 else "",
                "cluster_1_id": "S" + c1,
                "cluster_2_id": "S" + c2,
                "eval_type": "nuc_nuc" if c2 else "intra_rna",
            }

        df = pd.DataFrame(
            [
                unit("1aaa", "A", "", 100, -1.0),
                unit("1aaa", "B", "", 100, -1.0),
                unit("1aaa", "A", "B", 100, -1.0),
                unit("2bbb", "A", "", 100, 2.0),
                unit("3ccc", "A", "", 900, 9.0),
                unit("4ddd", "A", "", 900, 3.0),
                unit("4ddd", "B", "", 900, 3.0),
                unit("4ddd", "A", "B", 900, 3.0),
                unit("5eee", "A", "", 100, 8.0),
                unit("6fff", "A", "", 100, 9.0),
            ]
        )
        cfg = _cfg(clusters)
        f = _rna_anchor_intra_weights
        pdb = df.pdb_id.tolist()
        for kw in ({}, {"collapse_crop_size": 512}, {"collapse_crop_size": 512, "large_pdb_unit_cap": 1.5}):
            base, _ = f(df, cfg, **kw)
            # all keys off (default) and a declared TSV with no rule leave the weights unchanged
            assert f(df, cfg, **kw, pdb_method_tsv=methods)[0] == base
            w, diag = f(
                df,
                cfg,
                **kw,
                method_weights={"NMR": 0.5},
                em_resolution_threshold=8.0,
                em_low_res_weight=0.25,
                pdb_method_tsv=methods,
            )
            mult = {"1aaa": 0.5, "2bbb": 1.0, "3ccc": 0.25, "4ddd": 1.0, "5eee": 0.25, "6fff": 1.0}
            assert all(abs(a - b * mult[p]) < 1e-12 for a, b, p in zip(w, base, pdb)), (kw, w, base)
            assert "method_scaled_pdbs=1 em_lowres_pdbs=2 " in diag, diag
            # per-PDB totals scale by the multiplier (after collapse + cap)
            for p, m in mult.items():
                tot = sum(x for x, q in zip(w, pdb) if q == p)
                tot0 = sum(x for x, q in zip(base, pdb) if q == p)
                assert abs(tot - m * tot0) < 1e-12, (kw, p)
            # NMR and EM rules combine multiplicatively with a method weight on EM
            w2, _ = f(
                df,
                cfg,
                **kw,
                method_weights={"EM": 0.5},
                em_resolution_threshold=8.0,
                em_low_res_weight=0.5,
                pdb_method_tsv=methods,
            )
            mult2 = {"1aaa": 1.0, "2bbb": 1.0, "3ccc": 0.25, "4ddd": 0.5, "5eee": 0.25, "6fff": 1.0}
            assert all(abs(a - b * mult2[p]) < 1e-12 for a, b, p in zip(w2, base, pdb)), (kw, w2)

        _raises(ValueError, lambda: f(df, cfg, method_weights={"NMR": 0.5}), "need base_info pdb_method_tsv")
        _raises(
            FileNotFoundError,
            lambda: f(df, cfg, method_weights={"NMR": 0.5}, pdb_method_tsv=os.path.join(d, "nope.tsv")),
            "declared pdb_method_tsv",
        )
        _raises(
            FileNotFoundError, lambda: f(df, cfg, pdb_method_tsv=os.path.join(d, "nope.tsv")), "declared pdb_method_tsv"
        )
        _raises(ValueError, lambda: f(df, cfg, em_resolution_threshold=8.0, pdb_method_tsv=methods), "set together")
        _raises(ValueError, lambda: f(df, cfg, method_weights={"nmr": 0.5}, pdb_method_tsv=methods), "not methods in")
        _raises(ValueError, lambda: f(df, cfg, method_weights={"NMR": 0.0}, pdb_method_tsv=methods), "must be > 0")
        short = os.path.join(d, "short.tsv")
        pd.read_csv(methods, sep="\t").iloc[1:].to_csv(short, sep="\t", index=False)
        _raises(ValueError, lambda: f(df, cfg, method_weights={"EM": 0.5}, pdb_method_tsv=short), "['1AAA']")


if __name__ == "__main__":
    test_copy_chain_uses_base_chain_cluster()
    test_aid_ligand_anchor_drop()
    test_small_pdb_collapse()
    test_quality_multipliers()
    print("OK")
