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

"""base_info hybrid_anchor_min_ribo_frac (the release cell sets 0.5): with require_rna_anchor, a dna_rna_hybrid chain
counts as an RNA anchor only when >= this share of its residues carry an O2' atom (read from the pkls,
BaseSingleDataset._hybrid_ribo_fractions). Off (None): every hybrid chain is an anchor.
The same rule applies in the cluster weights (_rna_anchor_intra_weights hybrid_is_rna, passed by the
dispatch only when the cell sets the key): a below-threshold hybrid chain does not count in |C_RNA|.
Run: PYTHONPATH=. PYTHONHASHSEED=0 python tests/test_hybrid_anchor.py
"""

import copy
import gzip
import os
import pickle
import sys
import tempfile
import traceback
import unittest
from collections import Counter

import numpy as np
import pandas as pd
from biotite.structure import AtomArray
from ml_collections import ConfigDict
import pytest

from nucleo.data.dataloader_rna import _rna_anchor_intra_weights
from nucleo.data.pipeline.dataset import BaseSingleDataset

from configs.configs_data import DATA_ROOT_DIR as D

_NEEDS_DATA = unittest.skipUnless(os.path.isdir(f"{D}/rna_pdb_core"), f"rna_pdb_core not found under the data root {D!r}")
CELLS = {
    "core": (
        f"{D}/rna_pdb_core/train_processed_r3",
        f"{D}/rna_pdb_core/train_processed_indices_r3.csv",
        f"{D}/rna_pdb_core/train_pdb_ids_r3.txt",
    ),
}
CLUSTERS = {"core": f"{D}/rna_pdb_core/cluster_mmseqs_r3.csv"}


def _wcfg(cluster_csv):
    """The cells' cluster_based_sample_reweighting block (configs_data._rna_pdb_train_cell)."""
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


# pool hybrid anchor chains below 50% ribo
EXPECTED_BELOW = {
    "core": {
        ("6vpc", "D"),
        ("7lyt", "D"),
        ("7s36", "D"),
        ("7s38", "D"),
        ("7s4x", "E"),
        ("9ar5", "D"),
        ("9cey", "C"),
        ("9cjh", "C"),
        ("9cji", "A"),
        ("9cjj", "C"),
    }
}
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


def _stub(pkl_dir, frac, pdbs=None):
    class _Stub:
        pass

    s = _Stub()
    s.pdb_list, s.max_n_token, s.min_n_token, s.limits = pdbs, 2048, -1, -1
    s.require_rna_anchor, s.drop_aid_ligand_anchors = True, False
    s.allowed_mol_types, s.exclusion_dict = set(), {}
    s.group_by_pdb_id = s.sort_by_n_token = s.find_eval_chain_interface = False
    s.name, s.bioassembly_dict_dir = "stub", pkl_dir
    s.hybrid_anchor_min_ribo_frac, s.hybrid_ribo_frac, s.hybrid_anchor_info = frac, {}, None
    for m in (
        "print_data_stats",
        "_hybrid_ribo_fractions",
        "_hybrid_is_rna",
        "_rna_anchor_mask",
        "_rna_anchor_chain_ids",
    ):
        setattr(s, m, getattr(BaseSingleDataset, m).__get__(s))
    s.read_pdb_list = BaseSingleDataset.read_pdb_list
    return s


def _toy_pkl(d):
    """1abc: hybrid H (10 residues, 3 with O2'), hybrid K (10, 6 with O2'; residue 10 has an unresolved O2'), RNA R,
    protein P."""
    names, chains, res = [], [], []
    for c, n, ribo in (("H", 10, {1, 2, 3}), ("K", 10, {1, 2, 3, 4, 5, 10}), ("R", 4, {1, 2, 3, 4}), ("P", 3, set())):
        for r in range(1, n + 1):
            atoms = ["P", "C1'", "O3'"] + (["O2'"] if r in ribo else []) if c != "P" else ["N", "CA", "C"]
            names += atoms
            chains += [c] * len(atoms)
            res += [r] * len(atoms)
    aa = AtomArray(len(names))
    aa.atom_name, aa.chain_id, aa.res_id = np.array(names), np.array(chains), np.array(res)
    aa.set_annotation("is_resolved", ~((aa.chain_id == "K") & (aa.res_id == 10) & (aa.atom_name == "O2'")))
    with gzip.open(os.path.join(d, "1abc.pkl.gz"), "wb") as fh:
        pickle.dump({"atom_array": aa}, fh)
    rows = [
        ("H", "", "nuc", "chain", "dna_rna_hybrid", ""),
        ("K", "", "nuc", "chain", "dna_rna_hybrid", ""),
        ("H", "R", "nuc", "interface", "dna_rna_hybrid", "rna"),
        ("H", "P", "prot", "interface", "dna_rna_hybrid", "prot"),
        ("P", "K", "nuc", "interface", "prot", "dna_rna_hybrid"),
        ("P", "", "", "chain", "prot", ""),
        ("R", "", "", "chain", "rna", ""),
    ]
    recs = []
    for c1, c2, m2, typ, s1, s2 in rows:
        recs.append(
            {k: "" for k in COLS}
            | {
                "chain_1_id": c1,
                "chain_2_id": c2,
                "type": typ,
                "sub_mol_1_type": s1,
                "sub_mol_2_type": s2,
                "mol_1_type": "prot" if s1 == "prot" else "nuc",
                "mol_2_type": m2 if c2 else "",
                "pdb_id": "1abc",
                "num_tokens": 30,
                "eval_type": "x",
                "cluster_id": f"cl_{c1}{c2}",
            }
        )
    p = os.path.join(d, "idx.csv")
    pd.DataFrame(recs, columns=COLS).to_csv(p, index=False)
    return p


def _units(df):
    return sorted((r.chain_1_id, "" if pd.isna(r.chain_2_id) else r.chain_2_id) for r in df.itertuples())


def test_toy_rule():
    with tempfile.TemporaryDirectory() as d:
        idx = _toy_pkl(d)
        off = _stub(d, None)
        df_off = BaseSingleDataset.read_indices_list(off, idx)
        assert _units(df_off) == sorted([("H", ""), ("K", ""), ("H", "R"), ("H", "P"), ("P", "K"), ("R", "")]), _units(
            df_off
        )
        on = _stub(d, 0.5)
        df_on = BaseSingleDataset.read_indices_list(on, idx)
        assert on.hybrid_ribo_frac == {("1abc", "H"): 0.3, ("1abc", "K"): 0.6}, on.hybrid_ribo_frac
        # H (30% ribo) is no anchor: its chain unit and its protein interface go; H-R stays (R is RNA)
        assert _units(df_on) == sorted([("K", ""), ("H", "R"), ("P", "K"), ("R", "")]), _units(df_on)
        assert on.hybrid_anchor_info["below"] == [("1abc", "H", 0.3)] and on.hybrid_anchor_info["dropped_rows"] == 2
        # the crop's RNA side follows the same rule
        row = df_on[(df_on.chain_1_id == "H") & (df_on.chain_2_id == "R")].iloc[0]
        assert on._rna_anchor_chain_ids(row) == ["R"] and off._rna_anchor_chain_ids(row) == ["H", "R"]
        # 0.6 at threshold 0.6 is kept (>=), at 0.61 not
        assert ("P", "K") in _units(BaseSingleDataset.read_indices_list(_stub(d, 0.6), idx))
        assert ("P", "K") not in _units(BaseSingleDataset.read_indices_list(_stub(d, 0.61), idx))


def test_cluster_weights_follow_the_rule():
    """Toy pool (key on: units K, H-R, P-K, R). Clusters: H and R in cH, K in cK. Every hybrid counted: |cH| = 2
    (H, R), so H-R and R weigh 1/sqrt(2). With the rule H (30% ribo) is no RNA chain: |cH| = 1, H-R takes R's
    cluster, both weigh 1; the K units are unchanged. A rule that keeps every hybrid equals hybrid_is_rna=None."""
    with tempfile.TemporaryDirectory() as d:
        idx = _toy_pkl(d)
        s = _stub(d, 0.5)
        df = BaseSingleDataset.read_indices_list(s, idx)
        cl = os.path.join(d, "clusters.csv")
        pd.DataFrame({"pdb_id": ["1ABC"] * 3, "chain_id": ["H", "R", "K"], "mmseqs_0.900": ["cH", "cH", "cK"]}).to_csv(
            cl, index=False
        )
        w0, diag0 = _rna_anchor_intra_weights(df, _wcfg(cl))
        w1, diag1 = _rna_anchor_intra_weights(df, _wcfg(cl), hybrid_is_rna=s._hybrid_is_rna)
        wt, _ = _rna_anchor_intra_weights(df, _wcfg(cl), hybrid_is_rna=lambda p, c: True)
        unit = [(r.chain_1_id, "" if pd.isna(r.chain_2_id) else r.chain_2_id) for r in df.itertuples()]
        want0 = {("K", ""): 1.0, ("H", "R"): 2**-0.5, ("P", "K"): 1.0, ("R", ""): 2**-0.5}
        want1 = {("K", ""): 1.0, ("H", "R"): 1.0, ("P", "K"): 1.0, ("R", ""): 1.0}
        assert dict(zip(unit, np.round(w0, 6))) == {k: round(v, 6) for k, v in want0.items()}, (unit, w0)
        assert dict(zip(unit, np.round(w1, 6))) == {k: round(v, 6) for k, v in want1.items()}, (unit, w1)
        assert wt == w0 and "hybrid_not_rna_slots" not in diag0 and "hybrid_not_rna_slots=1 " in diag1, (diag0, diag1)


@_NEEDS_DATA
def test_cluster_weights_real_cells():
    """Real pools (key on). The rule must equal relabelling each below-share hybrid chain as DNA in the pool's indices
    (sub_mol type dna: no RNA chain of |C_RNA|) and counting every hybrid; a rule that keeps every hybrid equals None."""
    for cell, (pkl, idx, lst) in CELLS.items():
        s = _stub(pkl, 0.5, lst)
        df = BaseSingleDataset.read_indices_list(s, idx)
        cfg = _wcfg(CLUSTERS[cell])
        w0, _ = _rna_anchor_intra_weights(df, cfg)
        w1, diag = _rna_anchor_intra_weights(df, cfg, hybrid_is_rna=s._hybrid_is_rna)
        wt, _ = _rna_anchor_intra_weights(df, cfg, hybrid_is_rna=lambda p, c: True)
        assert wt == w0, cell
        below = {(p, c) for p, c, _ in s.hybrid_anchor_info["below"]}
        relab = df.copy()
        n_relab = 0
        for k in (1, 2):
            m = (relab[f"sub_mol_{k}_type"] == "dna_rna_hybrid") & np.array(
                [(p, c) in below for p, c in zip(relab.pdb_id, relab[f"chain_{k}_id"])]
            )
            relab.loc[m, f"sub_mol_{k}_type"] = "dna"
            n_relab += int(m.sum())
        wr, _ = _rna_anchor_intra_weights(relab, cfg)
        assert np.allclose(w1, wr, rtol=0, atol=1e-12), cell
        assert f"hybrid_not_rna_slots={n_relab} " in diag, (cell, n_relab, diag[:120])
        changed = np.flatnonzero(~np.isclose(w0, w1))
        assert len(below) == 10 and n_relab > 0 and len(changed) > 0, (cell, len(below), n_relab, len(changed))
        print(
            f"  {cell}: {len(df)} units, {n_relab} unit slots hold a below-share hybrid; weights changed by the rule: "
            f"{len(changed)} units, their share of the cell's mass {np.asarray(w0)[changed].sum() / np.sum(w0):.5f}"
            f" -> {np.asarray(w1)[changed].sum() / np.sum(w1):.5f}"
        )


@pytest.mark.data("train_pdb")
def test_dispatch_passes_the_rule():
    """get_dataloaders hands the cell's _hybrid_is_rna to the weights only when the cell sets the key: core (0.5) yes,
    core without the key no. Pools cut to 6VPC (a below-share hybrid) + 1EHZ via base_info pdb_list."""
    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from nucleo.config import parse_configs
    import nucleo.data.dataloader_rna as dlr

    real = dlr._rna_anchor_intra_weights
    seen = []

    def spy(indices_df, cfg, **kw):
        seen.append(kw.get("hybrid_is_rna"))
        return real(indices_df, cfg, **kw)

    dlr._rna_anchor_intra_weights = spy
    try:
        with tempfile.TemporaryDirectory() as d:
            lst = os.path.join(d, "pdbs.txt")
            open(lst, "w").write("6VPC\n1EHZ\n")
            cell = "train_pdb"
            for want in (True, False):
                seen.clear()
                dc = copy.deepcopy(data_configs)
                if not want:
                    dc[cell]["base_info"].pop("hybrid_anchor_min_ribo_frac")
                c = parse_configs(
                    {**configs_base, "data": dc},
                    f"--data.train_sets {cell} --data.train_sampler.train_sample_weights 1 "
                    f"--data.test_sets none --data.num_dl_workers 0 --data.msa.enable false "
                    f"--data.template.enable_3D false --data.{cell}.base_info.pdb_list {lst}",
                    fill_required_with_null=True,
                )
                dl, _ = dlr.get_dataloaders(c, world_size=1, seed=0)
                base = dl.dataset.datasets[0].base_dataset
                assert len(seen) == 1, (cell, len(seen))
                if want:
                    assert (
                        seen[0] is not None
                        and seen[0].__self__ is base
                        and seen[0].__func__ is BaseSingleDataset._hybrid_is_rna
                        and base.hybrid_anchor_min_ribo_frac == 0.5
                    ), cell
                    assert not seen[0]("6vpc", "D") and seen[0]("6vpc", "D") is False, cell
                else:
                    assert seen[0] is None and getattr(base, "hybrid_anchor_min_ribo_frac", None) is None, cell
    finally:
        dlr._rna_anchor_intra_weights = real


def test_config_validation():
    for bad in (0.0, 1.5, -0.1):
        try:
            BaseSingleDataset(
                mmcif_dir="",
                bioassembly_dict_dir="/x",
                indices_fpath="/x",
                cropping_configs={},
                name="v",
                pdb_list=[],
                hybrid_anchor_min_ribo_frac=bad,
            )
            raise AssertionError(f"{bad} must be refused")
        except ValueError as e:
            assert "hybrid_anchor_min_ribo_frac" in str(e), e


@_NEEDS_DATA
def test_real_cells():
    for cell, (pkl, idx, lst) in CELLS.items():
        off = BaseSingleDataset.read_indices_list(_stub(pkl, None, lst), idx)
        s = _stub(pkl, 0.5, lst)
        on = BaseSingleDataset.read_indices_list(s, idx)
        info = s.hybrid_anchor_info
        below = {(p, c) for p, c, _ in info["below"]}
        assert below == EXPECTED_BELOW[cell], (cell, sorted(below ^ EXPECTED_BELOW[cell]))

        # exactly the rows whose only RNA anchor is a below-threshold hybrid chain are gone
        def only_low_hybrid(r):
            chains = [(r.chain_1_id, r.sub_mol_1_type)] + (
                [(r.chain_2_id, r.sub_mol_2_type)] if r.type != "chain" else []
            )
            return (
                any(t == "dna_rna_hybrid" for _, t in chains)
                and all(t not in ("rna", "modified_rna") for _, t in chains)
                and all((r.pdb_id, c) in below for c, t in chains if t == "dna_rna_hybrid")
            )

        gone = np.array([only_low_hybrid(r) for r in off.itertuples()])
        assert int(gone.sum()) == info["dropped_rows"] == len(off) - len(on), (
            cell,
            int(gone.sum()),
            info["dropped_rows"],
        )
        key = ["pdb_id", "chain_1_id", "chain_2_id", "type"]
        assert Counter(map(tuple, off[~gone][key].fillna("").values.tolist())) == Counter(
            map(tuple, on[key].fillna("").values.tolist())
        ), cell
        print(
            f"  {cell}: {info['hybrid_chains']} hybrid chains in {info['hybrid_pdbs']} PDBs; below 0.5: "
            f"{sorted(below)}; units {len(off)} -> {len(on)} (dropped {info['dropped_rows']} in "
            f"{[p.upper() for p in info['dropped_pdbs']]})"
        )


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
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
