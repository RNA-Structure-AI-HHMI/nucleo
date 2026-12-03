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

"""Config wiring of the release cells: the train_pdb entry carries every loader setting and its paths under
$NUCLEO_DATA_ROOT/train_pdb/; only the release cells exist; the defaults (six-cell mixture, validation sets, overlap
check); base_info exclude_pdb_ids (ids or id files, case-insensitive, CLI comma list through the repo's config parser)
drops PDBs in read_indices_list and warns about ids not in the pool; each cell reads one RNA MSA store (msa.rna); the
eval cells declare their own templates and leak flags; eval_internal dedups identical template copies from GT-free
dup_of columns; the homolog fallback is on in the training cell and both eval cells.
Run: PYTHONPATH=. PYTHONHASHSEED=0 python tests/test_phase4_cells.py
"""

import logging
import os
import sys
import tempfile
import traceback
import unittest

import numpy as np
import pandas as pd

from configs.configs_base import configs as configs_base
from configs.configs_data import (
    DATA_ROOT_DIR,
    DEFAULT_TEST_SETS,
    EVAL_EXTERNAL_DIR,
    EVAL_INTERNAL_DIR,
    EVAL_TEMPLATE_GATE,
    REPO_ROOT,
    TRAIN_PDB_DIR,
    data_configs,
)
from nucleo.config import parse_configs
import nucleo.data.dataloader_rna as dlr
from nucleo.data.per_chain_template_featurizer import PerChainTemplateFeaturizer
from nucleo.data.pipeline.dataset import BaseSingleDataset, get_msa_featurizer

CELLS = ("train_pdb",)
RELEASE_CELLS = {
    "train_pdb",
    "distill_zwd",
    "distill_rfam",
    "distill_openknot_r9",
    "distill_openknotbench",
    "distill_ribonanza2",
    "itt_motif",
    "eval_internal",
    "eval_external",
}
MIXTURE = (
    ["train_pdb", "distill_zwd", "distill_rfam", "distill_openknot_r9", "distill_openknotbench", "distill_ribonanza2"],
    [70.0, 8.0, 9.0, 8.0, 5.0, 20.0],
)
CUR = os.path.join(REPO_ROOT, "configs/resources")
DECIDED = {  # every loader setting of train_pdb
    "random_sample_if_failed": True,
    "reassign_continuous_chain_ids": True,
    "max_n_token": 2048,
    "allowed_mol_types": ["rna", "dna", "protein", "ligand"],
    "require_rna_anchor": True,
    "drop_aid_ligand_anchors": True,
    "collapse_small_pdb_units": True,
    "hybrid_anchor_min_ribo_frac": 0.5,
    "rna_anchored_crop": True,
    "large_pdb_unit_cap": 1.5,
    "method_weights": {"NMR": 0.33},
    "em_resolution_threshold": 8.0,
    "em_low_res_weight": 0.5,
    "template_gate_feature": "local_identity",
    "template_min_similarity": 0.9,
    "template_min_aligned": 25,
    "template_min_aligned_frac": 0.8,
    "template_gt_floor": {
        "lddt30_min": 0.6,
        "tm_min": 0.5,
        "rmsd_max": 5.0,
        "rescue_tm_min": 0.8,
        "rescue_n_common_min": 100,
    },
    "template_dedup_identical": True,
    "template_pool_size": 10,
    "prot_msa_depth_cap_with_rna": 512,
    "template_homolog_fallback": {
        "enabled": True,
        "min_query_len": 150,
        "min_local_identity": 0.7,
        "min_coverage": 0.3,
    },
    "strip_ligand_codes_tsv": os.path.join(CUR, "ligand_strip_codes.tsv"),
    "whitelist_keep_prob": 0.5,
}
EXCLUDE = {"train_pdb": []}
D = TRAIN_PDB_DIR
PATHS = {
    "train_pdb": {
        "bioassembly_dict_dir": f"{D}/train_processed/",
        "indices_fpath": f"{D}/train_processed_indices.csv",
        "pdb_list": f"{D}/train_pdb_ids.txt",
        "templates_dir_mmseqs": f"{D}/templates_mmseqs",
        "pdb_method_tsv": f"{D}/pdb_method.tsv",
        "ion_whitelist_tsv": f"{D}/ion_whitelist.tsv",
        "contact_ss_dir": f"{D}/ss_dssr",
        "chemmap_store": f"{D}/chemmap_store.h5",
        "cluster": f"{D}/cluster_mmseqs.csv",
        "msa": f"{D}/msa",
    },
}
INTERNAL_EVAL_DIR = os.path.join(EVAL_INTERNAL_DIR, "templates_mmseqs")
INTERNAL_RUN_EVAL = "--data.test_sets eval_internal --test_max_n_token 1024 --data.template.enable_3D true"
_NEEDS_INTERNAL = unittest.skipUnless(
    os.path.isfile(os.path.join(INTERNAL_EVAL_DIR, "TAITINTRONRNA_A.hits.tsv")),
    f"the full 33-target eval_internal set not found: {INTERNAL_EVAL_DIR!r} (the public set holds 5 targets)",
)


def _configs(args=""):
    return parse_configs({**configs_base, "data": data_configs}, args, fill_required_with_null=True)


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append((record.levelname, record.getMessage()))


def _raises(exc, fn):
    try:
        fn()
    except exc as e:
        return str(e)
    raise AssertionError(f"expected {exc.__name__}")


# ------------------------------------------------------------------------------------------------ the entries
def test_only_release_cells():
    cells = {k for k, v in data_configs.items() if isinstance(v, dict) and "base_info" in v}
    assert cells == RELEASE_CELLS, cells ^ RELEASE_CELLS
    c = _configs("--data.train_sets rna_train_old_cell --data.test_sets none")
    c.data.num_dl_workers = 0
    assert "no cell" in _raises(ValueError, lambda: dlr.get_dataloaders(c, world_size=1, seed=0))


def test_defaults():
    c = _configs()
    assert list(c.data.train_sets) == MIXTURE[0] and list(c.data.train_sampler.train_sample_weights) == MIXTURE[1]
    internal = os.path.isfile(os.path.join(EVAL_INTERNAL_DIR, "test_processed_indices.csv"))
    assert DEFAULT_TEST_SETS == (["eval_internal"] if internal else []) + ["eval_external"], DEFAULT_TEST_SETS
    assert list(c.data.test_sets) == DEFAULT_TEST_SETS
    assert c.data.overlap_check == "warn" and list(c.data.overlap_check_allow) == []
    root = os.path.join(DATA_ROOT_DIR, "")
    for name in RELEASE_CELLS - {"itt_motif"}:
        bi = data_configs[name]["base_info"]
        for k in (
            "bioassembly_dict_dir",
            "indices_fpath",
            "manifest_tsv_fpath",
            "packed_store",
            "chemmap_store",
            "templates_dir_mmseqs",
        ):
            if bi.get(k):
                assert bi[k].startswith(os.path.join(root, name) + "/"), (name, k, bi[k])


def test_cells_carry_every_decided_key():
    c = _configs()
    for name in CELLS:
        cell = getattr(c.data, name).to_dict()
        bi = cell["base_info"]
        for k, v in DECIDED.items():
            assert bi[k] == v, (name, k, bi[k], v)
        assert list(bi["exclude_pdb_ids"]) == EXCLUDE[name], (name, bi["exclude_pdb_ids"])
        p = PATHS[name]
        for k in (
            "bioassembly_dict_dir",
            "indices_fpath",
            "pdb_list",
            "templates_dir_mmseqs",
            "pdb_method_tsv",
            "ion_whitelist_tsv",
            "contact_ss_dir",
            "chemmap_store",
        ):
            assert bi[k] == p[k], (name, k, bi[k])
        assert "snapshot_link" not in bi and "snapshot_dir" not in bi and "rna_msa_source" not in bi, name
        rw = cell["cluster_based_sample_reweighting"]
        assert rw == {
            "enable": True,
            "cluster_csv_fpath": p["cluster"],
            "pdb_id_col": "pdb_id",
            "chain_id_col": "chain_id",
            "threshold": "mmseqs_0.900",
            "sqrt_cluster_size": True,
            "seq_fallback": True,
            "beta_interface": 1.0,
            "beta_chain": 1.0,
        }, rw
        m = cell["msa"]
        assert set(m) == {"rna", "prot"}, sorted(m)
        assert m["rna"] == {
            "seq_to_pdb_idx_path": f"{p['msa']}/RNA_MSA_seq_to_pdb_idx.json",
            "rna_msa_dir": f"{p['msa']}/RNA_MSA",
        }, m["rna"]
        assert m["prot"] == {
            "pairing_db": "pairing",
            "non_pairing_db": "non_pairing",
            "pdb_mmseqs_dir": f"{p['msa']}/protein_MSA",
            "seq_to_pdb_idx_path": f"{p['msa']}/protein_seq_to_dir.json",
            "indexing_method": "sequence",
        }, m["prot"]
        assert cell["cropping_configs"]["method_weights"] == [0.2, 0.4, 0.4]


def _plain(x):
    """A config value comparable by content (ListValue / GlobalConfigValue have no __eq__)."""
    return {"__type__": type(x).__name__, **vars(x)} if hasattr(x, "__dict__") and not isinstance(x, type) else x


def test_external_eval_cell():
    """eval_external is one cell: EVAL_TEMPLATE_GATE without the dedup (its CSVs carry no dup_of columns), the
    F150 homolog fallback on, no leak, no union / crystal-copy keys, protein MSAs from the cell's own store."""
    bi = data_configs["eval_external"]["base_info"]
    assert bi["templates_dir_mmseqs"] == os.path.join(EVAL_EXTERNAL_DIR, "templates_mmseqs")
    assert (
        bi["template_gate_feature"],
        bi["template_min_similarity"],
        bi["template_min_aligned"],
        bi["template_min_aligned_frac"],
    ) == ("local_identity", 0.9, 25, 0.8)
    assert _plain(bi["template_homolog_fallback"]) == _plain(EVAL_TEMPLATE_GATE["template_homolog_fallback"])
    for k in (
        "templates_source",
        "leak_gt_at_eval",
        "leak_contact_at_eval",
        "leak_atom_template_at_eval",
        "templates_dir_john_tbm2",
        "template_min_similarity_short",
        "template_gate_length_cutoff",
        "template_gt_floor",
        "template_dedup_identical",
        "strip_ligand_codes_tsv",
        "union_of",
        "crystal_copy_variant",
        "crystal_copy_ids",
        "crystal_copy_component",
    ):
        assert k not in bi, k
    assert data_configs["eval_external"]["msa"]["prot"]["pdb_mmseqs_dir"] == os.path.join(
        EVAL_EXTERNAL_DIR, "protein_MSA"
    )


def test_internal_eval_is_mmseqs():
    """eval_internal reads the MMseqs eval templates, with dedup on and no GT floor; the per-run exclude_pdb_ids key
    defaults to none and takes a comma list through the parser."""
    bi = data_configs["eval_internal"]["base_info"]
    assert "rna_test_internal_mmseqs" not in data_configs
    assert bi["templates_dir_mmseqs"] == INTERNAL_EVAL_DIR
    assert bi["template_dedup_identical"] is True
    assert bi["template_homolog_fallback"] == DECIDED["template_homolog_fallback"]  # the homolog fallback at eval
    assert (
        bi["template_gate_feature"],
        bi["template_min_similarity"],
        bi["template_min_aligned"],
        bi["template_min_aligned_frac"],
    ) == ("local_identity", 0.9, 25, 0.8)
    for k in (
        "templates_source",
        "leak_gt_at_eval",
        "leak_contact_at_eval",
        "leak_atom_template_at_eval",
        "templates_dir_john_tbm2",
        "template_min_similarity_short",
        "template_gate_length_cutoff",
        "template_gt_floor",
        "union_of",
    ):
        assert k not in bi, k
    assert list(_configs().data.eval_internal.base_info.exclude_pdb_ids) == []
    c = _configs("--data.eval_internal.base_info.exclude_pdb_ids TPR1E,MOL9")
    assert list(c.data.eval_internal.base_info.exclude_pdb_ids) == ["TPR1E", "MOL9"]


def _internal_run_eval():
    """eval_internal built by get_dataloaders under the launch's eval flags."""
    c = _configs(
        "--data.train_sets distill_openknotbench --data.train_sampler.train_sample_weights 1 "
        "--data.overlap_check warn --data.num_dl_workers 0 " + INTERNAL_RUN_EVAL
    )
    _, tdl = dlr.get_dataloaders(c, world_size=1, seed=0)
    return tdl["eval_internal"].dataset.base_dataset


def _kabsch_rmsd(P, Q):
    P, Q = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(P.T @ Q)
    R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return float(np.sqrt((((R @ P.T).T - Q) ** 2).sum(1).mean()))


@_NEEDS_INTERNAL
def test_internal_eval_dedup_taitintron():
    """The real eval build (launch flags: 33 targets) reads the dedup revision with dedup on, no GT floor, in inference
    mode, with the homolog fallback on. TAITINTRONRNA chain A (609 nt): its gate-passing slots 1-7 are
    47-nt fragments (qcov 0.08), so F150 fires and the homologs (slots 8-40 at local identity 0.7-0.9 covering >= 30%)
    come first; dedup drops slot 10 (8K0P_C, a copy of 8K0P_A) and 12 (8K0Q_C): top 4 = 8, 9, 11, 13 = 9QTJ_1, 8K0P_A,
    8K0Q_A, 8K0R_A. Without F150 the dedup alone gives 1, 3, 4, 5 (slot 2, 8K0S_C, is a coordinate copy of slot 1,
    8K0S_A), and neither gives 1, 2, 3, 4. The dataset item's template features carry exactly the F150 slots, in that
    order, on chain A's tokens."""
    ds = _internal_run_eval()
    frames = ds.indices_list if isinstance(ds.indices_list, list) else [ds.indices_list]
    pdbs = [str(fr["pdb_id"].iloc[0]).upper() for fr in frames]
    assert len(set(pdbs)) == 33 and "TAITINTRONRNA" in pdbs, pdbs
    f = ds.template_featurizer
    assert os.path.realpath(str(f.templates_dir)) == os.path.realpath(INTERNAL_EVAL_DIR)
    assert f.dedup_identical and f.gt_floor is None and f.inference_mode and f.max_templates == 4
    assert f.homolog_fallback == {"min_query_len": 150, "min_local_identity": 0.7, "min_coverage": 0.3}
    h = pd.read_csv(os.path.join(INTERNAL_EVAL_DIR, "TAITINTRONRNA_A.hits.tsv"), sep="\t")
    tid = dict(zip(h.slot, h.template_id))
    assert [tid[k] for k in range(1, 6)] == ["8K0S_A", "8K0S_C", "8T2T_B", "7UIM_B", "7UIN_B"]
    gate = dict(
        templates_dir=f.templates_dir,
        max_templates=4,
        mol_types=f.mol_types,
        inference_mode=True,
        min_similarity=f.min_similarity,
        template_gate_feature=f.gate_feature,
        template_min_aligned=f.min_aligned,
        template_min_aligned_frac=f.min_aligned_frac,
    )
    fed = [t["slot"] for t in f._select_templates(f._read_chain_file("TAITINTRONRNA", "A"))]
    assert fed == [8, 9, 11, 13] and [tid[k] for k in fed] == ["9QTJ_1", "8K0P_A", "8K0Q_A", "8K0R_A"], fed
    nofb = PerChainTemplateFeaturizer(template_dedup_identical=True, **gate)
    gated = nofb._read_chain_file("TAITINTRONRNA", "A")
    assert [t["slot"] for t in gated] == [1, 3, 4, 5, 6, 7], [t["slot"] for t in gated]
    assert [t["slot"] for t in nofb._select_templates(list(gated))] == [1, 3, 4, 5]
    plain = PerChainTemplateFeaturizer(**gate)
    allg = plain._read_chain_file("TAITINTRONRNA", "A")
    assert [t["slot"] for t in allg] == list(range(1, 8))
    assert [t["slot"] for t in plain._select_templates(list(allg))] == [1, 2, 3, 4]
    m = allg[0]["coords_mask"] == 1
    assert m.sum() == 47 and np.array_equal(m, allg[1]["coords_mask"] == 1)
    assert _kabsch_rmsd(allg[0]["coords"][m].astype(np.float64), allg[1]["coords"][m].astype(np.float64)) <= 0.01
    # end to end: the dataset item (eval __getitem__) feeds the F150 slots of chain A; chain B (5 nt) has none
    rec = {}

    class _Rec:
        def __getattr__(self, k):
            return getattr(f, k)

        def __call__(self, **kw):
            rec["kw"], rec["out"] = kw, f(**kw)
            return rec["out"]

    ds.template_featurizer = _Rec()
    try:
        ds[pdbs.index("TAITINTRONRNA")]
    finally:
        ds.template_featurizer = f
    bd, out = rec["kw"]["bioassembly_dict"], rec["out"]
    first = [bd["atom_array"][t.atom_indices[0]] for t in bd["token_array"]]
    chain = np.array([str(a.chain_id) for a in first])
    tgt = (np.array([str(a.auth_asym_id) for a in first]) == "A") & np.isin(
        [str(a.mol_type) for a in first], list(f.mol_types)
    )
    labels = sorted(set(chain[tgt]))
    assert len(labels) == 1, labels
    on = chain == labels[0]
    resid = np.array([int(a.res_id) for a in first])
    tc, tm = np.asarray(out["template_coords"]), np.asarray(out["template_coords_mask"])
    by_slot = {t["slot"]: t for t in f._read_chain_file("TAITINTRONRNA", "A")}
    assert tm.shape[0] == 4 and (tm[:, ~on] == 0).all()
    for j, (k, n) in enumerate(zip(fed, (282, 307, 307, 307))):  # n_aligned of 9QTJ_1, 8K0P_A, 8K0Q_A, 8K0R_A
        t = by_slot[k]
        rows = np.array([t["res_id_to_row"].get(int(r), -1) for r in resid[on]])
        exp = np.array([t["coords_mask"][r] if r >= 0 else 0 for r in rows])
        assert exp.sum() == n and np.array_equal(tm[j][on].astype(int), exp.astype(int)), (j, k)
        assert np.allclose(tc[j][on][exp > 0], t["coords"][rows[exp > 0]], atol=1e-4), (j, k)
    print("  TAITINTRONRNA: eval slots 9QTJ_1, 8K0P_A, 8K0Q_A, 8K0R_A (F150; 8K0P_C / 8K0Q_C dropped as copies)")


# ------------------------------------------------------------------------------------------------ exclude_pdb_ids
def _toy_indices(d):
    rows = []
    for pdb, n in (("1abc", 3), ("10zt", 2), ("11ag", 1), ("2xyz", 2)):
        for _ in range(n):
            rows.append(
                {
                    "pdb_id": pdb,
                    "type": "chain",
                    "mol_1_type": "nuc",
                    "mol_2_type": "",
                    "sub_mol_1_type": "rna",
                    "sub_mol_2_type": "",
                    "chain_1_id": "A",
                    "chain_2_id": "",
                    "cluster_1_id": "GGG",
                    "cluster_2_id": "",
                    "num_tokens": "50",
                    "eval_type": "intra_rna",
                }
            )
    p = os.path.join(d, "indices.csv")
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def _toy_dataset(d, **kw):
    return BaseSingleDataset(
        mmcif_dir="",
        bioassembly_dict_dir=None,
        indices_fpath=_toy_indices(d),
        cropping_configs={},
        name="toy",
        pdb_list=[],
        **kw,
    )


def test_exclude_pdb_ids_toy():
    cap = _Capture()
    logging.getLogger().addHandler(cap)
    # set the dataset logger to INFO so the test captures the expected record (an earlier import may raise the level)
    ds_log = logging.getLogger("nucleo.data.pipeline.dataset")
    level = ds_log.level
    ds_log.setLevel(logging.INFO)
    try:
        with tempfile.TemporaryDirectory() as d:
            base = _toy_dataset(d)
            assert len(base.indices_list) == 8 and base.exclude_info is None
            for off in (None, [], ""):
                ds = _toy_dataset(d, exclude_pdb_ids=off)
                assert ds.exclude_pdb_ids is None and ds.indices_list.equals(base.indices_list), off
            cap.lines.clear()
            ds = _toy_dataset(d, exclude_pdb_ids=["10ZT", "11ag", "9NOT"])
            assert set(ds.indices_list.pdb_id) == {"1abc", "2xyz"} and len(ds.indices_list) == 5
            assert ds.exclude_info == {
                "requested": ["10zt", "11ag", "9not"],
                "removed_pdbs": ["10zt", "11ag"],
                "removed_rows": 3,
                "not_in_pool": ["9not"],
            }, ds.exclude_info
            assert any(l == "INFO" and "removed 3 rows / 2 PDBs" in m for l, m in cap.lines), cap.lines
            assert any(
                l == "WARNING" and "1 of 3 ids are not in this cell's pool" in m and "9NOT" in m for l, m in cap.lines
            ), cap.lines
            f = os.path.join(d, "ids.txt")
            open(f, "w").write("# duplicates\n10zt 11AG\n\n2XYZ  # trailing comment\n")
            ds = _toy_dataset(d, exclude_pdb_ids=[f])
            assert set(ds.indices_list.pdb_id) == {"1abc"} and ds.exclude_info["not_in_pool"] == []
            assert set(_toy_dataset(d, exclude_pdb_ids=f).indices_list.pdb_id) == {"1abc"}  # a bare path string
            ds = _toy_dataset(d, exclude_pdb_ids=[f, "1ABC"])
            assert len(ds.indices_list) == 0
            assert "exclude_pdb_ids file not found" in _raises(
                FileNotFoundError, lambda: _toy_dataset(d, exclude_pdb_ids=[os.path.join(d, "nope.txt")])
            )
    finally:
        logging.getLogger().removeHandler(cap)
        ds_log.setLevel(level)


def test_exclude_pdb_ids_cli_override():
    """The repo's config parser (nucleo.config.parse_configs, as train_rna.py runs it) turns a comma list into a
    list; '[]' / none clear it; the default is EXCLUDE. The same for the other per-run switches of the cell."""
    for name in CELLS:
        key = f"--data.{name}.base_info"
        assert list(_configs().data[name].base_info.exclude_pdb_ids) == EXCLUDE[name]
        c = _configs(f"{key}.exclude_pdb_ids 10ZT,10zu,11AG,11EH")
        assert list(c.data[name].base_info.exclude_pdb_ids) == ["10ZT", "10zu", "11AG", "11EH"]
        for clear in ("[]", "none"):
            assert list(_configs(f"{key}.exclude_pdb_ids {clear}").data[name].base_info.exclude_pdb_ids) == []
        c = _configs(f"{key}.exclude_pdb_ids /some/dir/ids.txt,10ZT")
        assert list(c.data[name].base_info.exclude_pdb_ids) == ["/some/dir/ids.txt", "10ZT"]
    # the parsed value reaches BaseSingleDataset as a plain list (to_dict, as _build_complex_dataset passes it)
    c = _configs("--data.train_pdb.base_info.exclude_pdb_ids 10zt,2XYZ")
    bi = c.data.train_pdb.to_dict()["base_info"]
    with tempfile.TemporaryDirectory() as d:
        ds = _toy_dataset(d, exclude_pdb_ids=bi["exclude_pdb_ids"])
        assert set(ds.indices_list.pdb_id) == {"1abc", "11ag"}


# ------------------------------------------------------------------------------------------------ MSA store
def test_rna_msa_store():
    c = _configs()
    core = c.data.train_pdb
    if os.path.isdir(core.msa.rna.rna_msa_dir) and os.path.isdir(core.msa.prot.pdb_mmseqs_dir):
        f = get_msa_featurizer(c, "train_pdb", "train")
        assert f.rna_mgr.raw_paths == [core.msa.rna.rna_msa_dir], f.rna_mgr.raw_paths
        assert f.prot_mgr.raw_paths == [core.msa.prot.pdb_mmseqs_dir]
    # a declared store must exist (protein MSAs off, so only the RNA store is checked)
    c.data.msa.enable = False
    core.msa.rna.rna_msa_dir = "/nonexistent/RNA_MSA"
    assert "declared msa.rna." in _raises(FileNotFoundError, lambda: get_msa_featurizer(c, "train_pdb", "train"))
    # MSAs off: no store is read, so nothing is checked
    c.data.msa.enable_rna_msa = False
    assert get_msa_featurizer(c, "train_pdb", "train") is None


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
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
