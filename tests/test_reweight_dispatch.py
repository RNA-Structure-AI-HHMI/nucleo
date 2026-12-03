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

"""Cluster reweighting is dispatched on the dataset's config, not on a hard-coded name tuple (dataloader_rna).

An enabled cluster_based_sample_reweighting block with a cluster_csv_fpath selects the anchored weights for any name, and
an enabled block that no path consumes raises. Declared-but-missing template dirs / MSA paths also raise at
construction. Label-quality keys (method_weights, EM rule, pdb_method_tsv) reach the anchored weights and raise on a
cell that does not use them. Builds a small train cell through get_dataloaders: train_pdb restricted to a few
PDB entries (pdb_list), with no reweighting or label-quality keys unless a test adds them.
Run: PYTHONPATH=. python tests/test_reweight_dispatch.py
"""

import copy
import os
import tempfile

from ml_collections import ConfigDict
import pytest

from configs.configs_base import configs as configs_base
from configs.configs_data import data_configs
from nucleo.config import parse_configs
from nucleo.data.dataloader_rna import _rna_anchor_intra_weights, get_dataloaders

CELL = "train_pdb"
SETS = [CELL]
CLUSTERS = data_configs[CELL]["cluster_based_sample_reweighting"]["cluster_csv_fpath"]
N_PDB = 40
_WEIGHT_KEYS = (
    "collapse_small_pdb_units",
    "large_pdb_unit_cap",
    "method_weights",
    "em_resolution_threshold",
    "em_low_res_weight",
    "pdb_method_tsv",
)
_TMP = tempfile.mkdtemp(prefix="test_reweight_dispatch_")


def _toy(dc):
    """The core cell on its first N_PDB PDB entries, no reweighting block or weight keys (uniform within the cell)."""
    c = dc[CELL]
    with open(c["base_info"]["pdb_list"]) as fh:
        ids = [x.strip() for x in fh if x.strip()][:N_PDB]
    path = os.path.join(_TMP, "pdb_list.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(ids) + "\n")
    c["base_info"]["pdb_list"] = path
    for k in _WEIGHT_KEYS:
        c["base_info"].pop(k, None)
    c["cluster_based_sample_reweighting"] = {"enable": False}


def _weights(edit=None, enable_3D=False):
    dc = copy.deepcopy(data_configs)
    _toy(dc)
    if edit:
        edit(dc)
    configs = parse_configs({**configs_base, "data": dc}, "", fill_required_with_null=True)
    configs.data.train_sets = list(SETS)
    configs.data.test_sets = []
    configs.data.train_sampler.train_sample_weights = [1.0] * len(SETS)
    configs.data.num_dl_workers = 0
    configs.data.template.enable_3D = enable_3D
    train_dl, _ = get_dataloaders(configs, world_size=1, seed=0)
    ds = train_dl.dataset
    return dict(zip(ds.dataset_names, ds.datapoint_weights)), dict(zip(ds.dataset_names, ds.datasets))


def _block(**kw):
    return {
        "enable": True,
        "cluster_csv_fpath": CLUSTERS,
        "pdb_id_col": "pdb_id",
        "chain_id_col": "chain_id",
        "threshold": "mmseqs_0.900",
        "sqrt_cluster_size": True,
        "seq_fallback": True,
        "beta_interface": 1.0,
        "beta_chain": 1.0,
        **kw,
    }


def _raises(exc, fn):
    try:
        fn()
    except exc as e:
        return str(e)
    raise AssertionError(f"expected {exc.__name__}")


@pytest.mark.data("train_pdb")
def test_no_block_is_uniform():
    w, ds = _weights()
    for name in SETS:
        n = len(ds[name])
        assert w[name] == [1.0 / n] * n, name


@pytest.mark.data("train_pdb")
def test_any_name_with_a_cluster_block_gets_anchored_weights():
    def edit(dc):
        dc[CELL]["cluster_based_sample_reweighting"] = _block()

    w, ds = _weights(edit)
    expect, _ = _rna_anchor_intra_weights(ds[CELL].base_dataset.indices_list, ConfigDict(_block()))
    assert w[CELL] == expect and len(set(expect)) > 1


@pytest.mark.data("train_pdb")
def test_collapse_key_is_plumbed():
    def edit(dc):
        dc[CELL]["cluster_based_sample_reweighting"] = _block()
        dc[CELL]["base_info"]["collapse_small_pdb_units"] = True

    w, ds = _weights(edit)
    idx = ds[CELL].base_dataset.indices_list
    crop = ds[CELL].base_dataset.cropping_configs["crop_size"]
    expect, _ = _rna_anchor_intra_weights(idx, ConfigDict(_block()), collapse_crop_size=int(crop))
    assert w[CELL] == expect and int(crop) > 0


@pytest.mark.data("train_pdb")
def test_large_pdb_cap_key_is_plumbed():
    def edit(dc):
        dc[CELL]["cluster_based_sample_reweighting"] = _block()
        dc[CELL]["base_info"]["collapse_small_pdb_units"] = True
        dc[CELL]["base_info"]["large_pdb_unit_cap"] = 1

    w, ds = _weights(edit)
    idx = ds[CELL].base_dataset.indices_list
    crop = int(ds[CELL].base_dataset.cropping_configs["crop_size"])
    expect, diag = _rna_anchor_intra_weights(idx, ConfigDict(_block()), collapse_crop_size=crop, large_pdb_unit_cap=1)
    collapse_only, _ = _rna_anchor_intra_weights(idx, ConfigDict(_block()), collapse_crop_size=crop)
    assert w[CELL] == expect and expect != collapse_only, diag


@pytest.mark.data("train_pdb")
def test_quality_keys_are_plumbed():
    import pandas as pd

    with tempfile.TemporaryDirectory() as d:
        tsv = os.path.join(d, "methods.tsv")
        _, ds = _weights()
        pdbs = sorted(ds[CELL].base_dataset.indices_list["pdb_id"].str.upper().unique())
        pd.DataFrame({"pdb_id": pdbs, "method": ["NMR" if i % 2 else "EM" for i in range(len(pdbs))]}).to_csv(
            tsv, sep="\t", index=False
        )
        # threshold below -1 so the EM rule fires whatever resolution the indices carry
        quality = {
            "method_weights": {"NMR": 0.5},
            "em_resolution_threshold": -10.0,
            "em_low_res_weight": 0.25,
            "pdb_method_tsv": tsv,
        }

        def edit(dc):
            dc[CELL]["cluster_based_sample_reweighting"] = _block()
            dc[CELL]["base_info"].update(collapse_small_pdb_units=True, large_pdb_unit_cap=1.5, **quality)

        w, ds = _weights(edit)
        idx = ds[CELL].base_dataset.indices_list
        crop = int(ds[CELL].base_dataset.cropping_configs["crop_size"])
        expect, diag = _rna_anchor_intra_weights(
            idx, ConfigDict(_block()), collapse_crop_size=crop, large_pdb_unit_cap=1.5, **quality
        )
        plain, _ = _rna_anchor_intra_weights(idx, ConfigDict(_block()), collapse_crop_size=crop, large_pdb_unit_cap=1.5)
        assert w[CELL] == expect and expect != plain, diag
        assert "method_scaled_pdbs=0 " not in diag and "em_lowres_pdbs=0 " not in diag, diag

        def missing(dc):
            edit(dc)
            dc[CELL]["base_info"]["pdb_method_tsv"] = os.path.join(d, "nope.tsv")

        assert "declared pdb_method_tsv" in _raises(FileNotFoundError, lambda: _weights(missing))

        def not_anchored(dc):
            dc[CELL]["base_info"].update(method_weights={"NMR": 0.5}, pdb_method_tsv=tsv)

        assert "only the RNA-anchored" in _raises(ValueError, lambda: _weights(not_anchored))


@pytest.mark.data("train_pdb")
def test_enabled_block_nobody_consumes_raises():
    def edit(dc):
        dc[CELL]["cluster_based_sample_reweighting"] = {"enable": True, "column_name": "x"}

    assert "no reweighting path consumes it" in _raises(ValueError, lambda: _weights(edit))

    def edit_off(dc):
        dc[CELL]["cluster_based_sample_reweighting"] = {"enable": False}

    _weights(edit_off)  # a disabled block is fine


@pytest.mark.data("train_pdb")
def test_declared_missing_paths_raise():
    def bad_tpl(dc):
        # declare a template dir that does not exist (GT floor off, so the dir check is the one that fires)
        dc[CELL]["base_info"].update(templates_dir_mmseqs="/nonexistent/templates")
        dc[CELL]["base_info"].pop("template_gt_floor", None)

    assert "declared template dir" in _raises(FileNotFoundError, lambda: _weights(bad_tpl, enable_3D=True))
    _weights(bad_tpl, enable_3D=False)  # token templates off: the dir is never read

    def bad_msa(dc):
        dc[CELL]["msa"]["rna"]["seq_to_pdb_idx_path"] = "/nonexistent/idx.json"

    assert "msa.rna.seq_to_pdb_idx_path" in _raises(FileNotFoundError, lambda: _weights(bad_msa))


if __name__ == "__main__":
    test_no_block_is_uniform()
    test_any_name_with_a_cluster_block_gets_anchored_weights()
    test_collapse_key_is_plumbed()
    test_large_pdb_cap_key_is_plumbed()
    test_quality_keys_are_plumbed()
    test_enabled_block_nobody_consumes_raises()
    test_declared_missing_paths_raise()
    print("OK")
