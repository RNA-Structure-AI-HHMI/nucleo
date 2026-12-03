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

"""Protein MSA depth cap when the crop holds RNA (base_info prot_msa_depth_cap_with_rna; None = no cap).

With protein MSAs on, protein depth sets the merged row count and the RNA columns of protein-only rows repeat the
RNA query, so a deep protein MSA buries the RNA's own rows. The cap keeps at most N rows of each protein's unpaired MSA
and of the paired block, only when >=1 RNA chain is in the crop; the RNA's real rows and the profiles stay. Also:
a dataset's own msa block that declares a missing path is a hard error. Uses the rna_pdb_core stores.
Run: PYTHONPATH=. python tests/test_msa_prot_depth_cap.py
"""

import copy
import gzip
import os
import unittest

import numpy as np

from configs.configs_data import DATA_ROOT_DIR
from nucleo.data.pipeline.data_pipeline import DataPipeline
from nucleo.data.pipeline.dataset import get_msa_featurizer
from nucleo.utils.file_io import load_pickle

ROOT = os.path.join(DATA_ROOT_DIR, "rna_pdb_core")
_NEEDS_DATA = unittest.skipUnless(os.path.isdir(ROOT), f"rna_pdb_core store not found: {ROOT!r} (set NUCLEO_DATA_ROOT)")
BLOCK = {
    "rna": {
        "seq_to_pdb_idx_path": f"{ROOT}/RNA_MSA_seq_to_pdb_idx.json",
        "rna_msa_dir": f"{ROOT}/RNA_MSA",
        "indexing_method": "sequence",
    },
    "prot": {
        "pairing_db": "pairing",
        "non_pairing_db": "non_pairing",
        "pdb_mmseqs_dir": f"{ROOT}/protein_MSA",
        "seq_to_pdb_idx_path": f"{ROOT}/protein_seq_to_dir.json",
        "indexing_method": "sequence",
    },
}
GLOBAL = {
    "enable": True,
    "enable_rna_msa": True,
    "explicit_dropout": 0.0,
    "prot": dict(BLOCK["prot"]),
    "rna": dict(BLOCK["rna"]),
}


def _featurizer(cap=None, block=None, glob=None):
    base_info = {} if cap is None else {"prot_msa_depth_cap_with_rna": cap}
    cfg = {"data": {"msa": copy.deepcopy(glob or GLOBAL), "x": {"msa": block or BLOCK, "base_info": base_info}}}
    return get_msa_featurizer(cfg, "x", "train")


def _load(pid):
    with gzip.open(f"{ROOT}/train_processed/{pid}.pkl.gz") as fh:
        d = load_pickle(fh)
    return d, dict(DataPipeline.get_label_entity_id_to_asym_id_int(d["atom_array"]))


def _rna_real_rows(f, d, eid, ent):
    ca = d["atom_array"][d["token_array"].get_annotation("centre_atom_index")]
    cols = np.where(ca.asym_id_int == sorted(ent[eid])[0])[0]
    m = f["msa"][:, cols]
    return int((~(m == m[0][None]).all(1)).sum()), int(m.shape[0])


@_NEEDS_DATA
def test_cap_bounds_protein_rows_keeps_rna_rows():
    for pid, rna_eid in (("8d2k", "2"), ("8rkt", "1")):  # 1 protein (no pairing); 3 proteins (paired block)
        d, ent = _load(pid)
        f0 = _featurizer().make_msa_features(bioassembly_dict=d, selected_indices=None, entity_to_asym_id_int=ent)
        f1 = _featurizer(256).make_msa_features(bioassembly_dict=d, selected_indices=None, entity_to_asym_id_int=ent)
        assert int(f0["prot_unpair_num_alignments"]) > 256  # the cap binds on these entries
        assert int(f1["prot_unpair_num_alignments"]) == 256 and int(f1["prot_pair_num_alignments"]) <= 256
        real0, rows0 = _rna_real_rows(f0, d, rna_eid, ent)
        real1, rows1 = _rna_real_rows(f1, d, rna_eid, ent)
        assert real0 == real1 > 0 and rows1 <= 512 < rows0, (pid, real0, real1, rows0, rows1)
        assert np.array_equal(f0["profile"], f1["profile"])  # profiles still come from the full MSAs


@_NEEDS_DATA
def test_no_rna_in_crop_no_cap():
    d, ent = _load("8d2k")
    ca = d["atom_array"][d["token_array"].get_annotation("centre_atom_index")]
    prot = np.where(ca.mol_type == "protein")[0]
    f0 = _featurizer().make_msa_features(bioassembly_dict=d, selected_indices=prot, entity_to_asym_id_int=ent)
    f1 = _featurizer(256).make_msa_features(bioassembly_dict=d, selected_indices=prot, entity_to_asym_id_int=ent)
    assert f0["msa"].shape[0] > 256 and all(np.array_equal(f0[k], f1[k]) for k in f0)


@_NEEDS_DATA
def test_default_is_uncapped():
    assert _featurizer().prot_depth_cap_with_rna is None
    assert _featurizer(512).prot_depth_cap_with_rna == 512
    glob = {**copy.deepcopy(GLOBAL), "prot_msa_depth_cap_with_rna": 1024}
    assert _featurizer(glob=glob).prot_depth_cap_with_rna == 1024  # global default, base_info wins over it
    assert _featurizer(256, glob=glob).prot_depth_cap_with_rna == 256


@_NEEDS_DATA
def test_declared_missing_path_raises():
    for kind, key in (
        ("rna", "seq_to_pdb_idx_path"),
        ("rna", "rna_msa_dir"),
        ("prot", "seq_to_pdb_idx_path"),
        ("prot", "pdb_mmseqs_dir"),
    ):
        block = copy.deepcopy(BLOCK)
        block[kind][key] = "/nonexistent/x"
        try:
            _featurizer(block=block)
        except FileNotFoundError as e:
            assert key in str(e)
        else:
            raise AssertionError(f"no error for missing msa.{kind}.{key}")
    # a disabled MSA type is not checked; an inherited global default only warns and leaves the index empty
    block = copy.deepcopy(BLOCK)
    block["prot"]["seq_to_pdb_idx_path"] = "/nonexistent/x"
    _featurizer(block=block, glob={**copy.deepcopy(GLOBAL), "enable": False})
    glob = copy.deepcopy(GLOBAL)
    glob["prot"]["seq_to_pdb_idx_path"] = "/nonexistent/x"
    _featurizer(block={"rna": BLOCK["rna"]}, glob=glob)


if __name__ == "__main__":
    test_cap_bounds_protein_rows_keeps_rna_rows()
    test_no_rna_in_crop_no_cap()
    test_default_is_uncapped()
    test_declared_missing_path_raises()
    print("OK")
