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

"""The two adapters for data written before the package rename, without real data: load_pickle reads classes recorded
under protenix.* from nucleo.*, and store_cell picks a chemmap store's group (the release cell name when the store has
it, else the name the store was built under)."""

import io
import pickle

import h5py

from nucleo.data.dataset_rna import STORE_CELL, store_cell
from nucleo.data.tokenizer import Token, TokenArray
from nucleo.utils.file_io import load_pickle


def test_load_pickle_reads_pre_rename_classes():
    data = pickle.dumps({"token_array": TokenArray([Token(7)])}, protocol=0)  # text opcodes: no length prefixes
    assert b"nucleo.data.tokenizer" in data
    old = data.replace(b"nucleo.data.tokenizer", b"protenix.data.tokenizer")  # as the published pkls record it
    got = load_pickle(io.BytesIO(old))["token_array"]
    assert isinstance(got, TokenArray) and got.tokens[0].value == 7
    assert load_pickle(io.BytesIO(data))["token_array"].tokens[0].value == 7


def test_store_cell_prefers_the_release_name(tmp_path):
    cell = "distill_zwd"
    old_store, new_store = tmp_path / "old.h5", tmp_path / "new.h5"
    with h5py.File(old_store, "w") as f:
        f.create_group(f"items/{STORE_CELL[cell]}")
    with h5py.File(new_store, "w") as f:
        f.create_group(f"items/{cell}")
        f.create_group(f"items/{STORE_CELL[cell]}")
    assert store_cell(old_store, cell) == STORE_CELL[cell]
    assert store_cell(new_store, cell) == cell
    assert store_cell(old_store, "train_pdb") == "train_pdb"
