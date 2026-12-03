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

"""nucleo/data/chemmap_store.py on a synthetic store: position lookup, nucleotide check, clipping, keep flags, slots."""

import h5py
import numpy as np

from nucleo.data.chemmap_store import ChemmapStore


def _store(path):
    with h5py.File(path, "w") as h:
        p1d = np.array([[0.1, 2.0], [np.nan, 0.5], [0.3, -0.2], [0.9, 0.8]], np.float32)  # design of 4
        p2d = np.full((4, 4, 3), 7.0, np.float32)
        p2d[0, 1] = [1.0, -9.0, np.nan]
        h["designs/d0/p1d"] = p1d
        h["designs/d0/p2d"] = p2d.astype(np.float16)
        g = h.create_group("items/core")
        g["keys"] = np.array([b"1ABC|A", b"1ABC|B"])
        g["did"] = np.array([b"d0", b"d0"])
        g["off"] = np.array([0, 3, 5])
        g["pos"] = np.array([12, 10, 11, 1, 2])  # res_ids, unsorted for item 0
        g["didx"] = np.array([2, 0, 1, 0, 1])
        g["seq"] = np.frombuffer(b"CGAGG", np.uint8)
        g["keep1d"] = np.array([[True, True], [False, True]])
        g["keep2d"] = np.array([[True, True, True], [False, False, False]])


def test_store_v2_slots(tmp_path):
    p = str(tmp_path / "s2.h5")
    _store(p)
    with h5py.File(p, "a") as h:
        h.attrs["slot1d"], h.attrs["slot2d"] = [0, 1], [2, 3, 6]
    p1d, m1d, p2d, m2d, nf = ChemmapStore(p, "core").profiles("1ABC|A", [11, 99, 10, 12], letters=list("AXGC"))
    assert p2d[2, 0, 2] == 1.0 and p2d[2, 0, 3] == -5.0 and m2d[:, :, 4:6].sum() == 0 and m2d[:, :, 2].sum() > 0


def test_store(tmp_path):
    p = str(tmp_path / "s.h5")
    _store(p)
    s = ChemmapStore(p, "core")
    # item A: res_ids 10, 11, 12 -> design 0, 1, 2; tokens in a crop: 11, 99 (unannotated), 10, 12
    r = s.profiles("1ABC|A", [11, 99, 10, 12], letters=list("AXGC"))
    p1d, m1d, p2d, m2d, nf = r
    assert nf == 3
    assert np.allclose(p1d[0, :2], [0.0, 0.5]) and m1d[0, 0] == 0 and m1d[0, 1] == 1  # NaN DMS masked
    assert m1d[1].sum() == 0  # unannotated token
    assert np.allclose(p1d[2, :2], [0.1, 1.0])  # 2A3 clipped to 1
    assert np.allclose(p1d[3, :2], [0.3, 0.0])  # -0.2 clipped to 0
    assert p2d.shape == (4, 4, 7) and m2d[:, :, :4].sum() == 0
    assert p2d[2, 0, 4] == 1.0 and p2d[2, 0, 5] == -5.0 and m2d[2, 0, 6] == 0  # design (0,1) = tokens (2,0)
    assert p2d[0, 3, 4] == 5.0  # 7 clipped to 5
    # nucleotide mismatch on one token -> that token is not filled
    r = s.profiles("1ABC|A", [10, 11], letters=list("GU"))
    assert r[4] == 1 and r[1][1].sum() == 0
    # item B: only 2A3 kept, no 2D
    p1d, m1d, p2d, m2d, nf = s.profiles("1ABC|B", [1, 2], letters=list("GG"))
    assert m1d[:, 0].sum() == 0 and m1d[:, 1].sum() == 2 and p2d is None
    assert s.profiles("9XYZ|A", [1]) is None


def test_clip1d_false_keeps_values(tmp_path):
    p = str(tmp_path / "s.h5")
    _store(p)
    s = ChemmapStore(p, "core")
    tok, letters = [11, 99, 10, 12], list("AXGC")
    p1d, m1d, p2d, m2d, nf = s.profiles("1ABC|A", tok, letters=letters, clip1d=False)
    assert np.allclose(p1d[:, :2], [[0.0, 0.5], [0.0, 0.0], [0.1, 2.0], [0.3, -0.2]])
    ref = s.profiles("1ABC|A", tok, letters=letters)
    assert np.array_equal(m1d, ref[1]) and nf == ref[4] and np.array_equal(p2d, ref[2])  # 2D still clipped
    p1d, m1d = s.profiles("1ABC|B", [1, 2], letters=list("GG"), clip1d=False, want_2d=False)[:2]
    assert m1d[:, 0].sum() == 0 and p1d[:, 0].sum() == 0  # an unkept channel stays empty


class _Base:
    name = "train_pdb"
    indices_list = []


def test_chemmap_off_never_opens_the_store(tmp_path):
    """Training with chemical mapping off must run on a data root without chemmap_store.h5: the train adapter opens the store only when 1D or 2D chemical mapping is on."""
    import pytest

    from nucleo.data.dataloader_rna import BaseSingleDatasetTrainAdapter

    missing = str(tmp_path / "chemmap_store.h5")
    off = BaseSingleDatasetTrainAdapter(_Base(), False, False, chemmap_store=missing, chemmap_store_cell="core")
    assert off.chemmap_store is None
    with pytest.raises((FileNotFoundError, OSError)):
        BaseSingleDatasetTrainAdapter(_Base(), True, False, chemmap_store=missing, chemmap_store_cell="core")
