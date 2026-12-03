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

"""Per-item chemical-mapping annotations (docs/datasets.md, section 5).

HDF5 layout:
  designs/<did>/p1d  [L, 2]    WT_DMS, WT_2A3 (normalised reactivity, NaN = no data)
  designs/<did>/p2d  [L, L, 3] three 2D channels in the slots of attrs slot2d (optional)
  attrs slot1d / slot2d: the canonical slots of p1d / p2d. v2 (chemmap_store_v2.h5): 2D = epPCR_DMS_cov2d,
    epPCR_2A3_cov2d (corrected libraries' M2-seq), MOHCA_Asc -> slots 2, 3, 6. v1 (no attrs): M2_comp DMS / 2A3
    Z-scores and MOHCA -> slots 4, 5, 6.
  items/<cell>/{keys, did, off, pos, didx, seq, keep1d, keep2d}
    item k covers rows off[k]:off[k+1] of pos (PDB chains: res_id; distillation items: 0-based position), didx (the
    design position) and seq (the item's nucleotide there); keep1d [n, 2] / keep2d [n, 3] are the per-item channel
    flags (signal-to-noise >= 1 and the profile supports the item's 3D structure).
Profiles come out in the canonical Nucleo slots: 1D 0 = WT_DMS, 1 = WT_2A3; 2D per the store's slot2d.
1D is clipped to [0, 1], 2D to [-5, 5]; NaN or unkept channels are masked.
"""

import os

import h5py
import numpy as np

SLOT1D_V1 = (0, 1)
SLOT2D_V1 = (4, 5, 6)


class ChemmapStore:
    """The chemical-mapping profiles of one training set, read from a store in the layout above.

    The item index of `cell` (positions, design positions, nucleotides, channel flags) is read once at construction
    and sorted by position within each item. Profiles are read from the HDF5 file on demand, through one file handle
    per process, so DataLoader workers can share a store.
    """

    def __init__(self, path: str, cell: str):
        self.path = path
        self._f, self._pid = None, None
        with h5py.File(path, "r") as f:
            self.slot1d = tuple(int(x) for x in f.attrs.get("slot1d", SLOT1D_V1))
            self.slot2d = tuple(int(x) for x in f.attrs.get("slot2d", SLOT2D_V1))
            g = f[f"items/{cell}"]
            keys = [k.decode() for k in g["keys"][()]]
            did = [d.decode() for d in g["did"][()]]
            off, pos, didx = g["off"][()], g["pos"][()], g["didx"][()]
            seq = g["seq"][()].tobytes().decode()
            k1, k2 = g["keep1d"][()].astype(bool), g["keep2d"][()].astype(bool)
        order = [
            np.argsort(pos[int(off[i]) : int(off[i + 1])], kind="stable") + int(off[i])
            for i in range(len(keys))
        ]
        order = np.concatenate(order) if order else np.zeros(0, np.int64)
        self.pos, self.didx = (
            pos[order].astype(np.int64),
            didx[order].astype(np.int64),
        )  # sorted by pos within item
        self.seq = np.frombuffer(seq.encode(), np.uint8)[order]
        self.items = {
            key: (did[i], int(off[i]), int(off[i + 1]), k1[i], k2[i])
            for i, key in enumerate(keys)
        }

    def _file(self):
        if (
            self._f is None or self._pid != os.getpid()
        ):  # one handle per DataLoader worker
            self._f, self._pid = h5py.File(self.path, "r"), os.getpid()
        return self._f

    def profiles(
        self,
        key,
        positions,
        letters=None,
        c_out_1D=10,
        c_out_2D=7,
        want_2d=True,
        clip1d=True,
    ):
        """positions: the item positions of n tokens (res_id or 0-based index). letters: the tokens' nucleotides; a
        token whose nucleotide differs from the annotated one is not filled. -> (p1d [n,c1], m1d, p2d [n,n,c2] | None,
        m2d | None, n_filled) or None if the item has no annotation. The 1D values are clipped to [0, 1]; clip1d False
        returns them unclipped (packing)."""
        it = self.items.get(key)
        if it is None:
            return None
        did, s, e, k1, k2 = it
        n = len(positions)
        positions = np.asarray(positions, np.int64)
        ps = self.pos[s:e]
        j = np.clip(np.searchsorted(ps, positions), 0, max(e - s - 1, 0))
        hit = ps[j] == positions
        if letters is not None:
            hit &= self.seq[s:e][j] == np.frombuffer(
                "".join(letters).encode(), np.uint8
            )
        tok = np.nonzero(hit)[0]
        if not len(tok):
            return None
        dpos = self.didx[s:e][j[tok]]
        g = self._file()[f"designs/{did}"]
        p1d = np.zeros((n, c_out_1D), np.float32)
        m1d = np.zeros((n, c_out_1D), np.int32)
        src = g["p1d"][()].astype(np.float32)[dpos]
        for c, slot in enumerate(self.slot1d):
            if k1[c]:
                v = src[:, c]
                ok = np.isfinite(v)
                v = v[ok]
                p1d[tok[ok], slot] = np.clip(v, 0.0, 1.0) if clip1d else v
                m1d[tok[ok], slot] = 1
        p2d = m2d = None
        if want_2d and k2.any() and "p2d" in g:
            p2d = np.zeros((n, n, c_out_2D), np.float16)
            m2d = np.zeros((n, n, c_out_2D), np.int8)
            src2 = g["p2d"][()][np.ix_(dpos, dpos)].astype(np.float32)
            ii, jj = np.ix_(tok, tok)
            for c, slot in enumerate(self.slot2d):
                if k2[c]:
                    v = src2[:, :, c]
                    ok = np.isfinite(v)
                    p2d[ii, jj, slot] = np.where(ok, np.clip(v, -5.0, 5.0), 0.0)
                    m2d[ii, jj, slot] = ok
        return p1d, m1d, p2d, m2d, len(tok)
