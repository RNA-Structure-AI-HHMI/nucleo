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

"""Packed atlas-distillation store: one HDF5 file in place of a manifest of per-item PDBs, read lazily per item.

The eager atlas loader (RNADataset.read_atlas_distillation_dataset) parses every PDB at init into per-atom Python
dicts (~250 KB per item), which does not scale past ~100k items. The store holds the same content (the same parse, the
same design-sequence / PDB length reconciliation, and the item's 1D chemmap profile from nucleo/data/chemmap_store.py
looked up exactly as the eager loader does) as flat arrays; PackedAtlasCoords rebuilds the eager loader's coords_dict
entry for one item on access. No chemmap index is loaded at training time.

Layout: names [N], seqs [N] (utf-8, trimmed as the eager loader trims), design_len [N] (the manifest design_sequence
length, which max_n_token filters on, as in the eager loader), weight [N] float64 (within-cell draw weight; 1 without
a weight column), has_chem [N] bool, offsets [N + 1] (residue rows of item i = offsets[i]:offsets[i + 1]),
xyz [R, len(ATOM_NAMES), 3] float32 (absent atoms = INVALID_COORDINATE_VALUE), plddt [R, len(ATOM_NAMES)] float64
(the B factor as parsed; absent atoms 0), chem1d [R, 2] float32 (the store's 1D channels after its keep flags and letter
match, NOT clipped; NaN = masked; the reader applies the cell's scale and the [0, 1] clip, as the eager loader does),
attrs slot1d (their Nucleo slots). A store holds no item with 2D chemmap flags, so with enable_2D on no item gets a 2D
profile, as in the eager loader.
"""

import os
from collections.abc import Mapping
from pathlib import Path

import h5py
import numpy as np


def read_index(store_h5, max_n_token=0):
    """(names, seqs, item rows into the store, weights) of the items whose manifest design_sequence is within
    max_n_token (0 = no limit), the eager loader's filter."""
    with h5py.File(store_h5, "r") as h:
        names = h["names"].asstr()[:]
        seqs = h["seqs"].asstr()[:]
        weights = h["weight"][:]
        dlen = h["design_len"][:]
    rows = np.arange(len(names))
    if max_n_token > 0:
        rows = rows[dlen <= max_n_token]
    return names[rows], seqs[rows], rows, weights[rows]


# Item categories a store may carry under meta/<name> (uint8 / uint16 codes, attr "categories" = the names, in this order).
META_TOPO = [
    "unstructured",
    "hairpin_perfect",
    "hairpin_interrupted",
    "multi_hairpin",
    "junction",
    "pseudoknot",
]
META_LIFT = [
    "none",
    "one",
    "both",
]  # how many probes (2A3, DMS) beat the all-unpaired baseline


def _waterfill(share, cap):
    """Group shares (summing to 1) with none above cap, the excess going to the others in proportion; zeros stay zero."""
    s = share.copy()
    for _ in range(200):
        over = s > cap + 1e-12
        if not over.any():
            return s
        rest = (~over) & (s > 0)
        if 1.0 - cap * over.sum() <= 0 or not rest.any():
            raise ValueError("share cap cannot be met")
        s[rest] *= (1.0 - cap * over.sum()) / s[rest].sum()
        s[over] = cap
    raise ValueError("water-fill did not converge")


def enforce_caps(
    w, cell, family, klass, cap_family, family_cells, klass_caps, tol=1e-9
):
    """Final-probability caps on item weights w (int codes cell / family / klass): each family <= cap_family of its cell (cells in
    family_cells with >= 7 families carrying weight; cell mass kept), then each capped class at or below its share of all draws
    (others scaled up in proportion). Alternates until both hold."""
    w = np.array(w, np.float64)
    for _ in range(200):
        ok = True
        for c in family_cells:
            m = (cell == c) & (w > 0)
            if not m.any():
                continue
            fam, inv = np.unique(family[m], return_inverse=True)
            if len(fam) < 7:
                continue
            s = np.bincount(inv, weights=w[m])
            share = s / s.sum()
            if (share > cap_family + tol).any():
                ok = False
                new = _waterfill(share, cap_family)
                w[np.where(m)[0]] *= (new / share)[inv]
        tot = w.sum()
        over = {
            k: v for k, v in klass_caps.items() if w[klass == k].sum() / tot > v + tol
        }
        if over:
            ok = False
            target = {k: v for k, v in klass_caps.items() if k in over}
            free_mass = w[~np.isin(klass, list(over))].sum()
            total = free_mass / (1.0 - sum(target.values()))
            for k, v in target.items():
                w[klass == k] *= v * total / w[klass == k].sum()
        if ok:
            return w
    raise ValueError("caps did not converge")


def apply_draw_knobs(store_h5, rows, w, designed_lift="none"):
    """A cell's draw knob on the store's item weights w (aligned with rows). designed_lift: designed-cell labels must
    beat the all-unpaired baseline on "either" probe or on "both" ("none" = off); the others get weight 0 and stay
    indexed. Source-family and tRNA / rRNA caps are then re-enforced on the resulting probabilities (the per-parent
    exposure limit depends on the run length and is not; sqrt(K) masses are not recomputed). Returns w unchanged when
    the knob is off."""
    if designed_lift not in ("none", "either", "both"):
        raise ValueError(
            f"designed_chem_lift must be none, either or both, not {designed_lift!r}"
        )
    if designed_lift == "none":
        return w
    with h5py.File(store_h5, "r") as h:
        for name in ("topo", "chem_lift", "cell", "family", "klass"):
            if f"meta/{name}" not in h:
                raise ValueError(
                    f"{store_h5}: no meta/{name}: draw knobs need a store with item metadata (meta/topo, chem_lift, cell, family, klass)"
                )
        if (
            list(h["meta/topo"].attrs["categories"]) != META_TOPO
            or list(h["meta/chem_lift"].attrs["categories"]) != META_LIFT
        ):
            raise ValueError(f"{store_h5}: meta categories differ from this code")
        lift, cell, family, klass = (
            h[f"meta/{n}"][:][rows] for n in ("chem_lift", "cell", "family", "klass")
        )
        cells, klasses = (
            list(h["meta/cell"].attrs["categories"]),
            list(h["meta/klass"].attrs["categories"]),
        )
        cap_family, fam_cells = (
            float(h.attrs["cap_family"]),
            [cells.index(c) for c in h.attrs["cap_family_cells"]],
        )
        klass_caps = {
            klasses.index(k): float(v)
            for k, v in zip(h.attrs["cap_klass_names"], h.attrs["cap_klass_values"])
        }
    f = np.ones(len(rows), np.float64)
    low = lift < (
        META_LIFT.index("one") if designed_lift == "either" else META_LIFT.index("both")
    )
    f[(cell == cells.index("designed")) & low] = 0.0
    return enforce_caps(
        np.asarray(w, np.float64) * f,
        cell,
        family,
        klass,
        cap_family,
        fam_cells,
        klass_caps,
    )


class PackedAtlasCoords(Mapping):
    """coords_dict view over a packed store: entry = {"seq", "xyz", "plddt", "subgroup"} (+ "profile_1D" /
    "profile_1D_mask" when want_1d and the item has a chemmap profile, as the eager loader attaches them). The HDF5
    handle opens on first access in each process; one inherited from a parent is closed first. The last entry is
    cached (one training sample reads it several times)."""

    def __init__(
        self,
        store_h5,
        names,
        seqs,
        rows,
        atom_names,
        want_1d=False,
        c_out_1D=10,
    ):
        self.store_h5, self.names, self.seqs, self.rows = store_h5, names, seqs, rows
        self.atom_names, self.want_1d, self.c_out_1D = (
            list(atom_names),
            want_1d,
            c_out_1D,
        )
        self._row = {n: i for i, n in enumerate(names)}
        self._h = self._pid = self._last = None
        with h5py.File(store_h5, "r") as h:
            self.offsets = h["offsets"][:]
            self.has_chem = h["has_chem"][:]
            self.slot1d = [int(x) for x in h.attrs["slot1d"]]
            assert (
                list(h.attrs["atom_names"]) == self.atom_names
            ), "store atom order differs from ATOM_NAMES"
            self.subgroup = Path(
                h.attrs["manifest_tsv"]
            ).stem  # as the eager loader tags its entries
            if want_1d and h.attrs.get("chem1d_clipped", True):
                raise ValueError(
                    f"{store_h5}: packed before chem1d was stored unclipped; repack it"
                )
        if want_1d and max(self.slot1d) >= c_out_1D:
            raise ValueError(f"c_out_1D {c_out_1D} has no slot {max(self.slot1d)}")

    def _open(self):
        if self._pid != os.getpid():
            if self._h is not None:
                try:
                    self._h.close()
                except Exception:
                    pass
            self._h, self._pid, self._last = (
                h5py.File(self.store_h5, "r"),
                os.getpid(),
                None,
            )
        return self._h

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_h"] = d["_pid"] = d["_last"] = None
        return d

    def __len__(self):
        return len(self.names)

    def __iter__(self):
        return iter(self.names)

    def __contains__(self, name):
        return name in self._row

    def __getitem__(self, name):
        h = self._open()
        if self._last is not None and self._last[0] == name:
            return self._last[1]
        j = self._row[name]
        i = self.rows[j]
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        seq = self.seqs[j]
        x, p = h["xyz"][a:b], h["plddt"][a:b]
        entry = {
            "seq": seq,
            "subgroup": self.subgroup,
            "xyz": [dict(zip(self.atom_names, x[r])) for r in range(b - a)],
            "plddt": [
                dict(zip(self.atom_names, map(float, p[r]))) for r in range(b - a)
            ],
        }
        if self.want_1d and self.has_chem[i]:
            c = h["chem1d"][a:b]
            p1d = np.zeros((b - a, self.c_out_1D), np.float32)
            m1d = np.zeros((b - a, self.c_out_1D), np.int32)
            for k, slot in enumerate(self.slot1d):
                ok = np.isfinite(c[:, k])
                p1d[ok, slot] = np.clip(c[ok, k], 0.0, 1.0)
                m1d[ok, slot] = 1
            entry["profile_1D"], entry["profile_1D_mask"] = p1d, m1d
        self._last = (name, entry)
        return entry
