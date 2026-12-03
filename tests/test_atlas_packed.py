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

"""Packed Ribo2 atlas store (nucleo/data/atlas_packed.py) and its wiring in RNADataset / get_dataloaders, on toy HDF5
stores written in tmp_path: read_index, draw knobs, caps, PackedAtlasCoords decode, pickling and reopen in a worker,
the chemmap file-name guard, draw factors, and the cluster-reweight refusal.
Run: PYTHONPATH=. python -m pytest -q tests/test_atlas_packed.py   (CPU)
"""

import multiprocessing as mp
import pickle

import h5py
import numpy as np
import pytest

from nucleo.data.atlas_packed import (
    META_LIFT,
    META_TOPO,
    PackedAtlasCoords,
    _waterfill,
    apply_draw_knobs,
    enforce_caps,
    read_index,
)
from nucleo.data.dataset_rna import ATOM_NAMES, INVALID_COORDINATE_VALUE, RNADataset

NA = len(ATOM_NAMES)
INV = np.float32(INVALID_COORDINATE_VALUE)
CELL = "distill_ribonanza2"


def _item(name, seq, design_len=None, weight=1.0, chem=None, missing=()):
    return dict(
        name=name,
        seq=seq,
        design_len=len(seq) if design_len is None else design_len,
        weight=weight,
        chem=chem,
        missing=missing,
    )


def _write_store(path, items, slot1d=(0, 1), atom_names=None, clipped=False, chemmap_store="", meta=None):
    """The layout of the module docstring; item k residue r atom a sits at (k, r, a) with pLDDT 10 k + r + a / 100."""
    xyz, plddt, chem, offsets = [], [], [], [0]
    for k, it in enumerate(items):
        n = len(it["seq"])
        x = np.zeros((n, NA, 3), np.float32)
        x[..., 0], x[..., 1], x[..., 2] = k, np.arange(n)[:, None], np.arange(NA)[None]
        b = 10.0 * k + np.arange(n)[:, None] + np.arange(NA)[None] / 100.0
        for r, a in it["missing"]:
            x[r, ATOM_NAMES.index(a)], b[r, ATOM_NAMES.index(a)] = INV, 0.0
        c = np.full((n, 2), np.nan, np.float32) if it["chem"] is None else np.asarray(it["chem"], np.float32)
        xyz.append(x), plddt.append(b), chem.append(c), offsets.append(offsets[-1] + n)
    s = h5py.string_dtype("utf-8")
    with h5py.File(path, "w") as h:
        h.create_dataset("names", data=np.array([it["name"] for it in items], dtype=object), dtype=s)
        h.create_dataset("seqs", data=np.array([it["seq"] for it in items], dtype=object), dtype=s)
        h["design_len"] = np.array([it["design_len"] for it in items], np.int64)
        h["weight"] = np.array([it["weight"] for it in items], np.float64)
        h["has_chem"] = np.array([it["chem"] is not None for it in items], bool)
        h["offsets"] = np.array(offsets, np.int64)
        h["xyz"], h["plddt"], h["chem1d"] = np.concatenate(xyz), np.concatenate(plddt), np.concatenate(chem)
        h.attrs["atom_names"] = list(atom_names or ATOM_NAMES)
        h.attrs["manifest_tsv"] = "/data/ribo2/train_manifest.tsv"
        h.attrs["slot1d"] = list(slot1d)
        h.attrs["chemmap_store"] = chemmap_store
        if clipped is not None:
            h.attrs["chem1d_clipped"] = clipped
        if meta:
            _write_meta(h, **meta)
    return str(path)


def _write_meta(
    h,
    topo,
    lift,
    cell,
    family,
    klass,
    cells=("designed", "natural"),
    klasses=("other", "tRNA"),
    cap_family=1.0,
    cap_cells=("designed",),
    klass_caps=None,
    topo_cats=META_TOPO,
    lift_cats=META_LIFT,
):
    for nm, arr, cats, dt in (
        ("topo", [META_TOPO.index(t) for t in topo], topo_cats, np.uint8),
        ("chem_lift", [META_LIFT.index(x) for x in lift], lift_cats, np.uint8),
        ("cell", [cells.index(c) for c in cell], cells, np.uint16),
        ("family", family, [f"f{i}" for i in range(max(family) + 1)], np.uint16),
        ("klass", [klasses.index(k) for k in klass], klasses, np.uint16),
    ):
        ds = h.create_dataset(f"meta/{nm}", data=np.asarray(arr, dt))
        ds.attrs["categories"] = list(cats)
    h.attrs["cap_family"] = cap_family
    h.attrs["cap_family_cells"] = list(cap_cells)
    kc = klass_caps or {"tRNA": 1.0}
    h.attrs["cap_klass_names"], h.attrs["cap_klass_values"] = list(kc), list(kc.values())


# Seven items; item 5 is too long for max_n_token 240, so rows [0, 1, 2, 3, 4, 6] skip a store row before item 6.
KNOB_ITEMS = [_item(f"r{k}", "GGAA", design_len=300 if k == 5 else 40, weight=0.1 * (k + 1)) for k in range(7)]
KNOB_META = dict(
    topo=["hairpin_perfect", "pseudoknot", "junction", "pseudoknot", "unstructured", "hairpin_perfect", "pseudoknot"],
    lift=["none", "one", "both", "none", "one", "none", "both"],
    cell=["designed", "designed", "designed", "natural", "natural", "designed", "designed"],
    family=[0, 1, 2, 3, 4, 5, 6],
    klass=["other", "other", "other", "other", "tRNA", "other", "other"],
)


def _knob_store(tmp_path, **meta):
    return _write_store(tmp_path / "knobs.h5", KNOB_ITEMS, meta={**KNOB_META, **meta})


# ---------------------------------------------------------------- read_index


def test_read_index_filters_on_design_len(tmp_path):
    p = _write_store(
        tmp_path / "s.h5",
        [_item("a", "GGA", weight=2.0), _item("b", "GGAC", design_len=10, weight=0.5), _item("c", "A", weight=0.0)],
    )
    for limit in (0, -1):
        names, seqs, rows, w = read_index(p, limit)
        assert list(names) == ["a", "b", "c"] and list(seqs) == ["GGA", "GGAC", "A"] and list(rows) == [0, 1, 2]
        assert w.dtype == np.float64 and list(w) == [2.0, 0.5, 0.0]
    names, seqs, rows, w = read_index(p, 4)  # b's packed sequence has 4 nt but its design sequence 10
    assert list(names) == ["a", "c"] and list(seqs) == ["GGA", "A"] and list(rows) == [0, 2] and list(w) == [2.0, 0.0]
    assert list(read_index(p, 10)[2]) == [0, 1, 2]


# ---------------------------------------------------------------- water-fill and caps


def test_waterfill():
    s = _waterfill(np.array([0.5, 0.3, 0.2, 0.0]), 0.4)
    assert np.allclose(s, [0.4, 0.36, 0.24, 0.0]) and s[3] == 0.0
    s = _waterfill(np.array([0.6, 0.25, 0.1, 0.05]), 0.3)  # the excess pushes a second group over the cap
    assert np.allclose(s, [0.3, 0.3, 0.8 / 3, 0.4 / 3]) and np.isclose(s.sum(), 1.0)
    share = np.array([0.2, 0.3, 0.5])
    assert np.array_equal(_waterfill(share, 0.6), share)
    with pytest.raises(ValueError, match="cannot be met"):
        _waterfill(np.full(4, 0.25), 0.2)


def test_enforce_caps_family():
    # cell 0: eight families, family 0 holds 10 of 17; cell 1 (not a family-capped cell) one dominant family
    cell = np.array([0] * 9 + [1, 1])
    family = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    klass = np.zeros(11, int)
    w = np.array([6.0, 4.0, 1, 1, 1, 1, 1, 1, 1, 50.0, 1.0])
    out = enforce_caps(w, cell, family, klass, 0.2, [0], {})
    m = cell == 0
    assert np.isclose(out[m].sum(), w[m].sum())  # cell mass kept
    assert np.isclose(out[family == 0].sum() / out[m].sum(), 0.2)
    assert np.isclose(out[0] / out[1], 1.5)  # ratios inside a family kept
    assert np.allclose(out[2:9], (0.8 * 17) / 7)  # the others share the excess
    assert np.array_equal(out[~m], w[~m])
    assert np.array_equal(enforce_caps(out, cell, family, klass, 0.2, [0], {}), out)  # a fixed point


def test_enforce_caps_family_needs_seven_weighted_families():
    cell, klass = np.zeros(7, int), np.zeros(7, int)
    family = np.arange(7)
    w = np.array([10.0, 1, 1, 1, 1, 1, 1])
    assert not np.array_equal(enforce_caps(w, cell, family, klass, 0.2, [0], {}), w)
    w0 = w.copy()
    w0[6] = 0.0  # six families carry weight: no cap
    assert np.array_equal(enforce_caps(w0, cell, family, klass, 0.2, [0], {}), w0)
    with pytest.raises(ValueError, match="cannot be met"):
        enforce_caps(np.ones(7), cell, family, klass, 0.1, [0], {})


def test_enforce_caps_class():
    klass = np.array([1, 1, 0, 0, 0, 0])
    w = np.array([2.0, 1.0, 1, 1, 1, 1])
    out = enforce_caps(w, np.zeros(6, int), np.arange(6), klass, 1.0, [], {1: 0.1})
    assert np.isclose(out[klass == 1].sum() / out.sum(), 0.1)
    assert np.array_equal(out[klass == 0], w[klass == 0])  # the others keep their weight, so gain share
    assert np.isclose(out[0] / out[1], 2.0)
    assert np.array_equal(enforce_caps(w, np.zeros(6, int), np.arange(6), klass, 1.0, [], {1: 0.5}), w)


def test_enforce_caps_family_and_class_converge():
    cell = np.zeros(10, int)
    family = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 7])
    klass = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    w = np.array([20.0, 10.0, 1, 2, 1, 3, 1, 1, 5, 4])
    out = enforce_caps(w, cell, family, klass, 0.2, [0], {1: 0.15})
    fam_share = np.bincount(family, weights=out) / out.sum()
    assert fam_share.max() <= 0.2 + 1e-9
    assert out[klass == 1].sum() / out.sum() <= 0.15 + 1e-9
    assert np.allclose(enforce_caps(out, cell, family, klass, 0.2, [0], {1: 0.15}), out)


# ---------------------------------------------------------------- draw knobs


def test_draw_knobs_off_returns_w_unchanged(tmp_path):
    p = _write_store(tmp_path / "nometa.h5", KNOB_ITEMS)  # no meta/: fine while no knob is set
    _, _, rows, w = read_index(p, 240)
    assert apply_draw_knobs(p, rows, w) is w
    assert apply_draw_knobs(p, rows, w, designed_lift="none") is w
    with pytest.raises(ValueError, match="no meta/topo"):
        apply_draw_knobs(p, rows, w, designed_lift="both")
    with pytest.raises(ValueError, match="none, either or both"):
        apply_draw_knobs(p, rows, w, designed_lift="all")


def test_designed_lift(tmp_path):
    p = _knob_store(tmp_path)
    names, _, rows, w = read_index(p, 240)
    assert list(rows) == [0, 1, 2, 3, 4, 6]
    either = apply_draw_knobs(p, rows, w, designed_lift="either")
    both = apply_draw_knobs(p, rows, w, designed_lift="both")
    assert len(either) == len(both) == len(names)  # zeroed items stay indexed
    # rows -> r0 (designed, none), r1 (designed, one), r2 (designed, both), r3 (natural, none), r4 (natural, one),
    # r6 (designed, both): only designed items below the lift lose their weight
    assert np.array_equal(either, w * [0, 1, 1, 1, 1, 1])
    assert np.array_equal(both, w * [0, 0, 1, 1, 1, 1])


@pytest.mark.parametrize("bad", ["topo", "chem_lift"])
def test_meta_categories_must_match(tmp_path, bad):
    cats = dict(topo_cats=META_TOPO[::-1]) if bad == "topo" else dict(lift_cats=["zero", "one", "both"])
    p = _knob_store(tmp_path, **cats)
    _, _, rows, w = read_index(p)
    with pytest.raises(ValueError, match="meta categories differ"):
        apply_draw_knobs(p, rows, w, designed_lift="both")


# ---------------------------------------------------------------- PackedAtlasCoords

CHEM_A = [[0.3, 0.6], [np.nan, 1.4], [-0.2, np.nan], [2.0, 0.2]]


def _decode_store(tmp_path, fname="dec.h5", **kw):
    items = [
        _item("a", "GGAC", chem=CHEM_A, missing=[(1, "P"), (2, "N9")]),
        _item("long", "GGAAA", design_len=400, chem=[[0.5, 0.5]] * 5),
        _item("b", "ACG", weight=3.0),
    ]
    return _write_store(tmp_path / fname, items, **kw)


def _coords(p, max_n_token=0, **kw):
    names, seqs, rows, _ = read_index(p, max_n_token)
    return PackedAtlasCoords(p, names, seqs, rows, ATOM_NAMES, **kw)


def test_decode_filtered_rows_and_missing_atoms(tmp_path):
    c = _coords(_decode_store(tmp_path), max_n_token=240)
    assert len(c) == 2 and list(c) == ["a", "b"] and "long" not in c and "b" in c
    e = c["b"]  # store row 2, after the filtered row 1
    assert e["seq"] == "ACG" and e["subgroup"] == "train_manifest" and len(e["xyz"]) == len(e["plddt"]) == 3
    assert list(e["xyz"][0]) == ATOM_NAMES
    assert np.array_equal(e["xyz"][2]["C1'"], [2, 2, ATOM_NAMES.index("C1'")])
    assert e["plddt"][1]["O2'"] == pytest.approx(21 + ATOM_NAMES.index("O2'") / 100)
    assert "profile_1D" not in e
    a = c["a"]
    assert np.all(a["xyz"][1]["P"] == INV) and np.all(a["xyz"][2]["N9"] == INV) and a["plddt"][1]["P"] == 0.0
    assert np.array_equal(a["xyz"][1]["OP1"], [0, 1, 1]) and isinstance(a["plddt"][0]["P"], float)
    assert c["a"] is a  # the last entry is cached
    with pytest.raises(KeyError):
        c["long"]


def test_decode_chemistry_slots_and_clip(tmp_path):
    p = _decode_store(tmp_path, slot1d=(3, 5))
    e = _coords(p, want_1d=True, c_out_1D=6)["a"]
    p1d, m1d = e["profile_1D"], e["profile_1D_mask"]
    assert p1d.shape == m1d.shape == (4, 6) and p1d.dtype == np.float32 and m1d.dtype == np.int32
    assert m1d[:, [0, 1, 2, 4]].sum() == 0 and p1d[:, [0, 1, 2, 4]].sum() == 0
    assert list(m1d[:, 3]) == [1, 0, 1, 1] and list(m1d[:, 5]) == [1, 1, 0, 1]
    assert np.allclose(p1d[:, 3], [0.3, 0, 0, 1.0]) and np.allclose(p1d[:, 5], [0.6, 1.0, 0, 0.2])
    assert "profile_1D" not in _coords(p, want_1d=True, c_out_1D=6)["b"]  # has_chem False


def test_decode_chemistry_off_and_refusals(tmp_path):
    p = _decode_store(tmp_path)
    assert "profile_1D" not in _coords(p, want_1d=False)["a"]
    assert "profile_1D" in _coords(p, want_1d=True, c_out_1D=2)["a"]
    with pytest.raises(ValueError, match="c_out_1D 1 has no slot 1"):
        _coords(p, want_1d=True, c_out_1D=1)
    _coords(p, want_1d=False, c_out_1D=1)
    for clipped in (True, None):  # None: a store without the attribute
        q = _decode_store(tmp_path, f"dec_{clipped}.h5", clipped=clipped)
        with pytest.raises(ValueError, match="repack"):
            _coords(q, want_1d=True)
        assert "profile_1D" not in _coords(q, want_1d=False)["a"]


def test_store_atom_order_is_checked(tmp_path):
    p = _decode_store(tmp_path, atom_names=ATOM_NAMES[1:] + ATOM_NAMES[:1])
    with pytest.raises(AssertionError, match="atom order"):
        _coords(p)


def _read_in_child(coords, name, q=None):
    e = coords[name]
    out = (e["seq"], np.stack([e["xyz"][r]["C1'"] for r in range(len(e["seq"]))]), e.get("profile_1D"))
    if q is None:
        return out
    q.put(out)


def test_pickle_drops_the_handle_and_workers_reopen(tmp_path):
    c = _coords(_decode_store(tmp_path), want_1d=True)
    want = _read_in_child(c, "a")
    assert c._h is not None and c._last is not None
    state = c.__getstate__()
    assert state["_h"] is None and state["_pid"] is None and state["_last"] is None and c._h is not None
    c2 = pickle.loads(pickle.dumps(c))
    assert c2._h is None and np.array_equal(_read_in_child(c2, "a")[1], want[1])
    with mp.get_context("spawn").Pool(1) as pool:  # a spawned worker gets the pickled view
        got = pool.apply(_read_in_child, (c, "a"))
    assert got[0] == want[0] and np.array_equal(got[1], want[1]) and np.array_equal(got[2], want[2])
    ctx = mp.get_context("fork")  # a forked worker inherits the open handle
    q = ctx.Queue()
    proc = ctx.Process(target=_read_in_child, args=(c, "b", q))
    proc.start()
    got = q.get(timeout=120)
    proc.join(60)
    assert proc.exitcode == 0 and got[0] == "ACG" and np.array_equal(got[1][:, 0], [2, 2, 2])
    assert c["b"]["seq"] == "ACG" and c._pid is not None  # the parent's handle still works


def _ds(**kw):
    args = dict(name=CELL, source="atlas_distillation", is_distillation=True)
    return RNADataset(**{**args, **kw})


# ---------------------------------------------------------------- RNADataset wiring


def _guard_store(tmp_path, chemmap_store, fname):
    return _write_store(
        tmp_path / fname, [_item("a", "GGAC", chem=CHEM_A), _item("b", "ACG")], chemmap_store=chemmap_store
    )


def test_chemmap_guard_compares_file_names(tmp_path):
    p = _guard_store(tmp_path, "/build/host/chemmap_store_ribo2_v20261108.h5", "g1.h5")
    # the chemmap file is never opened: a same-name path that does not exist here passes
    ds = _ds(
        packed_store_fpath=p,
        chemmap_store_fpath=str(tmp_path / "copy" / "chemmap_store_ribo2_v20261108.h5"),
        enable_chemical_mapping_1D=True,
    )
    assert "profile_1D" in ds.coords_dict["a"] and "profile_1D" not in ds.coords_dict["b"]
    with pytest.raises(ValueError, match="compared by file name"):
        _ds(
            packed_store_fpath=p,
            chemmap_store_fpath="/build/host/chemmap_store_ribo2_v20261114.h5",
            enable_chemical_mapping_1D=True,
        )
    off = _ds(packed_store_fpath=p, chemmap_store_fpath="/elsewhere/renamed.h5", enable_chemical_mapping_1D=False)
    assert "profile_1D" not in off.coords_dict["a"]  # 1D off: no guard, no chemistry
    assert "profile_1D" not in _ds(packed_store_fpath=p, enable_chemical_mapping_1D=True).coords_dict["a"]
    q = _guard_store(tmp_path, "", "g2.h5")
    with pytest.raises(ValueError, match="none; compared by file name"):
        _ds(
            packed_store_fpath=q,
            chemmap_store_fpath="/x/chemmap_store_ribo2_v20261108.h5",
            enable_chemical_mapping_1D=True,
        )


def test_dataset_designed_lift(tmp_path):
    p = _knob_store(tmp_path)
    ds = _ds(packed_store_fpath=p, max_n_token=240)
    assert [d["name"] for d in ds.data_list] == ["r0", "r1", "r2", "r3", "r4", "r6"]
    w = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.7])
    assert np.allclose(ds.item_weights, w)
    ds = _ds(packed_store_fpath=p, max_n_token=240, designed_chem_lift="both")
    assert len(ds) == 6 and np.allclose(ds.item_weights, w * [0, 0, 1, 1, 1, 1])
    with pytest.raises(ValueError, match="needs a packed store"):
        _ds(manifest_tsv_fpath=str(tmp_path / "m.tsv"), designed_chem_lift="both")
    z = _write_store(tmp_path / "zero.h5", [_item("a", "GG", weight=0.0)])
    with pytest.raises(ValueError, match="positive sum"):
        _ds(packed_store_fpath=z)


# ---------------------------------------------------------------- get_dataloaders


def _loader_configs(store, reweight):
    from ml_collections import ConfigDict

    cell = {
        "base_info": {
            "max_n_token": 240,
            "manifest_tsv_fpath": "",
            "packed_store": store,
            "designed_chem_lift": "both",
            "distillation_plddt_threshold": 0.0,
        },
        "cropping_configs": {"crop_size": 64},
        "cluster_based_sample_reweighting": {"enable": reweight, "column_name": "struct_cluster_id"},
    }
    return ConfigDict(
        {
            "data": {
                "train_sets": [CELL],
                "test_sets": [],
                CELL: cell,
                "num_dl_workers": 0,
                "train_sampler": {"train_sample_weights": [1.0]},
                "chemical_mapping": {"enable_1D": False, "enable_2D": False},
                "msa": {"enable_rna_msa": False, "explicit_dropout": 0.0},
                "template": {"enable_3D": False},
            }
        }
    )


def test_dataloader_packed_item_weights(tmp_path):
    from nucleo.data.dataloader_rna import get_dataloaders

    p = _knob_store(tmp_path)
    with pytest.raises(ValueError, match="packed store carries its own draw weights"):
        get_dataloaders(_loader_configs(p, True), world_size=1, seed=0)
    train_dl, test_dls = get_dataloaders(_loader_configs(p, False), world_size=1, seed=0)
    ds = train_dl.dataset
    assert ds.dataset_names == [CELL] and test_dls == {}
    w = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.7]) * [0, 0, 1, 1, 1, 1]  # designed_chem_lift "both" from base_info
    assert np.allclose(ds.datapoint_weights[0], w)
    merged = np.asarray(ds.merged_datapoint_weights, np.float64)
    assert np.allclose(merged, w / w.sum())
