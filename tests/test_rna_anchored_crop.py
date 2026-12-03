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

"""base_info rna_anchored_crop: for RNA-anchored units, spatial / interface crops centre on the RNA side so every crop
contains the anchor RNA; a spatial crop centres on any anchor-RNA token and is redrawn if the partner is missing.
For a unit with a non-RNA chain (the partner; CropData rna_anchor_chain_indices,
get_rna_side_reference_tokens): an interface crop takes its centre on an RNA token within 15 A of the partner; a spatial
crop on any resolved RNA token, redrawn while the crop lacks the partner, SPATIAL_PARTNER_ATTEMPTS draws in all, then
centred on an RNA token within 15 A of the partner. A contiguous crop without an anchor-RNA token is redrawn,
CONTIGUOUS_ANCHOR_ATTEMPTS draws in all, then replaced by a spatial crop (DataPipeline.crop reports SpatialCropping).
Off (None), the crop is the AF3 crop. For units whose chains are all RNA the spatial / interface crops equal the off
crops seed for seed, and a contiguous crop is unchanged whenever its first draw holds the anchor RNA.
Run: PYTHONPATH=. PYTHONHASHSEED=0 python tests/test_rna_anchored_crop.py
"""

import random
import sys
import traceback

import numpy as np
import pandas as pd
import torch
from biotite.structure import AtomArray

from nucleo.data.pipeline.data_pipeline import DataPipeline
from nucleo.data.pipeline.dataset import BaseSingleDataset
from nucleo.data.tokenizer import Token, TokenArray
import nucleo.utils.cropping as cropping

METHODS = ("ContiguousCropping", "SpatialCropping", "SpatialInterfaceCropping")


def _toy(chains):
    """One atom per token. chains: [(asym, mol_type, coords (n, 3), resolved (n,) or None)]."""
    xyz, asym, mol, res = [], [], [], []
    for a, m, c, r in chains:
        xyz.append(np.asarray(c, np.float32))
        asym += [a] * len(c)
        mol += [m] * len(c)
        res += list(np.ones(len(c), bool) if r is None else r)
    xyz = np.concatenate(xyz)
    n = len(xyz)
    aa = AtomArray(n)
    aa.coord = xyz
    aa.set_annotation("asym_id_int", np.array(asym))
    aa.set_annotation("chain_id", np.array([f"c{a}" for a in asym]))
    aa.set_annotation("mol_type", np.array(mol))
    aa.set_annotation("is_resolved", np.array(res, bool))
    aa.set_annotation("is_ligand", np.array([m == "ligand" for m in mol]))
    aa.set_annotation("ref_space_uid", np.arange(n))
    ta = TokenArray([Token(0, atom_indices=[i], centre_atom_index=i) for i in range(n)])
    return ta, aa


def _line(n, start, step, y=0.0, z=0.0):
    return np.stack([start + step * np.arange(n), np.full(n, y), np.full(n, z)], axis=1)


# Tokens 0-19: RNA chain 0 (x 0-114 A). 20-649: protein chain 1, 30 tokens beside RNA x 0-55 + 600 tokens from x =
# 300 A out. 650-654: ligand chain 2 beside RNA x 78-102. 655-754: protein chain 3, isolated. 755-794: protein chain 4
# beside the far part of chain 1 (an interface of the unit's protein that does not touch the RNA).
RNA = (0, "rna", _line(20, 0.0, 6.0), None)
PROT = (1, "protein", np.concatenate([_line(30, 0.0, 1.9, y=8.0), _line(600, 300.0, 3.8)]), None)
LIG = (2, "ligand", _line(5, 88.0, 1.5, y=-6.0), None)
FAR = (3, "protein", _line(100, 5000.0, 3.8), None)
Q = (4, "protein", _line(40, 300.0, 3.8, y=8.0), None)


def _crop(mod, ta, aa, ref, method, seed, anchor=None, size=64):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    kw = {"rna_anchor_chain_indices": anchor} if hasattr(mod, "get_rna_side_reference_tokens") else {}
    cd = mod.CropData(
        crop_size=size,
        ref_chain_indices=ref,
        token_array=ta,
        atom_array=aa,
        contiguous_crop_complete_lig=True,
        spatial_crop_complete_lig=True,
        drop_last=True,
        remove_metal=True,
        **kw,
    )
    sel, ref_tok = cd.get_crop_indices(crop_method=method)
    return sel.numpy().tolist(), int(ref_tok)


def test_all_rna_units_keep_the_af3_crop():
    # a unit whose chains are all RNA anchors keeps the AF3 spatial / interface crop although anchors are given, and its
    # contiguous crop whenever that holds an anchor token (else it is redrawn: test_contiguous_redraw)
    ta, aa = _toy([RNA, PROT, LIG, FAR, Q])
    ta2, aa2 = _toy([RNA, (1, "rna", _line(300, 0.0, 6.0, y=12.0), None), FAR])
    n = n_redrawn = 0
    for t, a, ref in ((ta, aa, [0]), (ta2, aa2, [0, 1])):
        anchor_tok = set(np.where(np.isin(a.asym_id_int, ref))[0])
        for m in METHODS:
            for seed in range(60):
                new, off = _crop(cropping, t, a, ref, m, seed, ref), _crop(cropping, t, a, ref, m, seed)
                if m == "ContiguousCropping" and not anchor_tok & set(off[0]):
                    assert anchor_tok & set(new[0]), (ref, seed)
                    n_redrawn += 1
                else:
                    assert new == off, (ref, m, seed)
                    n += 1
    assert n_redrawn > 0, "the toy must have contiguous crops without the anchor"
    print(f"  {n} crops identical to the off crop; {n_redrawn} RNA-less contiguous crops of all-RNA units redrawn")


def test_rna_side_crops_always_hold_the_rna():
    ta, aa = _toy([RNA, PROT, LIG, FAR, Q])
    rna_tok, prot_tok = set(range(20)), set(range(20, 650))
    for m in ("SpatialCropping", "SpatialInterfaceCropping"):
        off = [_crop(cropping, ta, aa, [0, 1], m, s) for s in range(200)]
        on = [_crop(cropping, ta, aa, [0, 1], m, s, anchor=[0]) for s in range(200)]
        n_off = sum(not rna_tok & set(sel) for sel, _ in off)
        n_on = sum(not rna_tok & set(sel) for sel, _ in on)
        assert n_off > 0, (m, "the toy must reproduce RNA-less crops with the key off")
        assert n_on == 0, (m, n_on)
        assert all(r in rna_tok and r in sel for sel, r in on), m
        assert all(prot_tok & set(sel) for sel, _ in on), m
        # interface: centre within 15 A of the partner (protein tokens 20-49 lie beside RNA tokens 0-18); spatial: any
        # RNA token, so the centres also reach RNA tokens far from the partner (the crop still holds it)
        d = np.linalg.norm(aa.coord[[r for _, r in on]][:, None] - aa.coord[20:50][None], axis=-1).min(-1)
        n_far = int((d >= 15).sum())
        if m == "SpatialInterfaceCropping":
            assert n_far == 0, (m, d.max())
        else:
            assert n_far > 0 and len({r for _, r in on}) == 20, (m, n_far, sorted({r for _, r in on}))
        print(f"  {m}: RNA-less crops off {n_off}/200, on {n_on}/200; centres >= 15 A from the partner {n_far}/200")
    # protein listed first in the unit: same guarantee
    on = [_crop(cropping, ta, aa, [1, 0], "SpatialCropping", s, anchor=[0]) for s in range(50)]
    assert all(rna_tok & set(sel) and prot_tok & set(sel) for sel, _ in on)


def test_spatial_crop_keeps_the_partner():
    """RNA-ligand unit, a long RNA with the ligand at one end, crop 24: the AF3 crop centres on any token of either chain
    (RNA mostly, so the ligand is often cut); the any-RNA centre with the partner check redraws (then centres near the
    ligand) and keeps both, every time, while its centres still spread over the RNA."""
    long_rna = (0, "rna", _line(60, 0.0, 6.0), None)
    lig = (1, "ligand", _line(5, 340.0, 1.5, y=-6.0), None)
    ta, aa = _toy([long_rna, lig, (2, "protein", _line(200, 0.0, 3.8, y=40.0), None)])
    rna_tok, lig_tok = set(range(60)), set(range(60, 65))
    for ref in ([0, 1], [1, 0]):
        off = [_crop(cropping, ta, aa, ref, "SpatialCropping", s, size=24) for s in range(200)]
        on = [_crop(cropping, ta, aa, ref, "SpatialCropping", s, anchor=[0], size=24) for s in range(200)]
        lig_off = sum(bool(lig_tok & set(sel)) for sel, _ in off)
        both_on = sum(bool(lig_tok & set(sel)) and bool(rna_tok & set(sel)) for sel, _ in on)
        assert both_on == 200 and lig_off < 200, (ref, lig_off, both_on)
        assert all(r in rna_tok for _, r in on)
        far = sum(np.linalg.norm(aa.coord[60:65] - aa.coord[r], axis=-1).min() >= 15 for _, r in on)
        assert far > 0, ref
    print(
        f"  ligand in the spatial crop: off {lig_off}/200, on {both_on}/200 (with the RNA); "
        f"centres >= 15 A from the ligand {far}/200"
    )


def test_spatial_redraw_and_fallback():
    """The partner check: a spatial crop without the partner is redrawn (any-RNA candidates), SPATIAL_PARTNER_ATTEMPTS
    draws in all, then centred on an RNA token near the partner; the first crop that holds the partner is kept. Interface
    crops, units without a partner and the key off take one draw."""
    ta, aa = _toy([RNA, PROT, LIG, FAR, Q])
    rna_tok = set(range(20))
    near = [i for i in range(20) if np.linalg.norm(aa.coord[20:50] - aa.coord[i], axis=-1).min() < 15]
    real = cropping.get_spatial_crop_index
    calls = []
    hide = {"n": 0}

    def spy(**kw):
        cand = kw["reference_token_indices"]
        calls.append(None if cand is None else cand.tolist())
        sel, ref = real(**kw)
        if hide["n"] > 0:  # the first hide["n"] crops lose every partner token
            hide["n"] -= 1
            sel = sel[kw["chain_id"][sel.long()] != 1]
        return sel, ref

    cropping.get_spatial_crop_index = spy
    try:
        K = cropping.SPATIAL_PARTNER_ATTEMPTS
        assert K == 5
        all_rna = list(range(20))
        for n_hidden, want in (
            (0, [all_rna]),
            (2, [all_rna] * 3),
            (K - 1, [all_rna] * K),
            (K, [all_rna] * K + [near]),
            (K + 3, [all_rna] * K + [near]),
        ):
            for s in range(10):
                calls.clear()
                hide["n"] = n_hidden
                sel, r = _crop(cropping, ta, aa, [0, 1], "SpatialCropping", s, anchor=[0])
                assert calls == want, (n_hidden, s, calls)
                assert r in rna_tok and rna_tok & set(sel), (n_hidden, s)
                if n_hidden < K:
                    assert set(range(20, 50)) & set(sel), (n_hidden, s)
                else:
                    assert r in near, (n_hidden, s, r)
        # one draw: interface crops (no check), a unit without a partner, the key off
        for ref, anchor, m, want in (
            ([0, 1], [0], "SpatialInterfaceCropping", [near]),
            ([0], [0], "SpatialCropping", [None]),
            ([0, 1], None, "SpatialCropping", [None]),
        ):
            calls.clear()
            hide["n"] = 10
            _crop(cropping, ta, aa, ref, m, 0, anchor=anchor)
            assert calls == want, (ref, anchor, m, calls)
        # the partner is a ligand, crop 8: present = a token of the ligand chain in the final crop
        hide["n"] = 0
        n_draws = []
        for s in range(30):
            calls.clear()
            sel, _ = _crop(cropping, ta, aa, [0, 2], "SpatialCropping", s, anchor=[0], size=8)
            assert set(range(650, 655)) & set(sel), s
            assert all(c == all_rna for c in calls[:K]) and len(calls) <= K + 1, calls
            n_draws.append(len(calls))
        assert max(n_draws) > 1, n_draws
    finally:
        cropping.get_spatial_crop_index = real
    print(
        f"  redraws: {K} any-RNA draws, then one near-partner draw ({len(near)} candidates); interface / no partner / "
        f"off: one draw; ligand partner, crop 8: draws per crop {sorted(set(n_draws))}"
    )


def _spy_spatial(hide_chain=None):
    """Replace cropping.get_spatial_crop_index by a spy; returns (draws, restore). draws gets one (candidates or None,
    centre, final crop) per draw; hide_chain: every draw loses that chain's tokens."""
    real, draws = cropping.get_spatial_crop_index, []

    def spy(**kw):
        sel, ref = real(**kw)
        if hide_chain is not None:
            sel = sel[kw["chain_id"][sel.long()] != hide_chain]
        cand = kw["reference_token_indices"]
        draws.append((None if cand is None else cand.tolist(), ref, set(sel.tolist())))
        return sel, ref

    cropping.get_spatial_crop_index = spy
    return draws, lambda: setattr(cropping, "get_spatial_crop_index", real)


def test_spatial_redraw_takes_fresh_centres():
    """A redraw continues the RNG stream: it takes a new any-RNA centre, so a crop whose first draw misses the partner is
    often rescued on draw 2..SPATIAL_PARTNER_ATTEMPTS, centred >= 15 A from the partner, before the near-partner
    fallback (a redraw that restored the RNG state before each draw would repeat the first centre)."""
    K = cropping.SPATIAL_PARTNER_ATTEMPTS
    long_rna = (0, "rna", _line(60, 0.0, 6.0), None)
    lig = (1, "ligand", _line(5, 340.0, 1.5, y=-6.0), None)
    ta, aa = _toy([long_rna, lig, (2, "protein", _line(200, 0.0, 3.8, y=40.0), None)])
    lig_tok = set(range(60, 65))
    draws, restore = _spy_spatial()
    n = {"first": 0, "redrawn": 0, "rescued": 0, "rescued_far": 0, "fallback": 0}
    try:
        for s in range(200):
            draws.clear()
            sel, r = _crop(cropping, ta, aa, [0, 1], "SpatialCropping", s, anchor=[0], size=24)
            assert set(sel) == draws[-1][2] and r == draws[-1][1], s
            assert [bool(lig_tok & d[2]) for d in draws[:-1]] == [False] * (len(draws) - 1), s
            if len(draws) == 1:
                n["first"] += 1
                continue
            n["redrawn"] += 1
            centres = [d[1] for d in draws[:K]]
            assert len(set(centres)) > 1, (s, centres)  # the any-RNA draws do not repeat one centre
            if len(draws) <= K:
                assert lig_tok & set(sel), s
                n["rescued"] += 1
                n["rescued_far"] += int(np.linalg.norm(aa.coord[60:65] - aa.coord[r], axis=-1).min() >= 15)
            else:
                n["fallback"] += 1
    finally:
        restore()
    assert n["first"] > 0 and n["redrawn"] > 0 and n["rescued"] > 0 and n["rescued_far"] > 0, n
    print(f"  {n}")


def test_spatial_fallback_edge_cases():
    """(1) No anchor-RNA token within 15 A of the partner: the near-partner fallback takes every resolved RNA token, not
    the RNA near some other chain. (2) No resolved anchor-RNA token: one AF3 draw, no redraw although the crop lacks
    the partner."""
    K = cropping.SPATIAL_PARTNER_ATTEMPTS
    all_rna = list(range(20))
    ta, aa = _toy([RNA, PROT, FAR])  # unit = RNA + the isolated protein (chain 3); chain 1 lies beside RNA x 0-55
    near_other = [i for i in all_rna if np.linalg.norm(aa.coord[20:650] - aa.coord[i], axis=-1).min() < 15]
    assert 0 < len(near_other) < 20, near_other
    draws, restore = _spy_spatial()
    try:
        fb_centres = set()
        for s in range(30):
            draws.clear()
            sel, r = _crop(cropping, ta, aa, [0, 3], "SpatialCropping", s, anchor=[0], size=8)
            assert [d[0] for d in draws] == [all_rna] * (K + 1), (s, [d[0] for d in draws])
            assert r in all_rna and not set(range(650, 750)) & set(sel), (s, r)
            fb_centres.add(r)
        assert fb_centres - set(near_other), sorted(fb_centres)
    finally:
        restore()
    ta4, aa4 = _toy([(0, "rna", _line(20, 0.0, 6.0), np.zeros(20, bool)), PROT])
    draws, restore = _spy_spatial(hide_chain=1)
    try:
        for s in range(10):
            draws.clear()
            sel, _ = _crop(cropping, ta4, aa4, [0, 1], "SpatialCropping", s, anchor=[0])
            assert [d[0] for d in draws] == [None] and not set(range(20, 650)) & set(sel), (s, len(draws))
    finally:
        restore()
    print(
        f"  no RNA near the partner: {K} + 1 draws on all {len(all_rna)} RNA tokens (RNA near another chain: "
        f"{len(near_other)}), fallback centres off that set: {len(fb_centres - set(near_other))}; unresolved RNA: 1 draw"
    )


def test_interface_fallbacks():
    ta, aa = _toy([RNA, PROT, LIG, FAR, Q])
    # partner = the far protein (no contact): the RNA tokens within 15 A of any other chain (the ligand or the near
    # protein segment) are the candidates
    cand = cropping.get_rna_side_reference_tokens(
        chain_id=torch.Tensor(aa.asym_id_int),
        token_indices_in_ref=np.r_[0:20, 655:755],
        token_distance=torch.Tensor(np.linalg.norm(aa.coord[np.r_[0:20, 655:755]][:, None] - aa.coord[None], axis=-1)),
        token_distance_mask=torch.ones(120, len(aa)),
        rna_chain_ids=[0],
        interface_crop=True,
    )
    near_other = [i for i in range(20) if (np.linalg.norm(aa.coord[20:] - aa.coord[i], axis=-1) < 15).any()]
    assert cand.tolist() == near_other and 0 < len(near_other) < 20, (cand.tolist(), near_other)
    # an isolated RNA (nothing within 15 A): every resolved RNA token
    ta2, aa2 = _toy([RNA, FAR])
    idx = np.r_[0:120]
    cand = cropping.get_rna_side_reference_tokens(
        chain_id=torch.Tensor(aa2.asym_id_int),
        token_indices_in_ref=idx,
        token_distance=torch.Tensor(np.linalg.norm(aa2.coord[idx][:, None] - aa2.coord[None], axis=-1)),
        token_distance_mask=torch.ones(120, len(aa2)),
        rna_chain_ids=[0],
        interface_crop=True,
    )
    assert cand.tolist() == list(range(20))
    # spatial, near the partner: the resolved RNA tokens within 15 A of it, unresolved ones excluded; no resolved RNA
    # token -> None (AF3 crop kept)
    res = np.ones(20, bool)
    res[[3, 7]] = False
    ta3, aa3 = _toy([(0, "rna", _line(20, 0.0, 6.0), res), PROT])
    m1 = torch.Tensor(aa3.is_resolved.astype(float))
    idx = np.arange(len(aa3))
    cand = cropping.get_rna_side_reference_tokens(
        chain_id=torch.Tensor(aa3.asym_id_int),
        token_indices_in_ref=idx,
        token_distance=torch.Tensor(np.linalg.norm(aa3.coord[:, None] - aa3.coord[None], axis=-1)),
        token_distance_mask=m1[:, None] * m1[None, :],
        rna_chain_ids=[0],
        interface_crop=False,
    )
    near_prot = np.linalg.norm(aa3.coord[:20][:, None] - aa3.coord[20:][None], axis=-1).min(-1) < 15
    want = [i for i in range(20) if res[i] and near_prot[i]]
    assert cand.tolist() == want and 0 < len(want) < 18, (cand.tolist(), want)
    # the spatial crop's first candidates (near_partner False): every resolved RNA token, unresolved ones excluded
    cand = cropping.get_rna_side_reference_tokens(
        chain_id=torch.Tensor(aa3.asym_id_int),
        token_indices_in_ref=idx,
        token_distance=torch.Tensor(np.linalg.norm(aa3.coord[:, None] - aa3.coord[None], axis=-1)),
        token_distance_mask=m1[:, None] * m1[None, :],
        rna_chain_ids=[0],
        interface_crop=False,
        near_partner=False,
    )
    assert cand.tolist() == [i for i in range(20) if res[i]], cand.tolist()
    centres = {_crop(cropping, ta3, aa3, [0, 1], "SpatialCropping", s, anchor=[0])[1] for s in range(60)}
    assert centres <= set(np.where(res)[0]) and len(centres) > len(want), sorted(centres)
    # spatial, no RNA token within 15 A of the partner: every resolved RNA token
    idx = np.r_[0:120]
    cand = cropping.get_rna_side_reference_tokens(
        chain_id=torch.Tensor(aa2.asym_id_int),
        token_indices_in_ref=idx,
        token_distance=torch.Tensor(np.linalg.norm(aa2.coord[idx][:, None] - aa2.coord[None], axis=-1)),
        token_distance_mask=torch.ones(120, len(aa2)),
        rna_chain_ids=[0],
        interface_crop=False,
    )
    assert cand.tolist() == list(range(20))
    ta4, aa4 = _toy([(0, "rna", _line(20, 0.0, 6.0), np.zeros(20, bool)), PROT])
    m1 = torch.Tensor(aa4.is_resolved.astype(float))
    assert (
        cropping.get_rna_side_reference_tokens(
            chain_id=torch.Tensor(aa4.asym_id_int),
            token_indices_in_ref=np.arange(len(aa4)),
            token_distance=torch.Tensor(np.linalg.norm(aa4.coord[:, None] - aa4.coord[None], axis=-1)),
            token_distance_mask=m1[:, None] * m1[None, :],
            rna_chain_ids=[0],
            interface_crop=False,
        )
        is None
    )
    for s in range(10):  # no resolved RNA token: the AF3 crop
        assert _crop(cropping, ta4, aa4, [0, 1], "SpatialCropping", s, anchor=[0]) == _crop(
            cropping, ta4, aa4, [0, 1], "SpatialCropping", s
        )


def test_contiguous_redraw():
    """A contiguous crop without an anchor-RNA token is redrawn (the same RNG stream, so a crop whose first draw holds the
    RNA is unchanged), CONTIGUOUS_ANCHOR_ATTEMPTS draws in all, then replaced by a spatial crop (the spatial rule);
    DataPipeline.crop reports the method actually used. Off: one draw."""
    ta, aa = _toy([RNA, PROT, LIG, FAR, Q])
    rna_tok = set(range(20))
    n_off = n_same = 0
    for ref in ([0, 1], [0]):
        for s in range(200):
            pre = _crop(cropping, ta, aa, ref, "ContiguousCropping", s)
            new = _crop(cropping, ta, aa, ref, "ContiguousCropping", s, anchor=[0])
            assert rna_tok & set(new[0]), (ref, s)
            if rna_tok & set(pre[0]):
                assert new == pre, (ref, s)
                n_same += 1
            else:
                n_off += 1
    assert n_off > 0, "the toy must reproduce RNA-less contiguous crops"
    # every draw RNA-less: exactly CONTIGUOUS_ANCHOR_ATTEMPTS draws, then the RNA-centred spatial crop
    calls = []
    real = cropping.get_continues_crop_index

    def never_rna(*a, **k):
        calls.append(1)
        return torch.arange(655, 655 + 64)  # the isolated protein chain 3

    cropping.get_continues_crop_index = never_rna
    try:
        bio = {"atom_array": aa, "token_array": ta, "pdb_id": "toy"}
        unit = pd.Series({"type": "interface", "chain_1_id": "c0", "chain_2_id": "c1"})
        for anchor_ids, want_calls, want_method in (
            (["c0"], cropping.CONTIGUOUS_ANCHOR_ATTEMPTS, "SpatialCropping"),
            (None, 1, "ContiguousCropping"),
        ):
            calls.clear()
            torch.manual_seed(0)
            r = DataPipeline.crop(
                one_sample=unit,
                bioassembly_dict=bio,
                crop_size=64,
                msa_featurizer=None,
                template_featurizer=None,
                method_weights=[1.0, 0.0, 0.0],
                contiguous_crop_complete_lig=True,
                spatial_crop_complete_lig=True,
                drop_last=True,
                remove_metal=True,
                rna_anchor_chain_ids=anchor_ids,
            )
            method, ta_c, aa_c, ref_tok = r[0], r[1], r[2], r[5]
            assert len(calls) == want_calls and method == want_method, (anchor_ids, len(calls), method)
            chains = set(aa_c[ta_c.get_annotation("centre_atom_index")].chain_id.tolist())
            if anchor_ids:
                assert "c0" in chains and "c1" in chains, chains
                assert ref_tok in rna_tok, ref_tok
            else:
                assert chains == {"c3"}, chains
    finally:
        cropping.get_continues_crop_index = real
    assert cropping.CONTIGUOUS_ANCHOR_ATTEMPTS == 5
    print(
        f"  contiguous: {n_same} crops unchanged, {n_off} RNA-less crops redrawn; fallback after "
        f"{cropping.CONTIGUOUS_ANCHOR_ATTEMPTS} draws reported as SpatialCropping"
    )


def _row(**kw):
    base = {
        "pdb_id": "1abc",
        "type": "interface",
        "chain_1_id": "A",
        "chain_2_id": "B",
        "sub_mol_1_type": "rna",
        "sub_mol_2_type": "prot",
    }
    return pd.Series({**base, **kw})


def test_dataset_anchor_chain_ids():
    class _Stub:
        pass

    s = _Stub()
    s.name, s.hybrid_anchor_min_ribo_frac = "stub", None
    s.hybrid_ribo_frac = {("1abc", "H"): 0.3, ("1abc", "K"): 0.6}
    s._hybrid_is_rna = lambda p, c: BaseSingleDataset._hybrid_is_rna(s, p, c)
    f = lambda r: BaseSingleDataset._rna_anchor_chain_ids(s, r)  # noqa: E731
    assert f(_row()) == ["A"]
    assert f(_row(sub_mol_1_type="prot", sub_mol_2_type="modified_rna")) == ["B"]
    assert f(_row(type="chain", chain_2_id=np.nan, sub_mol_2_type=np.nan)) == ["A"]
    assert f(_row(sub_mol_2_type="rna")) == ["A", "B"]
    assert f(_row(chain_1_id="H", sub_mol_1_type="dna_rna_hybrid")) == ["H"]  # key off: a hybrid counts as RNA
    s.hybrid_anchor_min_ribo_frac = 0.5
    assert f(_row(chain_1_id="H", sub_mol_1_type="dna_rna_hybrid", sub_mol_2_type="rna")) == ["B"]
    assert f(_row(chain_1_id="K", sub_mol_1_type="dna_rna_hybrid")) == ["K"]
    try:
        f(_row(chain_1_id="Z", sub_mol_1_type="dna_rna_hybrid"))
        raise AssertionError("an unscored hybrid chain must raise")
    except Exception as e:  # noqa: BLE001
        assert type(e).__name__ == "DataContractError", e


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
