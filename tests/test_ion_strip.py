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

"""Training-input strip of ions / crystallization aids (BaseSingleDataset._strip_ligands; base_info
strip_ligand_codes_tsv, ion_whitelist_tsv, whitelist_keep_prob; all off by default).

Strip ions and crystallization aids from TRAINING inputs, keep biological ligands; polyamines strip;
whitelisted ions (ion-riboswitch metals W1, G-quadruplex channel cations W2, protein structural Zn W4) kept in half the
draws. Toy arrays: bonded rule, per-entry coin, partner residues under allowed_mol_types (ALL partner residues, also
for a partner set the filter removes only partly), token bookkeeping, every hard error (atoms / tokens disagreeing in
both directions included), the whitelist manifest and the init-time pkl check (a pool pkl missing from the manifest or
changed since), StripInvariantError never resampled, the pool filter. Real pkls (core r3 / recent r3 through the real
_build_complex_dataset, each cell with its own whitelist + manifest, each entry with its own seeds): stripped codes
absent from the crop, whitelisted instances in ~50% of draws, the pre-crop token count drops by exactly the stripped
tokens, crops fill to the crop size when the stripped assembly is larger, allowed_mol_types {rna} and {rna, ligand} on
W1 / W2 / W4 entries and on 2AWE (K whose tetrads mix dna and rna guanines), a whitelist of the other cell or a manifest
that misses / mis-hashes a pool pkl fails at init, and with the keys unset the features equal those of a copy of the
module without the strip, byte for byte.
Run: PYTHONHASHSEED=0 PYTHONPATH=. python tests/test_ion_strip.py [toy]
"""

import copy
import hashlib
import importlib.util
import math
import os
import random
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from biotite.structure import AtomArray, BondList

from configs.configs_data import DATA_ROOT_DIR as D
from nucleo.data.pipeline.dataset import BaseSingleDataset, StripInvariantError, whitelist_manifest_path
from nucleo.data.tokenizer import Token, TokenArray
from nucleo.utils.cropping import CropData
from tests._pre_rename import exec_pre_rename

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CUR = os.path.join(REPO, "configs/resources")
CODES_TSV = os.path.join(CUR, "ligand_strip_codes.tsv")
WORK = os.environ.get("NUCLEO_RECENT_PDB_WORK", "")
# one whitelist per cell and pkl revision: core = the repo file; recent = a whitelist built on
# rna_pdb_recent/20261001/train_processed_r3 under $NUCLEO_RECENT_PDB_WORK, in place of <snapshot>/ion_whitelist.tsv
WL_TSV = {
    "core": os.path.join(CUR, "ion_whitelist_core_r3.tsv"),
    "recent": os.path.join(WORK, "ion_strip_fix/whitelist_recent/ion_whitelist.tsv"),
}
BEFORE = os.path.join(WORK, "ion_strip/before/dataset.py")  # a copy of dataset.py without the strip
_NEEDS_DATA = unittest.skipUnless(
    os.path.isdir(D) and os.path.isfile(WL_TSV["recent"]) and os.path.isfile(BEFORE),
    f"real-data inputs not found under {D!r} / {WORK!r} (set NUCLEO_DATA_ROOT, NUCLEO_RECENT_PDB_WORK)",
)


# ------------------------------------------------------------------------------------------------------------ toy
def _toy():
    """RNA chain A (3 nt x 2 atoms, C + O), MG (B, stripped), K (C, whitelisted, partner A:1), SPM (D, 3 atoms,
    stripped), GTP (E, kept), ACE bonded C-C to LIG (F, one molecule: the strip-code ACE stays), NCO bonded N-O to an
    RNA oxygen (G, in the RNA's molecule but linked without a carbon: a coordination deposited as covalent, stripped),
    BR (H, a lone halogen on an RNA carbon: a 5-bromo nucleotide, kept), a protein residue P:1 (2 atoms) plus a
    ligand-typed residue P:2 (NAG, kept) in the same chain, and a ZN (Z, whitelisted, partner P:1); SPM also carries a
    clash link C-O to the RNA (stripped). P:2 keeps chain P through an {rna, ligand} filter that removes P:1."""
    spec = [
        ("A", 1, "G", "rna", ["C", "O"]),
        ("A", 2, "C", "rna", ["C", "O"]),
        ("A", 3, "U", "rna", ["C", "O"]),
        ("B", 1, "MG", "ligand", ["MG"]),
        ("C", 1, "K", "ligand", ["K"]),
        ("D", 1, "SPM", "ligand", ["N", "C", "N"]),
        ("E", 1, "GTP", "ligand", ["C", "N"]),
        ("F", 1, "ACE", "ligand", ["C"]),
        ("F", 2, "LIG", "ligand", ["C"]),
        ("G", 1, "NCO", "ligand", ["CO", "N"]),
        ("H", 1, "BR", "ligand", ["BR"]),
        ("P", 1, "CYS", "protein", ["C", "S"]),
        ("Z", 1, "ZN", "ligand", ["ZN"]),
        ("P", 2, "NAG", "ligand", ["C"]),
    ]
    n = sum(len(s[4]) for s in spec)
    aa = AtomArray(n)
    ann = {k: [] for k in ("chain_id", "res_id", "res_name", "mol_type", "mol_id", "element")}
    mol_of = {"A": 0, "B": 1, "C": 2, "D": 0, "E": 4, "F": 5, "G": 0, "H": 0, "P": 7, "Z": 8}  # NAG: a glycan on P
    tokens, i = [], 0
    for ch, rid, rn, mt, els in spec:
        na = len(els)
        idx = list(range(i, i + na))
        for e in els:
            ann["chain_id"].append(ch)
            ann["res_id"].append(rid)
            ann["res_name"].append(rn)
            ann["mol_type"].append(mt)
            ann["mol_id"].append(mol_of[ch])
            ann["element"].append(e)
        if mt in ("rna", "protein"):
            tokens.append(Token(len(tokens), atom_indices=idx, centre_atom_index=idx[0]))
        else:
            tokens += [Token(len(tokens) + k, atom_indices=[j], centre_atom_index=j) for k, j in enumerate(idx)]
        i += na
    for k, v in ann.items():
        aa.set_annotation(k, np.array(v, dtype=int if k in ("res_id", "mol_id") else None))
    aa.coord = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    # bonds: within RNA, within SPM + SPM C - RNA O (a clash link), GTP, ACE-LIG (F, C-C), within NCO + NCO N - RNA O
    # (N-O), BR - RNA C
    aa.bonds = BondList(
        n,
        np.array(
            [
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 4],
                [4, 5],
                [8, 9],
                [9, 10],
                [9, 3],
                [11, 12],
                [13, 14],
                [15, 16],
                [16, 1],
                [17, 0],
            ]
        ),
    )
    return {"atom_array": aa, "token_array": TokenArray(tokens), "pdb_id": "toy1"}


N_TOY_TOKENS = 18
TOY_WL = {"toy1": {("C", 1, "K"): frozenset({("A", 1)}), ("Z", 1, "ZN"): frozenset({("P", 1)})}}


class _Stub:
    name = "toy"
    strip_codes = frozenset({"MG", "K", "SPM", "ACE", "NCO", "BR", "ZN"})
    whitelist_keep_prob = 0.5
    last_strip_info = None
    _bonded_strip_keep = staticmethod(BaseSingleDataset._bonded_strip_keep)

    def __init__(self, allowed=()):
        self.ion_whitelist = copy.deepcopy(TOY_WL)
        self.allowed_mol_types = set(allowed)


def _unit(c1="A", c2="", typ="chain"):
    return pd.Series({"pdb_id": "toy1", "chain_1_id": c1, "chain_2_id": c2, "type": typ})


def _filter_mol_types(bio, allowed):
    """process_one's allowed_mol_types step (tokens whose centre atom has an allowed mol_type), for the toy."""
    if not allowed:
        return bio
    ta, aa = bio["token_array"], bio["atom_array"]
    keep = np.isin(aa[ta.get_annotation("centre_atom_index")].mol_type, sorted(allowed))
    bio["token_array"], bio["atom_array"], _, _ = CropData.select_by_token_indices(
        token_array=ta, atom_array=aa, selected_token_indices=np.where(keep)[0]
    )
    return bio


def _strip(stub, bio, unit=None):
    BaseSingleDataset._strip_ligands(
        stub, unit if unit is not None else _unit(), _filter_mol_types(bio, stub.allowed_mol_types)
    )
    return bio


def _names(bio):
    aa = bio["atom_array"]
    return sorted(set(aa.res_name[aa.mol_type == "ligand"]))


def _raises(exc, fn, text=""):
    try:
        fn()
    except exc as e:
        assert text in str(e), (text, str(e))
        return str(e)
    raise AssertionError(f"expected {exc.__name__} ({text})")


def test_toy_strip_and_coin():
    stub = _Stub()
    heads = 0
    for s in range(400):
        random.seed(s)
        bio = _strip(stub, _toy())
        info = stub.last_strip_info
        kept = info["whitelist_kept"]
        heads += kept
        names = _names(bio)
        assert "MG" not in names and "SPM" not in names and "NCO" not in names, names
        assert (
            ("K" in names) == kept and ("ZN" in names) == kept and {"GTP", "ACE", "LIG", "BR", "NAG"} <= set(names)
        ), names
        assert len(bio["token_array"]) == N_TOY_TOKENS - 1 - 3 - 2 - (0 if kept else 2), len(bio["token_array"])
        assert info["stripped_tokens"] == (6 if kept else 8) and info["bonded_kept"] == 2, info
        assert info["whitelist"] == 2 and info["whitelist_partner_lost"] == 0, info
        aa = bio["atom_array"]
        # token -> atom bookkeeping and bonds survive: every centre atom of a kept token points at its own atoms
        for t in bio["token_array"]:
            assert t.centre_atom_index in t.atom_indices and max(t.atom_indices) < len(aa)
        b = aa.bonds.as_array()[:, :2]
        assert len(b) == 8 and (aa.mol_id[b[:, 0]] == aa.mol_id[b[:, 1]]).all(), b
    assert 160 <= heads <= 240, heads  # Binomial(400, 0.5): 4.9 sd either side
    for p, expect in ((0.0, 0), (1.0, 400)):
        stub.whitelist_keep_prob = p
        n = 0
        for s in range(400):
            random.seed(s)
            _strip(stub, _toy())
            n += stub.last_strip_info["whitelist_kept"]
        assert n == expect, (p, n)


def test_toy_allowed_mol_types():
    """The strip runs on what allowed_mol_types left: {rna} removes every ligand (no coin, no error); {rna, ligand}
    removes the protein residue P:1 (chain P stays through its NAG), so the ZN (partner P:1) is stripped in every draw
    and only the K (partner A:1) takes the coin."""
    stub = _Stub(allowed={"rna"})
    st = random.getstate()
    bio = _strip(stub, _toy())
    assert random.getstate() == st, "no eligible whitelisted instance: no coin"
    info = stub.last_strip_info
    assert _names(bio) == [] and len(bio["token_array"]) == 3, _names(bio)
    assert info["whitelist"] == 0 and info["whitelist_kept"] is None and info["whitelist_partner_lost"] == 0, info
    stub = _Stub(allowed={"rna", "ligand"})
    heads = 0
    for s in range(400):
        random.seed(s)
        bio = _strip(stub, _toy())
        info = stub.last_strip_info
        names = _names(bio)
        assert "ZN" not in names and "CYS" not in set(bio["atom_array"].res_name), names
        assert "P" in set(bio["atom_array"].chain_id), "the NAG keeps chain P: partner residues, not chains"
        assert ("K" in names) == info["whitelist_kept"], (names, info)
        assert info["whitelist"] == 1 and info["whitelist_partner_lost"] == 1, info
        heads += info["whitelist_kept"]
    assert 160 <= heads <= 240, heads
    # a whitelist whose only instance lost its partner draws no coin
    stub.ion_whitelist = {"toy1": {("Z", 1, "ZN"): frozenset({("P", 1)})}}
    st = random.getstate()
    _strip(stub, _toy())
    assert random.getstate() == st and stub.last_strip_info["whitelist_kept"] is None
    # the protein-only view keeps no ligand either
    stub = _Stub(allowed={"protein"})
    bio = _strip(stub, _toy())
    assert _names(bio) == [] and stub.last_strip_info["whitelist_kept"] is None


def test_toy_partner_set_partly_removed():
    """An instance is eligible only while ALL of its partner residues are in the array, not any: a ZN held by the protein
    residue P:1 AND the nucleotide A:2 loses P:1 to the {rna, ligand} filter while A:2 stays, so it is stripped in every
    draw and only the K takes the coin; with no filter both partners are there and it takes the coin with the K."""
    wl = {"toy1": {("C", 1, "K"): frozenset({("A", 1)}), ("Z", 1, "ZN"): frozenset({("P", 1), ("A", 2)})}}
    stub = _Stub(allowed={"rna", "ligand"})
    stub.ion_whitelist = wl
    heads = 0
    for s in range(400):
        random.seed(s)
        bio = _strip(stub, _toy())
        info = stub.last_strip_info
        aa = bio["atom_array"]
        assert ("A", 2) in set(zip(aa.chain_id.tolist(), aa.res_id.tolist())) and "CYS" not in set(aa.res_name)
        assert "ZN" not in _names(bio), (s, info)
        assert info["whitelist"] == 1 and info["whitelist_partner_lost"] == 1, info
        assert ("K" in _names(bio)) == info["whitelist_kept"]
        heads += info["whitelist_kept"]
    assert 160 <= heads <= 240, heads
    stub = _Stub()
    stub.ion_whitelist = wl
    kept = 0
    for s in range(400):
        random.seed(s)
        bio = _strip(stub, _toy())
        info = stub.last_strip_info
        assert info["whitelist"] == 2 and info["whitelist_partner_lost"] == 0, info
        assert ("ZN" in _names(bio)) == ("K" in _names(bio)) == info["whitelist_kept"], info
        kept += info["whitelist_kept"]
    assert 160 <= kept <= 240, kept


def _retoken(bio, atoms_of):
    """bio with its tokens re-cut: atoms_of maps a token index to its new atom indices (None drops the token)."""
    toks = []
    for i, t in enumerate(bio["token_array"]):
        idx = atoms_of.get(i, list(t.atom_indices))
        if idx is not None:
            toks.append(Token(len(toks), atom_indices=idx, centre_atom_index=t.centre_atom_index))
    bio["token_array"] = TokenArray(toks)
    return bio


def test_toy_tokens_disagree():
    """Stripped atoms must be exactly the atoms of the dropped tokens, else StripInvariantError (never a ValueError,
    which __getitem__ would resample): a strip-code atom under a kept token (the MG atom folded into the RNA token of
    A:3) and a kept atom under a stripped token (an A:3 atom added to the MG token)."""
    stub = _Stub()
    stub.ion_whitelist = {}
    bio = _toy()
    aa, ta = bio["atom_array"], bio["token_array"]
    centre = ta.get_annotation("centre_atom_index")
    t_mg = int(np.where(aa.res_name[centre] == "MG")[0][0])
    t_a3 = int(np.where((aa.chain_id[centre] == "A") & (aa.res_id[centre] == 3))[0][0])
    mg, a3 = list(ta[t_mg].atom_indices), list(ta[t_a3].atom_indices)
    for atoms_of in ({t_a3: a3 + mg, t_mg: None}, {t_mg: mg + a3[-1:]}):
        _raises(
            StripInvariantError, lambda: _strip(stub, _retoken(_toy(), atoms_of)), "stripped atoms and tokens disagree"
        )
    _strip(stub, _retoken(_toy(), {}))  # the re-cut itself is not the trigger


def test_toy_no_whitelist_and_invariants():
    stub = _Stub()
    stub.ion_whitelist = {}
    st = random.getstate()
    bio = _strip(stub, _toy())
    assert random.getstate() == st, "an entry without whitelisted instances must not draw a coin"
    assert _names(bio) == ["ACE", "BR", "GTP", "LIG", "NAG"] and stub.last_strip_info["whitelist_kept"] is None
    # an instance missing from the array (the pkl changed after the init check): StripInvariantError
    stub.ion_whitelist = {"toy1": {("C", 1, "K"): frozenset({("A", 1)}), ("C", 2, "K"): frozenset({("A", 1)})}}
    _raises(StripInvariantError, lambda: _strip(stub, _toy()), "expected 2")
    stub.allowed_mol_types = {"rna", "ligand"}
    _raises(StripInvariantError, lambda: _strip(stub, _toy()), "expected 2")
    stub.allowed_mol_types = set()
    stub.ion_whitelist = {}
    _raises(StripInvariantError, lambda: _strip(stub, _toy(), _unit("A", "D", "interface")), "anchor chain")
    stub.strip_codes = frozenset({"G", "C", "U", "MG"})  # polymer residues are never stripped (mol_type rna)
    bio = _strip(stub, _toy())
    assert len(bio["token_array"]) == N_TOY_TOKENS - 1 and "MG" not in _names(bio)


def test_getitem_never_resamples_invariant():
    """random_sample_if_failed resamples ordinary failures, never a StripInvariantError."""

    class Probe(BaseSingleDataset):
        def __init__(self, exc):
            self.random_sample_if_failed = True
            self.return_atom_token_array = False
            self.error_dir = None
            self.indices_list = list(range(5))
            self.exc, self.calls = exc, 0

        def process_one(self, idx, return_atom_token_array=False):
            self.calls += 1
            if self.calls == 1:
                raise self.exc
            return {"idx": idx}

    p = Probe(ValueError("ordinary"))
    assert "idx" in p[0] and p.calls == 2
    p = Probe(StripInvariantError("invariant"))
    _raises(StripInvariantError, lambda: p[0], "invariant")
    assert p.calls == 1


def _cfg_stub(**kw):
    class S:
        name = "cfg"
        group_by_pdb_id = find_eval_chain_interface = find_pocket = use_reference_chains_only = False

    s = S()
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def _wl_frame(**kw):
    row = {
        "pdb_id": "1ABC",
        "chain_id": "C",
        "res_id": "1",
        "code": "K",
        "partner_residues": "A:5,B.1:12",
        "pkl_sha256": "ab",
    }
    row.update(kw)
    return pd.DataFrame([row])


def test_load_config_errors():
    load = BaseSingleDataset._load_strip_config
    assert load(_cfg_stub(), {}) == (None, None, None, None)
    with tempfile.TemporaryDirectory() as d:
        codes = os.path.join(d, "codes.tsv")
        pd.DataFrame({"code": ["MG", "K", "GTP"], "action": ["strip", "strip", "keep"]}).to_csv(
            codes, sep="\t", index=False
        )
        wl = os.path.join(d, "wl.tsv")
        _wl_frame().to_csv(wl, sep="\t", index=False)
        c, w, p, h = load(_cfg_stub(), {"strip_ligand_codes_tsv": codes, "ion_whitelist_tsv": wl})
        assert c == {"MG", "K"} and w == {"1abc": {("C", 1, "K"): frozenset({("A", 5), ("B.1", 12)})}} and p == 0.5
        assert h == {"1abc": "ab"}
        assert load(_cfg_stub(), {"strip_ligand_codes_tsv": codes})[1:] == ({}, None, {})
        assert (
            load(_cfg_stub(), {"strip_ligand_codes_tsv": codes, "ion_whitelist_tsv": wl, "whitelist_keep_prob": 0.25})[
                2
            ]
            == 0.25
        )
        _raises(FileNotFoundError, lambda: load(_cfg_stub(), {"strip_ligand_codes_tsv": codes + "x"}), "declared")
        _raises(
            FileNotFoundError,
            lambda: load(_cfg_stub(), {"strip_ligand_codes_tsv": codes, "ion_whitelist_tsv": wl + "x"}),
            "declared",
        )
        _raises(ValueError, lambda: load(_cfg_stub(), {"ion_whitelist_tsv": wl}), "need strip_ligand_codes_tsv")
        _raises(ValueError, lambda: load(_cfg_stub(), {"whitelist_keep_prob": 0.5}), "need strip_ligand_codes_tsv")
        _raises(
            ValueError,
            lambda: load(_cfg_stub(), {"strip_ligand_codes_tsv": codes, "whitelist_keep_prob": 0.5}),
            "needs ion_whitelist_tsv",
        )
        _raises(
            ValueError,
            lambda: load(
                _cfg_stub(), {"strip_ligand_codes_tsv": codes, "ion_whitelist_tsv": wl, "whitelist_keep_prob": 1.5}
            ),
            "outside",
        )
        for flag in ("group_by_pdb_id", "find_eval_chain_interface", "find_pocket"):
            _raises(
                ValueError,
                lambda: load(_cfg_stub(**{flag: True}), {"strip_ligand_codes_tsv": codes}),
                "training sets only",
            )
        _raises(
            ValueError,
            lambda: load(_cfg_stub(use_reference_chains_only=True), {"strip_ligand_codes_tsv": codes}),
            "use_reference_chains_only",
        )
        bad = os.path.join(d, "bad.tsv")
        for frame, text in (
            (_wl_frame(code="GTP"), "not strip codes"),
            (_wl_frame(partner_residues=""), "without partner"),
            (_wl_frame(pkl_sha256=""), "without partner"),
            (_wl_frame().drop(columns=["partner_residues"]), "needs columns"),
            (pd.concat([_wl_frame(), _wl_frame(res_id="2", pkl_sha256="cd")]), "more than one pkl_sha256"),
            (pd.concat([_wl_frame(), _wl_frame()]), "duplicate"),
        ):
            frame.to_csv(bad, sep="\t", index=False)
            _raises(
                ValueError, lambda: load(_cfg_stub(), {"strip_ligand_codes_tsv": codes, "ion_whitelist_tsv": bad}), text
            )
        pd.DataFrame({"code": ["MG", "MG"], "action": ["strip", "keep"]}).to_csv(bad, sep="\t", index=False)
        _raises(ValueError, lambda: load(_cfg_stub(), {"strip_ligand_codes_tsv": bad}), "duplicate")
        pd.DataFrame({"code": ["MG"], "action": ["drop"]}).to_csv(bad, sep="\t", index=False)
        _raises(ValueError, lambda: load(_cfg_stub(), {"strip_ligand_codes_tsv": bad}), "strip / keep")


def test_load_manifest():
    """The manifest beside a whitelist (<whitelist>.manifest.tsv: every pkl the whitelist builder scanned): required
    with a whitelist, parsed to {pdb_id: sha256}."""
    lm = BaseSingleDataset._load_whitelist_manifest
    assert lm(_cfg_stub(), None) is None and lm(_cfg_stub(), "") is None
    with tempfile.TemporaryDirectory() as d:
        wl = os.path.join(d, "ion_whitelist.tsv")
        _wl_frame().to_csv(wl, sep="\t", index=False)
        mf = whitelist_manifest_path(wl)
        assert mf == os.path.join(d, "ion_whitelist.manifest.tsv"), mf
        _raises(FileNotFoundError, lambda: lm(_cfg_stub(), wl), "has no manifest")
        pd.DataFrame({"pdb_id": ["1ABC", "2xyz"], "sha256": ["ab", "cd"]}).to_csv(mf, sep="\t", index=False)
        assert lm(_cfg_stub(), wl) == {"1abc": "ab", "2xyz": "cd"}
        for frame, text in (
            (pd.DataFrame({"pdb_id": ["1abc"], "sha": ["ab"]}), "needs columns"),
            (pd.DataFrame({"pdb_id": ["1abc", "1ABC"], "sha256": ["ab", "ab"]}), "duplicate"),
            (pd.DataFrame({"pdb_id": ["1abc"], "sha256": [""]}), "without sha256"),
        ):
            frame.to_csv(mf, sep="\t", index=False)
            _raises(ValueError, lambda: lm(_cfg_stub(), wl), text)


def test_init_pkl_check():
    """_check_whitelist_pkls: every whitelisted entry needs a pkl in bioassembly_dict_dir; every POOL entry, whitelisted
    or not, needs a manifest row with its pkl's sha256 (a pkl added or rebuilt after the whitelist could hold an ion the
    whitelist never judged); whitelisted pool entries also need the whitelist's pkl_sha256. A mismatch is a ValueError
    at construction, before any draw."""
    with tempfile.TemporaryDirectory() as d:
        body = {"1abc": b"one", "2xyz": b"two", "3qqq": b"three"}  # 3qqq: a pool entry without a whitelisted ion
        for p, b in body.items():
            with open(os.path.join(d, f"{p}.pkl.gz"), "wb") as fh:
                fh.write(b)
        sha = {p: hashlib.sha256(b).hexdigest() for p, b in body.items()}
        wl_sha = {p: sha[p] for p in ("1abc", "2xyz")}

        def stub(shas, pool, manifest=sha, root=d):
            class S:
                name = "chk"

            s = S()
            s.bioassembly_dict_dir, s.ion_whitelist_sha256, s.ion_whitelist_manifest = root, shas, manifest
            s.indices_list = pd.DataFrame({"pdb_id": pool})
            return s

        chk = BaseSingleDataset._check_whitelist_pkls
        chk(stub(wl_sha, ["1abc", "2xyz", "3QQQ"]))
        chk(stub({}, ["3qqq"]))  # no whitelisted entry: the pool is still checked against the manifest
        # 2xyz is not in the pool: present, not hashed, needs no manifest row
        chk(stub({**wl_sha, "2xyz": "0" * 64}, ["1abc", "3qqq"], manifest={"1abc": sha["1abc"], "3qqq": sha["3qqq"]}))
        _raises(
            ValueError,
            lambda: chk(stub({**wl_sha, "2xyz": "0" * 64}, ["1ABC", "2xyz"])),
            "differs from ion_whitelist_tsv's pkl_sha256",
        )
        # the two manifest failures, on the pool entry without a whitelisted ion
        _raises(
            ValueError,
            lambda: chk(stub(wl_sha, ["1abc", "3qqq"], manifest={"1abc": sha["1abc"], "2xyz": sha["2xyz"]})),
            "1 of 2 pool entries are not in the whitelist manifest",
        )
        _raises(
            ValueError,
            lambda: chk(stub(wl_sha, ["1abc", "3qqq"], manifest={**sha, "3qqq": "0" * 64})),
            "1 of 2 pool entries have a pkl whose sha256 differs from the whitelist manifest",
        )
        with open(os.path.join(d, "3qqq.pkl.gz"), "wb") as fh:  # the pkl rebuilt after the whitelist
            fh.write(b"three, rebuilt")
        _raises(ValueError, lambda: chk(stub(wl_sha, ["3qqq"])), "differs from the whitelist manifest")
        _raises(ValueError, lambda: chk(stub({**wl_sha, "9zzz": "0" * 64}, ["1abc"])), "no pkl")
        _raises(ValueError, lambda: chk(stub(wl_sha, ["1abc"], root=None)), "needs bioassembly_dict_dir")


def test_pool_filter():
    cols = [
        "pdb_id",
        "type",
        "chain_1_id",
        "chain_2_id",
        "mol_1_type",
        "mol_2_type",
        "sub_mol_1_type",
        "sub_mol_2_type",
        "cluster_1_id",
        "cluster_2_id",
        "num_tokens",
        "eval_type",
    ]
    rows = [
        ("1x", "chain", "A", "", "nuc", "", "rna", "", "GGC", "", "50", "intra_rna"),
        ("1x", "interface", "A", "B", "nuc", "ligand", "rna", "non_bonded_ligand", "GGC", "SPM", "50", "rna_ligand"),
        ("1x", "interface", "C", "A", "ligand", "nuc", "non_bonded_ligand", "rna", "NCO", "GGC", "50", "ligand_rna"),
        ("1x", "interface", "A", "D", "nuc", "ligand", "rna", "non_bonded_ligand", "GGC", "GTP", "50", "rna_ligand"),
        ("1x", "interface", "A", "E", "nuc", "ligand", "rna", "glycans", "GGC", "NAG_SPM", "50", "rna_ligand"),
        ("1x", "interface", "A", "F", "nuc", "ligand", "rna", "glycans", "GGC", "SPM_SPM", "50", "rna_ligand"),
        ("1x", "interface", "G", "H", "prot", "ions", "prot", "ions", "MKV", "ZN", "50", "protein_ions"),
        ("1x", "chain", "Z", "", "ions", "", "ions", "", "NA", "", "50", "intra_ions"),
    ]
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "idx.csv")
        pd.DataFrame(rows, columns=cols).to_csv(f, index=False)

        def pool(codes):
            class S:
                name, pdb_list, max_n_token, min_n_token, limits = None, None, -1, -1, -1
                require_rna_anchor = drop_aid_ligand_anchors = False
                allowed_mol_types, exclusion_dict = set(), {}
                group_by_pdb_id = sort_by_n_token = find_eval_chain_interface = False
                print_data_stats = staticmethod(lambda df: None)
                strip_codes = codes

            return BaseSingleDataset.read_indices_list(S(), f)

        assert len(pool(None)) == 8
        kept = pool(frozenset({"SPM", "NCO", "ZN", "NA"}))
        assert sorted(zip(kept.chain_1_id, kept.chain_2_id.fillna(""))) == [("A", ""), ("A", "D"), ("A", "E")], kept


# ------------------------------------------------------------------------------------------------------- real pkls
REAL = {  # entry -> why it is here
    # 6cih: IRI linked N-O to RNA, 6p2h: NCO on a phosphate, 8t2s: NH4 on G O6 (all stripped); 1o9m: P24 carbon-
    # linked inside the antibiotic, 1mhk: 5-bromo (BR on C5) (kept); 4y1i W1, 4kzd / 6e80 W2
    "core": ["4y1i", "1evv", "1ajf", "4kzd", "6e80", "6cih", "6p2h", "8t2s", "1o9m", "1mhk"],
    "recent": ["9hrd"],  # W2 with a GTP guanine in the tetrad (a ligand partner residue)
}
ALLOWED_ARMS = (("rna",), ("rna", "ligand"))
# W1, W2, W2 (+ the cell's W4 entry, added below); 5l1z: W4 Zn on a protein chain that an ACE cap (ligand-typed) keeps
# through the {rna, ligand} filter, so only a residue-level partner check strips it
ALLOWED_PDBS = {"core": ["4y1i", "4kzd", "5l1z"], "recent": ["9hrd"]}
FILL_CROP = 64
# base_info keys of train_pdb that _real_dataset keeps (it sets the others itself)
VEHICLE_KEYS = (
    "mmcif_dir",
    "random_sample_if_failed",
    "max_n_token",
    "reassign_continuous_chain_ids",
    "allowed_mol_types",
    "require_rna_anchor",
)


def _real_configs():
    sys.argv = [
        "t",
        "--project",
        "p",
        "--run_name",
        "r",
        "--base_dir",
        tempfile.mkdtemp(),
        "--eval_interval",
        "1",
        "--log_interval",
        "1",
        "--max_steps",
        "1",
        "--model_name",
        "protenix_base_default_v1.0.0",
        "--data.num_dl_workers",
        "0",
        "--data.train_sets",
        "train_pdb",
        "--data.train_sampler.train_sample_weights",
        "1",
        "--data.test_sets",
        "none",
        "--train_crop_size",
        "512",
        "--data.msa.enable",
        "true",
        "--data.msa.enable_rna_msa",
        "true",
        "--data.template.enable_3D",
        "true",
        "--data.chemical_mapping.enable_1D",
        "false",
        "--data.chemical_mapping.enable_2D",
        "false",
    ]
    from ml_collections.config_dict import ConfigDict
    from configs.configs_base import configs as cb
    from configs.configs_data import data_configs
    from configs.configs_model_type import model_configs
    from nucleo.config import parse_configs, parse_sys_args

    configs = parse_configs({**cb, **{"data": data_configs}}, parse_sys_args())
    configs.update(ConfigDict(model_configs[configs.model_name]))
    return configs


def _real_dataset(configs, cell, strip, pdbs, mode="train", allowed=(), wl_tsv=None):
    """train_pdb's entry with its base_info cut to VEHICLE_KEYS, re-pointed in memory at the cell's r3 set and
    restricted to pdbs; random_sample_if_failed off so a failure is never hidden by a resample."""
    import nucleo.data.dataloader_rna as dlr
    from ml_collections.config_dict import ConfigDict

    root = {"core": f"{D}/rna_pdb_core", "recent": f"{D}/rna_pdb_recent/20261001"}[cell]
    c = copy.deepcopy(configs)
    cfg = c.data.train_pdb
    with cfg.unlocked():
        cfg.base_info = ConfigDict({k: cfg.base_info[k] for k in VEHICLE_KEYS})
        cfg.msa = ConfigDict({"rna": dict(cfg.msa.rna)})
        bi = cfg.base_info
        bi.mmcif_dir = os.environ.get("NUCLEO_PDB_MMCIF_DIR", "") + "/"
        bi.bioassembly_dict_dir = f"{root}/train_processed_r3/"
        bi.indices_fpath = f"{root}/train_processed_indices_r3.csv"
        lst = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        lst.write("\n".join(pdbs) + "\n")
        lst.close()
        bi.pdb_list = lst.name
        bi.random_sample_if_failed = False
        bi.templates_dir_mmseqs = f"{root}/templates_mmseqs_r3"
        for k, v in {
            "template_pool_size": 10,
            "template_gate_feature": "local_identity",
            "template_min_similarity": 0.9,
            "template_min_aligned": 25,
            "template_min_aligned_frac": 0.8,
            "require_rna_anchor": True,
            "drop_aid_ligand_anchors": True,
        }.items():
            bi[k] = v
        if allowed:
            bi.allowed_mol_types = list(allowed)
        if strip:
            bi.strip_ligand_codes_tsv = CODES_TSV
            bi.ion_whitelist_tsv = wl_tsv or WL_TSV[cell]
            bi.whitelist_keep_prob = 0.5
        cfg.cluster_based_sample_reweighting.enable = False
        cfg.msa.rna.seq_to_pdb_idx_path = f"{root}/msa_r2/RNA_MSA_seq_to_pdb_idx.json"
        cfg.msa.rna.rna_msa_dir = f"{root}/msa_r2/RNA_MSA"
        cfg.msa.prot = ConfigDict(
            {
                "pairing_db": "pairing",
                "non_pairing_db": "non_pairing",
                "pdb_mmseqs_dir": f"{root}/msa_r2/protein_MSA",
                "seq_to_pdb_idx_path": f"{root}/msa_r2/protein_seq_to_dir.json",
                "indexing_method": "sequence",
            }
        )
    return dlr._build_complex_dataset(c, "train_pdb", mol_types={"rna", "dna"}, mode=mode).base_dataset


def _seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _entry_seed(cell, pdb, stream, s):
    """Seed of draw s of one entry and stream: every entry gets its own coin sequence (a shared range(n) would replay
    one sequence for every entry and make the per-entry keep-rate checks one check), stable across processes (sha256,
    not the per-process str hash)."""
    return int(hashlib.sha256(f"{cell}/{pdb}/{stream}/{s}".encode()).hexdigest()[:8], 16)


def _binom_ok(heads, n, p=0.5, z=4.0):
    """heads within z sd of Binomial(n, p): with independent sequences there are ~15 such checks per run, and 4 sd keeps
    the chance of any false alarm below 0.1%."""
    return abs(heads - n * p) <= z * math.sqrt(n * p * (1 - p))


def _equal(a, b, path=""):
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), (path, sorted(set(a) ^ set(b)))
        for k in a:
            _equal(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), path
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b), path
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _equal(x, y, f"{path}[{i}]")
    else:
        assert a == b, (path, a, b)


def _carbon_linked(aa, cand):
    """Independent re-derivation of the loader's bonded rule on residues: a strip-code residue without a metal is kept
    when an inter-residue bond with a carbon on either side links it to a kept protein / ligand residue (or, for a lone
    halogen, to any residue), directly or through strip-code residues kept that way."""
    METAL = {
        "MG",
        "MN",
        "ZN",
        "CO",
        "NI",
        "FE",
        "CU",
        "CA",
        "NA",
        "K",
        "SR",
        "BA",
        "CD",
        "OS",
        "IR",
        "RH",
        "W",
        "TA",
        "PT",
        "AU",
        "HG",
        "PB",
        "TL",
        "CS",
        "RB",
        "LI",
        "AG",
        "SM",
        "TB",
        "RU",
        "AL",
        "V",
        "MO",
    }
    res = np.array([f"{c}|{r}" for c, r in zip(aa.chain_id, aa.res_id)])
    el = np.char.upper(aa.element.astype(str))
    strip_res = set(res[cand])
    metal = set(res[cand & np.isin(el, sorted(METAL))])
    size = pd.Series(res).value_counts()
    halogen = {r for r in strip_res if size[r] == 1 and el[res == r][0] in ("F", "CL", "BR", "I")}
    kind = dict(zip(res, aa.mol_type))
    nbr = {}
    for x, y in aa.bonds.as_array()[:, :2]:
        if res[x] != res[y] and "C" in (el[x], el[y]):
            nbr.setdefault(res[x], set()).add(res[y])
            nbr.setdefault(res[y], set()).add(res[x])
    seen = set()
    todo = [r for r in nbr if r not in strip_res]
    while todo:
        r = todo.pop()
        for q in nbr.get(r, ()):
            if q in strip_res and q not in seen and q not in metal and (kind[r] not in ("rna", "dna") or q in halogen):
                seen.add(q)
                todo.append(q)
    return cand & np.isin(res, sorted(seen))


def _wl_by_pdb(cell):
    wl = pd.read_csv(WL_TSV[cell], sep="\t", dtype=str, keep_default_na=False)
    return wl, {
        p: {
            (c, int(r), n): frozenset((x.rsplit(":", 1)[0], int(x.rsplit(":", 1)[1])) for x in pr.split(","))
            for c, r, n, pr in zip(g.chain_id, g.res_id, g.code, g.partner_residues)
        }
        for p, g in wl.groupby(wl.pdb_id.str.lower())
    }


class _Stop(Exception):
    pass


def _precrop(ds, idx, seed, crop_size=None, full=False):
    """process_one up to the crop (the real allowed_mol_types filter + strip), returning the pre-crop arrays; with
    full=True the draw completes (crop_size overrides the cell's) and the cropped arrays are returned too."""
    seen = {}
    orig, cfgs = ds.crop, ds.cropping_configs

    def spy(sample_indice, bioassembly_dict, **kw):
        seen["ta"], seen["aa"] = bioassembly_dict["token_array"], bioassembly_dict["atom_array"]
        if not full:
            raise _Stop()
        return orig(sample_indice=sample_indice, bioassembly_dict=bioassembly_dict, **kw)

    ds.crop = spy
    if crop_size:
        ds.cropping_configs = {**cfgs, "crop_size": crop_size}
    out = None
    try:
        _seed(seed)
        out = ds.process_one(idx, return_atom_token_array=full)
    except _Stop:
        pass
    finally:
        ds.crop = orig
        ds.cropping_configs = cfgs
    return seen["ta"], seen["aa"], out


def _fill_eligible(ta, aa, crop_size):
    """The stripped assembly fills any crop exactly: more polymer tokens than crop_size and one token per residue
    (no multi-token ligand or modified residue for complete-ligand cropping to trim)."""
    n_res = len(set(zip(aa.chain_id.tolist(), aa.res_id.tolist())))
    poly = int((aa[ta.get_annotation("centre_atom_index")].mol_type != "ligand").sum())
    return len(ta) == n_res and poly > crop_size


@_NEEDS_DATA
def test_real_pkls(n_coin=200, n_full=6, n_fill=8):
    configs = _real_configs()
    codes = pd.read_csv(CODES_TSV, sep="\t", dtype=str, keep_default_na=False)
    strip_codes = set(codes.code[codes.action == "strip"])
    report, fill, coins = [], [], {}
    for cell in ("core", "recent"):
        wl, wl_of = _wl_by_pdb(cell)
        root = {"core": f"{D}/rna_pdb_core", "recent": f"{D}/rna_pdb_recent/20261001"}[cell]
        tok = pd.read_csv(f"{root}/train_processed_indices_r3.csv", usecols=["pdb_id", "num_tokens"], dtype=str)
        tok = tok.assign(n=tok.num_tokens.astype(int)).groupby(tok.pdb_id.str.lower()).n.max()
        w4 = sorted(set(wl[wl.tier == "W4"].pdb_id.str.lower()), key=lambda q: tok.get(q, 10**9))
        w4_pdb = [q for q in w4 if tok.get(q, 10**9) <= 2048][:1]
        pdbs = REAL[cell] + w4_pdb
        ds = _real_dataset(configs, cell, True, pdbs)
        df = ds.indices_list
        assert sorted(df.pdb_id.str.lower().unique()) == sorted(pdbs), (sorted(df.pdb_id.unique()), pdbs)
        for p in pdbs:
            idx = int(np.where(df.pdb_id.str.lower() == p)[0][0])
            unit, bio0, _ = ds._get_bioassembly_data(idx)
            aa0 = bio0["atom_array"]
            cand = (aa0.mol_type == "ligand") & np.isin(aa0.res_name, sorted(strip_codes))
            bonded = _carbon_linked(aa0, cand)  # strip-code residues covalently part of a kept molecule
            bonded_keys = set(zip(aa0.chain_id[bonded], aa0.res_id[bonded].tolist(), aa0.res_name[bonded]))
            centre0 = bio0["token_array"].get_annotation("centre_atom_index")
            exp = int((cand & ~bonded)[centre0].sum())  # tokens the strip removes when the coin strips the whitelist
            n_tok0 = len(bio0["token_array"])
            mine = set(wl_of.get(p, {}))
            heads, drops, seq = 0, set(), []
            for s in range(n_coin):  # pre-crop strip only: the coin and the token arithmetic
                _seed(_entry_seed(cell, p, "coin", s))
                unit, bio, _ = ds._get_bioassembly_data(idx)
                ds._strip_ligands(unit, bio)
                info = ds.last_strip_info
                aa = bio["atom_array"]
                left = set(zip(aa.chain_id, aa.res_id.tolist(), aa.res_name))
                kept_wl = mine & left
                assert kept_wl in (set(), mine), (p, len(kept_wl), len(mine))
                heads += bool(info["whitelist_kept"])
                seq.append(bool(info["whitelist_kept"]))
                rest = (aa.mol_type == "ligand") & np.isin(aa.res_name, sorted(strip_codes))
                rest_keys = set(zip(aa.chain_id[rest], aa.res_id[rest].tolist(), aa.res_name[rest]))
                assert rest_keys <= mine | bonded_keys, (p, sorted(rest_keys - mine - bonded_keys)[:5])
                assert info["bonded_kept"] == int(bonded.sum()) and info["whitelist_partner_lost"] == 0
                drops.add(n_tok0 - len(bio["token_array"]))
                assert n_tok0 - len(bio["token_array"]) == info["stripped_tokens"]
            assert drops == ({exp, exp - len(mine)} if mine and 0 < heads < n_coin else {exp - len(mine) * bool(heads)})
            rate = heads / n_coin
            if mine:
                assert _binom_ok(heads, n_coin), (p, rate)
                coins[(cell, p)] = tuple(seq)
            for s in range(n_full):  # the full draw: stripped codes absent from the crop
                _seed(_entry_seed(cell, p, "full", s))
                out = ds.process_one(idx, return_atom_token_array=True)
                ca = out["cropped_atom_array"]
                bad = (ca.mol_type == "ligand") & np.isin(ca.res_name, sorted(strip_codes))
                bad_keys = set(zip(ca.chain_id[bad], ca.res_id[bad].tolist(), ca.res_name[bad]))
                info = ds.last_strip_info
                assert bad_keys <= mine | bonded_keys, (p, sorted(bad_keys - mine - bonded_keys)[:5])
                assert not (bad_keys & mine) or info["whitelist_kept"], p
                assert out["input_feature_dict"]["restype"].shape[0] == len(out["cropped_token_array"])
            # crop fill: the crop is taken on the stripped assembly, so when that assembly fills any crop (more polymer
            # tokens than the crop size, one token per residue) every crop method returns exactly crop_size tokens. A
            # crop taken before the strip loses the strip-code tokens it held and comes up short. The stripped assembly
            # is rebuilt independently with the draw's seed (the coin is the draw's first random number).
            n_ok = 0
            for s in range(n_fill):
                fs = _entry_seed(cell, p, "fill", s)
                _seed(fs)
                unit, bio, _ = ds._get_bioassembly_data(idx)
                ds._strip_ligands(unit, bio)
                if _fill_eligible(bio["token_array"], bio["atom_array"], FILL_CROP):
                    n_ok += 1
                    _, _, out = _precrop(ds, idx, fs, crop_size=FILL_CROP, full=True)
                    n = len(out["cropped_token_array"])
                    assert n == FILL_CROP, (p, s, n, len(bio["token_array"]))
            fill.append(dict(cell=cell, pdb=p, fill_draws=n_ok))
            report.append(
                dict(
                    cell=cell,
                    pdb=p,
                    tokens=n_tok0,
                    strip_code_atoms=int(cand.sum()),
                    stripped_tokens=exp,
                    whitelisted=len(mine),
                    keep_rate=round(rate, 3),
                    bonded_kept=int(bonded.sum()),
                    fill_draws=n_ok,
                    codes=",".join(sorted(set(aa0.res_name[cand]))),
                )
            )
        # allowed_mol_types arms on a W1 / W2 / W4 entry: the strip sees only what the filter left, an instance whose
        # partner residue is gone is stripped in every draw, nothing fails
        _check_allowed_arms(configs, cell, ALLOWED_PDBS[cell] + w4_pdb, wl_of, strip_codes)
        if cell == "core":
            _check_partner_set_partly_removed_2awe(configs, wl_of["2awe"])
        # defaults: keys unset == the module copy without the strip, byte for byte (MSA + templates on)
        new = _real_dataset(configs, cell, False, pdbs)
        assert new.strip_codes is None and len(new.indices_list) >= len(df)
        spec = importlib.util.spec_from_file_location("dataset_before", BEFORE)
        before = importlib.util.module_from_spec(spec)
        exec_pre_rename(spec, before)
        old = before.BaseSingleDataset.__new__(before.BaseSingleDataset)
        old.__dict__.update(new.__dict__)
        old.constraint = {}  # the copy predates the removal of the constraint features and reads this attribute
        for k, p in enumerate(pdbs):
            idx = int(np.where(new.indices_list.pdb_id.str.lower() == p)[0][0])
            _seed(77 + k)
            a = new.process_one(idx)
            _seed(77 + k)
            b = old.process_one(idx)
            # the copy predates the removal of the Protenix dummy template features
            for key in ("template_restype", "template_all_atom_mask", "template_all_atom_positions"):
                b["input_feature_dict"].pop(key, None)
            _equal(a, b)
    print(pd.DataFrame(report).to_string(index=False))
    fill = pd.DataFrame(fill)
    assert (fill.fill_draws > 0).sum() >= 3 and fill.fill_draws.sum() >= 20, fill  # the fill check is not vacuous
    # independent coin sequences: no two whitelisted entries replay the same sequence, and the pooled rate is tight
    assert len(coins) >= 6 and len(set(coins.values())) == len(coins), sorted(coins)
    pooled = sum(sum(v) for v in coins.values())
    assert _binom_ok(pooled, n_coin * len(coins)), (pooled, n_coin * len(coins))
    print(
        f"coin: {len(coins)} whitelisted entries, {len(set(coins.values()))} distinct sequences, pooled keep "
        f"{pooled}/{n_coin * len(coins)}"
    )


def _check_allowed_arms(configs, cell, pdbs, wl_of, strip_codes, n_coin=120, n_full=3):
    for allowed in ALLOWED_ARMS:
        ds = _real_dataset(configs, cell, True, pdbs, allowed=allowed)
        df = ds.indices_list
        assert sorted(df.pdb_id.str.lower().unique()) == sorted(pdbs), (allowed, sorted(df.pdb_id.unique()), pdbs)
        for p in pdbs:
            idx = int(np.where(df.pdb_id.str.lower() == p)[0][0])
            wl = wl_of.get(p, {})
            aa_full = ds._get_bioassembly_data(idx)[1]["atom_array"]
            prot_res = set(
                zip(
                    aa_full.chain_id[aa_full.mol_type == "protein"].tolist(),
                    aa_full.res_id[aa_full.mol_type == "protein"].tolist(),
                )
            )
            heads = n_draw = lost = 0
            elig = None
            arm = "+".join(allowed)
            for s in range(n_coin):
                ta, aa, _ = _precrop(ds, idx, _entry_seed(cell, p, arm, s))
                info = ds.last_strip_info
                assert set(aa.mol_type) <= set(allowed), (p, allowed, set(aa.mol_type))
                residues = set(zip(aa.chain_id.tolist(), aa.res_id.tolist()))
                e = {k for k, pr in wl.items() if "ligand" in allowed and pr <= residues}
                assert not any(wl[k] & prot_res for k in e), (p, allowed, "an ion held by protein is eligible")
                elig = e if elig is None else elig
                assert e == elig and info["whitelist"] == len(e), (p, allowed, len(e), info)
                lost = info["whitelist_partner_lost"]
                assert lost == (len(wl) - len(e) if "ligand" in allowed else 0), (p, allowed, info)
                left = set(zip(aa.chain_id, aa.res_id.tolist(), aa.res_name))
                assert (left & set(wl)) in (set(), e), (p, allowed)
                rest = (aa.mol_type == "ligand") & np.isin(aa.res_name, sorted(strip_codes))
                rest_keys = set(zip(aa.chain_id[rest], aa.res_id[rest].tolist(), aa.res_name[rest]))
                # no strip code left but eligible whitelisted instances (these entries have no bonded strip codes);
                # in particular no instance whose partner residue the filter removed
                assert rest_keys <= e, (p, allowed, sorted(rest_keys - e)[:5])
                if e:
                    assert info["whitelist_kept"] is not None and (left & e == e) == info["whitelist_kept"]
                    heads += info["whitelist_kept"]
                    n_draw += 1
                else:
                    assert info["whitelist_kept"] is None, (p, allowed, info)
            if n_draw:
                assert _binom_ok(heads, n_draw), (p, allowed, heads, n_draw)
            for s in range(n_full):
                _seed(_entry_seed(cell, p, arm + "/full", s))
                out = ds.process_one(idx, return_atom_token_array=True)
                ca = out["cropped_atom_array"]
                assert set(ca.mol_type) <= set(allowed) and len(out["cropped_token_array"]) > 0
            print(
                f"allowed {arm:<10} {cell:<6} {p}: whitelist {len(wl)}, eligible {len(elig)}, "
                f"partner lost {lost}, keep rate {heads}/{n_draw}",
                flush=True,
            )


def _check_partner_set_partly_removed_2awe(configs, wl, n_coin=120, n_full=3):
    """2AWE (core W2, a tetramolecular G4 of UGGUGU strands): residue 2 of each strand is an 8-bromo-dG typed dna,
    residues 3 and 5 are rna. Under {rna, ligand} the filter removes PART of the partner set of the K at K (A-D:2,3)
    and P (E-H:2,3), so both are stripped in every draw (all partner residues, not any); L (all dna) is lost too; I, J,
    Q, R (rna only) take the coin. 2AWE never reaches a {rna, ligand} pool (dna_rna_hybrid strands pass the pool filter
    only with both rna and dna), so the arm is applied at draw time to its unfiltered pool."""
    ds = _real_dataset(configs, "core", True, ["2awe"])
    assert sorted(ds.indices_list.pdb_id.str.lower().unique()) == ["2awe"]
    idx = 0
    aa0 = ds._get_bioassembly_data(idx)[1]["atom_array"]
    mt = dict(zip(zip(aa0.chain_id.tolist(), aa0.res_id.tolist()), aa0.mol_type.tolist()))
    mixed = {k for k, pr in wl.items() if {mt[r] for r in pr} == {"dna", "rna"}}
    assert mixed == {("K", 1, "K"), ("P", 1, "K")}, sorted(mixed)
    rna_only = {k for k, pr in wl.items() if {mt[r] for r in pr} == {"rna"}}
    assert len(wl) == 7 and len(rna_only) == 4, (len(wl), sorted(rna_only))
    ds.allowed_mol_types = {"rna", "ligand"}
    heads = 0
    for s in range(n_coin):
        ta, aa, _ = _precrop(ds, idx, _entry_seed("core", "2awe", "rna+ligand", s))
        info = ds.last_strip_info
        assert set(aa.mol_type) <= {"rna", "ligand"}, set(aa.mol_type)
        residues = set(zip(aa.chain_id.tolist(), aa.res_id.tolist()))
        for k in mixed:  # partly removed: some partners gone, some still there
            assert 0 < len(wl[k] & residues) < len(wl[k]), (k, sorted(wl[k] & residues))
        left = set(zip(aa.chain_id, aa.res_id.tolist(), aa.res_name))
        assert not (left & mixed), (s, sorted(left & mixed))
        assert info["whitelist"] == len(rna_only) and info["whitelist_partner_lost"] == len(wl) - len(rna_only), info
        assert (left & set(wl)) == (rna_only if info["whitelist_kept"] else set()), (s, info)
        heads += info["whitelist_kept"]
    assert _binom_ok(heads, n_coin), heads
    for s in range(n_full):
        _seed(_entry_seed("core", "2awe", "rna+ligand/full", s))
        out = ds.process_one(idx, return_atom_token_array=True)
        ca = out["cropped_atom_array"]
        assert not (set(zip(ca.chain_id, ca.res_id.tolist(), ca.res_name)) & mixed)
    print(
        f"allowed rna+ligand core   2awe (draw-time arm): whitelist {len(wl)}, eligible {len(rna_only)}, partner lost "
        f"{len(wl) - len(rna_only)} (dna+rna partners: {sorted(c for c, _, _ in mixed)}), keep rate {heads}/{n_coin}",
        flush=True,
    )


@_NEEDS_DATA
def test_test_mode_raises():
    configs = _real_configs()
    _raises(
        ValueError, lambda: _real_dataset(configs, "recent", True, REAL["recent"], mode="test"), "training sets only"
    )
    # a whitelist built for the other cell fails at construction (no pkl for its entries), not at draw time
    _raises(ValueError, lambda: _real_dataset(configs, "recent", True, REAL["recent"], wl_tsv=WL_TSV["core"]), "no pkl")
    # a pkl that differs from the whitelist's sha256 fails at construction; a whitelist without its manifest too
    wl = pd.read_csv(WL_TSV["recent"], sep="\t", dtype=str, keep_default_na=False)
    wl.loc[wl.pdb_id.str.lower() == REAL["recent"][0], "pkl_sha256"] = "0" * 64
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "wl.tsv")
        wl.to_csv(f, sep="\t", index=False)
        _raises(
            FileNotFoundError,
            lambda: _real_dataset(configs, "recent", True, REAL["recent"], wl_tsv=f),
            "has no manifest",
        )
        shutil.copyfile(whitelist_manifest_path(WL_TSV["recent"]), whitelist_manifest_path(f))
        _raises(
            ValueError,
            lambda: _real_dataset(configs, "recent", True, REAL["recent"], wl_tsv=f),
            "differs from ion_whitelist_tsv's pkl_sha256",
        )
    # the manifest covers every pool pkl, whitelisted or not: 1evv (no whitelisted ion) missing from the core manifest,
    # or recorded with another sha256, fails at construction; so does a header-only whitelist with that manifest
    pdbs = ["4y1i", "1evv"]
    mf = pd.read_csv(whitelist_manifest_path(WL_TSV["core"]), sep="\t", dtype=str, keep_default_na=False)
    assert "1evv" in set(mf.pdb_id) and "1evv" not in set(_wl_by_pdb("core")[1])
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "ion_whitelist_core_r3.tsv")
        shutil.copyfile(WL_TSV["core"], f)
        cases = (
            (mf[mf.pdb_id != "1evv"], "1 of 2 pool entries are not in the whitelist manifest"),
            (
                mf.assign(sha256=np.where(mf.pdb_id == "1evv", "0" * 64, mf.sha256)),
                "1 of 2 pool entries have a pkl whose sha256 differs from the whitelist manifest",
            ),
        )
        for frame, text in cases:
            frame.to_csv(whitelist_manifest_path(f), sep="\t", index=False)
            _raises(ValueError, lambda: _real_dataset(configs, "core", True, pdbs, wl_tsv=f), text)
        mf.to_csv(whitelist_manifest_path(f), sep="\t", index=False)
        assert len(_real_dataset(configs, "core", True, pdbs, wl_tsv=f).indices_list)  # the intact pair passes
        pd.DataFrame(columns=wl.columns).to_csv(f, sep="\t", index=False)
        cases[0][0].to_csv(whitelist_manifest_path(f), sep="\t", index=False)
        _raises(
            ValueError, lambda: _real_dataset(configs, "core", True, pdbs, wl_tsv=f), "not in the whitelist manifest"
        )


if __name__ == "__main__":
    test_toy_strip_and_coin()
    test_toy_allowed_mol_types()
    test_toy_partner_set_partly_removed()
    test_toy_tokens_disagree()
    test_toy_no_whitelist_and_invariants()
    test_getitem_never_resamples_invariant()
    test_load_config_errors()
    test_load_manifest()
    test_init_pkl_check()
    test_pool_filter()
    print("toy OK")
    if sys.argv[1:] != ["toy"]:
        test_test_mode_raises()
        test_real_pkls()
    print("OK")
