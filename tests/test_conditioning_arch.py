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

"""Tests of the conditioning architecture (nucleo/model/modules/conditioning.py) and its data regimes.

CPU, real data: internal eval items through dataloader_rna._build_complex_dataset (a variant of eval_internal without
token templates, built here); the tests switch the contact and atom-template leaks on at the featurizer.
  - the ContactMapModule outputs exactly zero at init; every parameter gets a gradient once the zero-init outputs are
    perturbed;
  - training contact regimes (dense / sparse / region / ss) and atom-template patch slots.
Run: PYTHONHASHSEED=0 python tests/test_conditioning_arch.py
"""

import copy
import functools
import os
import sys
import traceback
import unittest

import numpy as np
import pytest
import torch

from configs.configs_base import configs as cb
from configs.configs_data import DATA_ROOT_DIR, data_configs
from nucleo.config import parse_configs
from nucleo.data.dataloader_rna import _build_complex_dataset
from nucleo.model.modules.conditioning import ContactMapModule

OPTS = (
    "--model_name protenix_base_default_v1.0.0 --data.num_dl_workers 0 --data.msa.enable false "
    "--data.template.enable_3D true --data.template.enable_contact true "
    "--data.chemical_mapping.enable_1D false --data.chemical_mapping.enable_2D false"
)
SS_DIR = os.path.join(DATA_ROOT_DIR, "eval_internal", "ss_dssr")
_TPL_KEYS = (
    "templates_dir_mmseqs",
    "template_gate_feature",
    "template_min_similarity",
    "template_min_aligned",
    "template_min_aligned_frac",
    "template_dedup_identical",
    "template_homolog_fallback",
)
# variants of eval_internal: (no token templates, base_info updates)
_VARIANTS = {"selfcontact_no3DT": (True, {})}


def _data_configs():
    dc = copy.deepcopy(data_configs)
    for suffix, (no3dt, leaks) in _VARIANTS.items():
        c = copy.deepcopy(dc["eval_internal"])
        if no3dt:
            for k in _TPL_KEYS:
                c["base_info"].pop(k, None)
        c["base_info"].update(leaks)
        dc[f"rna_test_internal_{suffix}"] = c
    return dc


def _configs(extra=""):
    return parse_configs({**cb, "data": _data_configs()}, OPTS + " " + extra, fill_required_with_null=True)


def test_zero_init_and_gradients():
    torch.manual_seed(0)
    cm = ContactMapModule(n_blocks=1, c_s=32, c_z=16, c_s_inputs=24, n_heads=4, dropout=0.0)
    n = 12
    s_inputs, s, z = torch.randn(n, 24), torch.randn(n, 32), torch.randn(n, n, 16)
    fc = {"contact_map": (torch.rand(n, n) > 0.9).float(), "contact_map_mask": torch.ones(n, n)}
    assert all(x.abs().max() == 0 for x in cm(fc, s_inputs, s, z))
    # Un-zero every zero-initialised weight (the module outputs and the Pairformer blocks' own residual-branch output
    # projections, AF3 init): every parameter must then receive a gradient.
    for p in cm.parameters():
        if p.dim() > 1 and p.abs().max() == 0:
            torch.nn.init.normal_(p, std=0.02)
    cz, cs = cm(fc, s_inputs, s, z)
    (cz.sum() + cs.sum()).backward()
    missing = [k for k, p in cm.named_parameters() if p.grad is None or p.grad.abs().max() == 0]
    assert not missing, missing


def test_contact_has_input():
    assert not ContactMapModule.has_input({})
    assert not ContactMapModule.has_input({"contact_map": torch.zeros(3, 3), "contact_map_mask": torch.zeros(3, 3)})
    assert ContactMapModule.has_input({"contact_map": torch.zeros(3, 3), "contact_map_mask": torch.eye(3)})


# ---------------------------------------------------------------------------------------------------------------------
# Data regimes (featurizer level, real bioassembly of an internal target)
# ---------------------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _featurizer_and_bd():
    c = _configs()
    ds = _build_complex_dataset(c, "rna_test_internal_selfcontact_no3DT", mol_types={"rna", "dna"}, mode="test")
    base = getattr(ds, "base_dataset", ds)
    f = base.template_featurizer
    calls = []

    class Rec:
        def __getattr__(self, k):
            return getattr(f, k)

        def __call__(self, bioassembly_dict, selected_indices, entity_to_asym_id_int):
            calls.append((copy.deepcopy(bioassembly_dict), selected_indices, entity_to_asym_id_int))
            return f(bioassembly_dict, selected_indices, entity_to_asym_id_int)

    base.template_featurizer = Rec()
    for i in range(len(base)):
        base[i]
        if calls[-1][0]["pdb_id"].upper() in ("ARGHOLO", "SAMURIHOLO"):
            break
    return f, calls[-1]


def _dense(f, call):
    g = copy.copy(f)
    g.contact_regimes, g.inference_mode = {}, True
    g.leak_contact_probability, g.contact_dropout = 1.0, 0.0
    return g(*call)


def _regime(f, call, regime, seed):
    g = copy.copy(f)
    g.contact_regimes, g.inference_mode = {regime: 1.0}, False
    g.leak_contact_probability, g.leak_atom_template_probability, g.leak_gt_probability = 1.0, 0.0, 0.0
    g.template_explicit_dropout_3D = 0.0
    np.random.seed(seed)
    return g(*call)


@pytest.mark.data
def test_regime_dense_drops_to_unknown():
    f, call = _featurizer_and_bd()
    full = _dense(f, call)
    for seed in range(3):
        g = copy.copy(f)
        g.contact_dropout = 0.5
        out = _regime(g, call, "dense", seed)
        cm, mk = out["contact_map"], out["contact_map_mask"]
        assert ((cm != 0) <= (mk > 0)).all()
        assert np.array_equal(cm[mk > 0], full["contact_map"][mk > 0])
        frac = (mk > 0).sum() / max(1, (full["contact_map_mask"] > 0).sum())
        assert 0.2 < frac < 0.95


@pytest.mark.data
def test_regime_sparse():
    f, call = _featurizer_and_bd()
    full = _dense(f, call)
    for seed in range(5):
        out = _regime(f, call, "sparse", seed)
        cm, mk = out["contact_map"], out["contact_map_mask"]
        assert (mk > 0).sum() > 0 and np.array_equal(cm, cm.T) and np.array_equal(mk, mk.T)
        assert np.array_equal(cm[mk > 0], full["contact_map"][mk > 0]) and (cm[mk > 0] != 0).all()
        assert (cm[mk == 0] == 0).all()


@pytest.mark.data
def test_regime_region():
    f, call = _featurizer_and_bd()
    full = _dense(f, call)
    for seed in range(5):
        out = _regime(f, call, "region", seed)
        mk = out["contact_map_mask"] > 0
        assert mk.any() and (mk <= (full["contact_map_mask"] > 0)).all()
        assert np.array_equal(out["contact_map"][mk], full["contact_map"][mk])


@unittest.skipUnless(os.path.isdir(SS_DIR), f"internal DSSR store not found: {SS_DIR!r} (set NUCLEO_DATA_ROOT)")
def test_regime_ss():
    f, call = _featurizer_and_bd()
    g = copy.copy(f)
    g.contact_ss_dir = SS_DIR
    full = _dense(f, call)
    out = _regime(g, call, "ss", 0)
    mk = out["contact_map_mask"] > 0
    assert mk.any() and (out["contact_map"][mk] == 1).all()
    # canonical pairs sit within the 12 A contact threshold: the dense map calls them contacts
    assert (full["contact_map"][mk] == 1).mean() > 0.95


def test_secondary_structure_parser():
    from nucleo.data.conditioning.contacts import pairs_from_dot_bracket
    from nucleo.data.conditioning.tokens import QueryTokens

    none = np.zeros(0, dtype=int)
    chain = np.array(["A"] * 10, dtype=object)
    qf = QueryTokens(chain=chain, auth_chain=chain, res_id=np.arange(1, 11), mol_type=np.array(["rna"] * 10),
                     centre_atom=none, atom_name=none, atom_token=none)
    got = {(p.res_i, p.res_j) for p in pairs_from_dot_bracket({"A": "((..[[))]]"}, qf)}
    assert got == {(1, 8), (2, 7), (5, 10), (6, 9)}, got
    got = {(p.res_i, p.res_j) for p in pairs_from_dot_bracket({"A": "AB..ba...."}, qf)}
    assert got == {(1, 6), (2, 5)}, got
    for bad in ("((.......)", "(((...)))))", "((..x.))..", "()"):
        try:
            pairs_from_dot_bracket({"A": bad}, qf)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_template_embedder_empty_returns_zero():
    """Legacy RnaTemplateEmbedder: no content -> `z` (the 2z doubling, flag off) or None (flag on); with a real 3D
    template the output does not depend on the flag."""
    from nucleo.model.modules.rna_template import RnaTemplateEmbedder

    cfg = {"enable_3D": True, "enable_2D": False, "enable_1D": False, "enable_contact": False}
    torch.manual_seed(0)
    off = RnaTemplateEmbedder(
        n_blocks=1, c_s=32, c_z=16, c_s_inputs=24, pairformer_dropout=0.0, dropout_3D=0.0, template_configs=cfg
    ).eval()
    on = RnaTemplateEmbedder(
        n_blocks=1,
        c_s=32,
        c_z=16,
        c_s_inputs=24,
        pairformer_dropout=0.0,
        dropout_3D=0.0,
        template_configs=cfg,
        empty_returns_zero=True,
    ).eval()
    on.load_state_dict(off.state_dict())
    for m in (off, on):
        torch.nn.init.normal_(m.final_linear_no_bias.weight, std=0.02)
    on.load_state_dict(off.state_dict())
    n = 6
    s_inputs, s, z = torch.randn(n, 24), torch.randn(n, 32), torch.randn(n, n, 16)
    with torch.no_grad():
        assert off({"n_templates": 0}, s_inputs, s, z, None) is z
        assert on({"n_templates": 0}, s_inputs, s, z, None) is None
        f = {"n_templates": 1, "template_coords": torch.randn(1, n, 3) * 5, "template_coords_mask": torch.ones(1, n)}
        a, b = off(f, s_inputs, s, z, None), on(f, s_inputs, s, z, None)
        assert a is not z and torch.equal(a, b)


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    failed = []
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}", flush=True)
        except Exception:  # noqa: BLE001 - report every failing test
            failed.append(t.__name__)
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}", flush=True)
    print(f"{len(TESTS) - len(failed)}/{len(TESTS)} passed" + (f"; failed: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)
