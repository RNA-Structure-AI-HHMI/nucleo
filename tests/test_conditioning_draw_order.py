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

"""The order of the random draws of PerChainTemplateFeaturizer.__call__ on the training path.

The training loader draws from the global `random` and `numpy.random` states, so the order of the draws is part of
what a training batch is: the same draws in another order give other batches. This test records every draw of one
call (which function, how many values) on a small constructed entry and compares the sequence:
  - one input at a time (searched templates, residue dropout, the true structure as a template, each contact regime,
    the atom template), exactly;
  - every coin at 0.5 over several seeds, against the order the coins and their inputs must keep.
The entry is two RNA chains and a ligand built from a JSON, with coordinates set here; it needs the CCD only.
"""

import copy
import random

import numpy as np
import pytest

pytestmark = pytest.mark.data("ccd")

SAMPLE = {
    "name": "toy",
    "sequences": [
        {"rnaSequence": {"sequence": "GGCUAGCC" * 5 + "GGCU", "count": 1}},  # chain A, 44 residues, 3 templates
        {"rnaSequence": {"sequence": "AUGCAU" * 6, "count": 1}},  # chain B, 36 residues, 2 templates
        {"ligand": {"ligand": "CCD_ADE", "count": 1}},  # 10 atom tokens
    ],
}
N_TOKENS = 90
PY = ("random", "randint", "shuffle", "choice", "uniform", "sample", "gauss", "randrange")
NP = ("random", "choice", "uniform", "randint", "normal", "permutation", "shuffle", "rand", "randn", "random_sample")
# searched templates, training: per chain in sorted order a count and a shuffle, then the shuffle of the chain order
SEARCHED = [("random.randint", 1), ("random.shuffle", 3), ("random.randint", 1), ("random.shuffle", 2),
            ("random.shuffle", 2)]
COIN = ("random.random", 1)
REGIMES = {"dense": 0.25, "sparse": 0.35, "region": 0.2, "ss": 0.2}


@pytest.fixture(scope="module")
def entry(tmp_path_factory):
    """(bioassembly dict, templates folder): atoms on a line per chain, 6 A between residues, so that some residue
    pairs are in contact and some are far apart; per-chain template CSVs with 3 and 2 templates."""
    from nucleo.data.inference.json_to_feature import SampleDictToFeatures

    _, atoms, tokens = SampleDictToFeatures(copy.deepcopy(SAMPLE)).get_feature_dict()
    k = 0
    for i in range(len(atoms)):
        same = i > 0 and (atoms.chain_id[i], atoms.res_id[i]) == (atoms.chain_id[i - 1], atoms.res_id[i - 1])
        k = k + 1 if same else 0
        chain = "ABC".index(atoms.chain_id[i])
        atoms.coord[i] = (6.0 * atoms.res_id[i] + 0.3 * (k % 5), 15.0 * chain + 0.3 * (k // 5), 0.2 * k)
    atoms.set_annotation("is_resolved", np.ones(len(atoms), dtype=bool))
    folder = tmp_path_factory.mktemp("templates")
    for chain, length, n_tpl in (("A", 44, 3), ("B", 36, 2)):
        cols = ["ID", "resname", "resid"] + [f"{a}_{t}" for t in range(1, n_tpl + 1) for a in "xyz"]
        rows = [",".join([f"T_{r}", "G", str(r)] + [str(v) for t in range(1, n_tpl + 1) for v in (t, r, 0)])
                for r in range(1, length + 1)]
        (folder / f"TOY_{chain}.templates.csv").write_text("\n".join([",".join(cols)] + rows) + "\n")
    assert len(tokens) == N_TOKENS
    return {"pdb_id": "toy", "token_array": tokens, "atom_array": atoms}, str(folder)


@pytest.fixture
def draws(monkeypatch):
    """Every draw from the two global generators while a test runs: (function, number of values[, the value of a
    random.random() coin])."""
    calls = []

    def wrap(module, label, name):
        real = getattr(module, name)

        def draw(*args, **kwargs):
            out = real(*args, **kwargs)
            size = int(np.size(out)) if out is not None else len(args[0])
            calls.append((f"{label}.{name}", size) + ((float(out),) if (label, name) == ("random", "random") else ()))
            return out

        monkeypatch.setattr(module, name, draw)

    for name in PY:
        wrap(random, "random", name)
    for name in NP:
        wrap(np.random, "np.random", name)
    return calls


def call(entry, draws, seed=0, **settings):
    from nucleo.data.per_chain_template_featurizer import PerChainTemplateFeaturizer

    bioassembly, folder = entry
    featurizer = PerChainTemplateFeaturizer(
        templates_dir=folder, max_templates=4, mol_types={"rna"}, max_atom_templates=3,
        contact_no_interaction_threshold=60.0, **settings)
    random.seed(seed)
    np.random.seed(seed)
    draws.clear()
    out = featurizer(copy.deepcopy(bioassembly), None, {})
    return out, [d[:2] for d in draws], [d[2] for d in draws if len(d) == 3]


def test_evaluation_draws_nothing(entry, draws):
    out, seq, _ = call(entry, draws, inference_mode=True)
    assert seq == [] and int(out["n_templates"]) == 4


def test_searched_templates(entry, draws):
    out, seq, _ = call(entry, draws)
    assert seq == SEARCHED and int(out["n_templates"]) == 4


def test_residue_dropout_draws_over_all_tokens_once_per_slot(entry, draws):
    _, seq, _ = call(entry, draws, template_residue_dropout_3D=0.3)
    assert seq == SEARCHED + [("np.random.random", N_TOKENS)] * 4


def test_dropping_every_searched_template_is_one_coin(entry, draws):
    out, seq, _ = call(entry, draws, template_explicit_dropout_3D=1.0)
    assert seq == [COIN] and out == {}


def test_true_structure_as_template(entry, draws):
    # per slot (one per chain, the ligand in each): noise on every filled token, then one dropout draw over them
    out, seq, _ = call(entry, draws, leak_gt_probability=1.0)
    assert seq == [COIN, ("np.random.normal", 54 * 3), ("np.random.random", 54), ("np.random.normal", 46 * 3),
                   ("np.random.random", 46)]
    assert int(out["n_templates"]) == 2


@pytest.mark.parametrize("regime, inner", [
    ("dense", [("np.random.choice", 1), ("np.random.random", 2505)]),
    ("sparse", [("np.random.choice", 1), ("np.random.uniform", 1), ("np.random.random", 1), ("np.random.choice", 16)]),
    ("region", [("np.random.choice", 1), ("np.random.random", 1), ("np.random.random", 1), ("np.random.choice", 1),
                ("np.random.randint", 1), ("np.random.randint", 1)]),
    # no base-pair store for this entry: the "ss" regime falls back to "sparse"
    ("ss", [("np.random.choice", 1), ("np.random.uniform", 1), ("np.random.random", 1), ("np.random.choice", 16)]),
    # every regime weight 0: the full map with its dropout draw, no regime draw
    (None, [("np.random.random", 2505)]),
])
def test_contact_map_from_the_structure(entry, draws, regime, inner):
    regimes = {regime: 1.0} if regime else {}
    out, seq, _ = call(entry, draws, leak_contact_probability=1.0, contact_regimes=regimes)
    assert seq == [COIN] + inner + SEARCHED and "contact_map" in out


def test_atom_template_from_the_structure(entry, draws):
    out, seq, _ = call(entry, draws, leak_atom_template_probability=1.0)
    inner = [("np.random.randint", 1), ("np.random.randint", 1), ("np.random.choice", 1), ("np.random.randint", 1),
             ("np.random.randint", 1)]
    assert seq == [COIN] + inner + SEARCHED and "atom_template_coords" in out


@pytest.mark.parametrize("seed", range(16))
def test_all_inputs_at_one_half_keep_their_order(entry, draws, seed):
    """Contact coin and its draws, atom-template coin and its draws, true-structure coin (its slots end the call),
    the coin that drops the searched templates (ends the call), the searched templates, residue dropout."""
    p = 0.5
    out, seq, coins = call(entry, draws, seed=seed, leak_contact_probability=p, leak_atom_template_probability=p,
                           leak_gt_probability=p, template_explicit_dropout_3D=p, template_residue_dropout_3D=0.3,
                           contact_regimes=REGIMES)
    numpy_draw = lambda d: d[0].startswith("np.random.")  # noqa: E731
    i, taken = 0, []
    for k in range(2):  # contact, atom template: a coin, then numpy draws only when the coin is under p
        assert seq[i] == COIN
        i += 1
        j = i
        while j < len(seq) and numpy_draw(seq[j]):
            j += 1
        taken.append(coins[k] < p)
        assert (j > i) == taken[-1], (k, seq)
        i = j
    assert seq[i] == COIN  # the true structure as the template
    if coins[2] < p:
        assert seq[i + 1:] == [("np.random.normal", 162), ("np.random.random", 54), ("np.random.normal", 138),
                               ("np.random.random", 46)]
        assert len(coins) == 3 and int(out["n_templates"]) == 2
        taken.append("gt")
    else:
        assert seq[i + 1] == COIN and len(coins) == 4  # drop every searched template of the sample
        if coins[3] < p:
            assert seq[i + 2:] == [] and "template_coords" not in out
            taken.append("dropped")
        else:
            assert seq[i + 2:i + 2 + len(SEARCHED)] == SEARCHED
            tail = seq[i + 2 + len(SEARCHED):]
            assert tail and tail == [("np.random.random", N_TOKENS)] * len(tail)
            taken.append("searched")
    assert ("contact_map" in out) == taken[0] and ("atom_template_coords" in out) == taken[1]
    _SEEN.add((taken[0], taken[1], taken[2]))


_SEEN = set()


def test_the_seeds_reach_every_branch():
    # runs after the parametrised test above (file order): the 16 seeds took and skipped every input at least once
    if not _SEEN:
        pytest.skip("run together with test_all_inputs_at_one_half_keep_their_order")
    assert {t[0] for t in _SEEN} == {True, False} and {t[1] for t in _SEEN} == {True, False}
    assert {t[2] for t in _SEEN} == {"gt", "dropped", "searched"}
