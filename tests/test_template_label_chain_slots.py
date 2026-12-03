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

"""Template slots, contacts and atom templates are keyed by LABEL chain (copies A / A.1 are separate chains).

Slots keyed by auth_asym_id would let the assembly copies B and B.1 of 4WJ4 share every slot, and the template
would put the copies on top of each other. Each label chain owns its slots, the auth id only
names the file (read once per auth id), training orders chains crop-first in random order
(a 5th templated chain can get a slot), and inference keeps the (auth, label) order. Uses real core / recent pkls
and MMseqs template files. Run: PYTHONPATH=. python tests/test_template_label_chain_slots.py
"""

import gzip
import os
import random
import tempfile
import unittest

import numpy as np

from nucleo.data.per_chain_template_featurizer import PerChainTemplateFeaturizer
from nucleo.utils.file_io import load_pickle

from configs.configs_data import DATA_ROOT_DIR as D

_NEEDS_DATA = unittest.skipUnless(os.path.isdir(f"{D}/rna_pdb_core") and os.path.isdir(f"{D}/rna_pdb_recent"), f"rna_pdb_core, rna_pdb_recent not found under the data root {D!r}")
CORE = f"{D}/rna_pdb_core"
RECENT = f"{D}/rna_pdb_recent/20261001"
CASES = {"4wj4": CORE, "9l8f": RECENT}  # B / B.1 (RNA) + protein; A / A.1 (RNA) + ligands, auth U


def _load(pid, root):
    with gzip.open(f"{root}/train_processed/{pid}.pkl.gz") as fh:
        return load_pickle(fh)


def _token_chains(d):
    aa, ta = d["atom_array"], d["token_array"]
    first = aa[[t.atom_indices[0] for t in ta]]
    return np.asarray(first.chain_id).astype(str), np.asarray(first.auth_asym_id).astype(str)


def _slot_chains(out, label):
    return [set(label[m.astype(bool)]) for m in out["template_coords_mask"] if m.any()]


@_NEEDS_DATA
def test_no_slot_spans_two_label_chains():
    for pid, root in CASES.items():
        d = _load(pid, root)
        label, auth = _token_chains(d)
        for inference in (True, False):
            feat = PerChainTemplateFeaturizer(
                templates_dir=f"{root}/templates_mmseqs", max_templates=4, inference_mode=inference
            )
            for seed in range(20 if not inference else 1):
                random.seed(seed)
                out = feat(d, None, {})
                chains = _slot_chains(out, label)
                assert chains and all(len(c) == 1 for c in chains), (pid, inference, chains)
                assert out["n_templates"] == len(chains)
        # inference: both copies are templated, each in its own slots, copies adjacent in the order
        feat = PerChainTemplateFeaturizer(
            templates_dir=f"{root}/templates_mmseqs", max_templates=4, inference_mode=True
        )
        chains = [c.pop() for c in _slot_chains(feat(d, None, {}), label)]
        rna = sorted({c for c, a in zip(label, auth) if c in set(chains)})
        assert len(rna) == 2 and chains == [rna[0], rna[1], rna[0], rna[1]], (pid, chains)


@_NEEDS_DATA
def test_copies_read_the_file_once_and_draw_independently():
    d = _load("4wj4", CORE)
    label, _ = _token_chains(d)
    feat = PerChainTemplateFeaturizer(templates_dir=f"{CORE}/templates_mmseqs", max_templates=4)
    differ = 0
    for seed in range(40):
        random.seed(seed)
        before = sum(feat.file_lookups.values())
        out = feat(d, None, {})
        assert sum(feat.file_lookups.values()) - before == 1  # one auth chain (B) -> one read for B and B.1
        m = out["template_coords_mask"].astype(bool)
        per = {
            c: [
                tuple(np.round(out["template_coords"][k][label == c][:3].ravel(), 2))
                for k in range(4)
                if m[k][label == c].any()
            ]
            for c in ("B", "B.1")
        }
        differ += per["B"] != per["B.1"]
    assert differ > 0  # independent random subsets per copy


@_NEEDS_DATA
def test_inference_order_unchanged_without_copies():
    """No shared auth ids: slot order = the auth-sorted interleave, even when label and auth sort differently."""
    with tempfile.TemporaryDirectory() as tdir:
        d = _load("4wj4", CORE)
        aa = d["atom_array"].copy()
        # relabel: label B -> auth Z, label B.1 -> auth Y (labels sort B < B.1, auths Y < Z)
        aa.auth_asym_id[aa.chain_id == "B"] = "Z"
        aa.auth_asym_id[aa.chain_id == "B.1"] = "Y"
        for a, k0 in (("Y", 1), ("Z", 101)):
            rows = ["ID,resname,resid," + ",".join(f"x_{k},y_{k},z_{k}" for k in (1, 2))]
            for r in range(1, 77):
                rows.append(f"4WJ4_{a}_{r},G,{r}," + ",".join(f"{k0 + k},0,0" for k in (0, 1)))
            with open(os.path.join(tdir, f"4WJ4_{a}.templates.csv"), "w") as fh:
                fh.write("\n".join(rows) + "\n")
        d2 = {**d, "atom_array": aa}
        label, _ = _token_chains(d2)
        out = PerChainTemplateFeaturizer(templates_dir=tdir, max_templates=4, inference_mode=True)(d2, None, {})
        firsts = [float(out["template_coords"][k][out["template_coords_mask"][k].astype(bool)][0, 0]) for k in range(4)]
        # auth order Y (B.1), Z (B): Y_t1, Z_t1, Y_t2, Z_t2
        assert firsts == [1.0, 101.0, 2.0, 102.0], firsts
        assert [c.pop() for c in _slot_chains(out, label)] == ["B.1", "B", "B.1", "B"]


@_NEEDS_DATA
def test_fifth_chain_gets_a_slot_in_training():
    """Five templated chains, 4 slots: training reaches every chain; a crop holding only E templates only E
    (a slot on a chain outside the crop would be empty after cropping)."""
    with tempfile.TemporaryDirectory() as tdir:
        d = _load("4wj4", CORE)
        aa = d["atom_array"].copy()
        ta = d["token_array"]
        # split the two 76-nt copies into five label/auth chains of 30 / 30 / 16 / 30 / 46 tokens
        tok_rna = [i for i, t in enumerate(ta) if aa.mol_type[t.atom_indices[0]] == "rna"]
        bounds = [0, 30, 60, 76, 106, 152]
        names = "ABCDE"
        for n, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
            for ti in tok_rna[lo:hi]:
                idx = ta[ti].atom_indices
                aa.chain_id[idx] = names[n]
                aa.auth_asym_id[idx] = names[n]
        assert len(tok_rna) == 152
        for n, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
            res = sorted({int(aa.res_id[ta[ti].atom_indices[0]]) for ti in tok_rna[lo:hi]})
            rows = ["ID,resname,resid,x_1,y_1,z_1,x_2,y_2,z_2"] + [
                f"X_{names[n]}_{r},G,{r},{n},0,0,{n},1,0" for r in res
            ]
            with open(os.path.join(tdir, f"4WJ4_{names[n]}.templates.csv"), "w") as fh:
                fh.write("\n".join(rows) + "\n")
        d2 = {**d, "atom_array": aa}
        label, _ = _token_chains(d2)
        inf = PerChainTemplateFeaturizer(templates_dir=tdir, max_templates=4, inference_mode=True)
        assert {c.pop() for c in _slot_chains(inf(d2, None, {}), label)} == {"A", "B", "C", "D"}  # E starved
        train = PerChainTemplateFeaturizer(templates_dir=tdir, max_templates=4)
        seen = set()
        for seed in range(200):
            random.seed(seed)
            seen |= {c.pop() for c in _slot_chains(train(d2, None, {}), label)}
        assert seen == set(names), seen
        crop_e = np.where(label == "E")[0]
        for seed in range(50):
            random.seed(seed)
            assert {c.pop() for c in _slot_chains(train(d2, crop_e, {}), label)} == {"E"}


@_NEEDS_DATA
def test_contact_map_separates_copies():
    """Same res_id in copies B / B.1 is a cross-chain pair, not masked as |di| = 0 within one 'chain'."""
    d = _load("4wj4", CORE)
    label, _ = _token_chains(d)
    feat = PerChainTemplateFeaturizer(
        templates_dir=None, max_templates=0, leak_contact_probability=1.0, contact_dropout=0.0
    )
    out = feat(d, None, {})
    ta, aa = d["token_array"], d["atom_array"]
    res = np.asarray(aa.res_id[[t.atom_indices[0] for t in ta]])
    b, b1 = np.where(label == "B")[0], np.where(label == "B.1")[0]
    same = [(i, j) for i in b for j in b1 if res[i] == res[j]]
    assert len(same) == 76
    assert all(out["contact_map_mask"][i, j] == 1 for i, j in same)


@_NEEDS_DATA
def test_atom_template_sees_copies_as_multimer():
    """4C40 (RNA A / A.1, no ligand, no protein): with one slot it is the A-A.1 interface, not a window."""
    d = _load("4c40", CORE)
    aa = d["atom_array"]
    assert set(np.asarray(aa.auth_asym_id).astype(str)) == {"A"} and {"A", "A.1"} <= set(aa.chain_id)
    feat = PerChainTemplateFeaturizer(
        templates_dir=None,
        max_templates=0,
        leak_atom_template_probability=1.0,
        max_atom_templates=1,
        atom_template_max_slot_atoms=2000,
    )
    for seed in range(5):
        np.random.seed(seed)
        out = feat(d, None, {})
        idx = np.where(out["atom_template_mask"][0])[0]
        chains = set(np.asarray(aa.chain_id[idx]).astype(str))
        assert chains == {"A", "A.1"}, chains
        other = {c: np.where((np.asarray(aa.chain_id) != c) & aa.is_resolved)[0] for c in chains}
        for i in idx:
            dmin = np.linalg.norm(aa.coord[other[str(aa.chain_id[i])]] - aa.coord[i], axis=1).min()
            assert dmin < feat.atom_template_interface_threshold


@_NEEDS_DATA
def test_missing_file_is_counted():
    with tempfile.TemporaryDirectory() as tdir:
        d = _load("4wj4", CORE)
        feat = PerChainTemplateFeaturizer(templates_dir=tdir, max_templates=4)
        for _ in range(3):
            assert feat(d, None, {}) == {}
        assert (feat.file_lookups["rna"], feat.files_missing["rna"], feat.missing_files) == (3, 3, {"4WJ4_B"})
    # DNA chains (no file in the RNA-only template sets) are counted per mol type, not listed
    d = _load("4un5", CORE)
    feat = PerChainTemplateFeaturizer(
        templates_dir=f"{CORE}/templates_mmseqs", max_templates=4, mol_types={"rna", "dna"}, inference_mode=True
    )
    feat(d, None, {})
    assert feat.files_missing["rna"] == 0 and feat.files_missing["dna"] == feat.file_lookups["dna"] == 3
    assert not feat.missing_files


if __name__ == "__main__":
    test_no_slot_spans_two_label_chains()
    test_copies_read_the_file_once_and_draw_independently()
    test_inference_order_unchanged_without_copies()
    test_fifth_chain_gets_a_slot_in_training()
    test_contact_map_separates_copies()
    test_atom_template_sees_copies_as_multimer()
    test_missing_file_is_counted()
    print("OK")
