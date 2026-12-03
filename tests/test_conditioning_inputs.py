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

"""The `conditioning` block of a prediction input (docs/input_json.md): what each field puts into the model features.

One small query (two RNA chains and a ligand) goes through NucleoInferenceDataset.process_one with one conditioning
block per test. Template structures are written here from the query's own atoms with coordinates that encode the
atom (chain, residue, atom), so every expected value is known. Inference-time training reads the same block through
RNADataset._build_explicit_conditioning (itt_features below); its checks are stricter.
"""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.data("ccd")

SAMPLE = {
    "name": "q",
    "sequences": [
        {"rnaSequence": {"sequence": "GGCUAGCC", "count": 1}},  # chain A, residues 1-8
        {"rnaSequence": {"sequence": "AUGCAU", "count": 1}},  # chain B, residues 1-6
        {"ligand": {"ligand": "CCD_ADE", "count": 1}},  # chain C, one residue, one token per atom
    ],
}
N_A, N_B = 8, 6
A, B = slice(0, N_A), slice(N_A, N_A + N_B)
LIG = slice(N_A + N_B, None)
MAP = {"A": "A", "B": "B"}


def featurize(conditioning=None):
    """(model features, query atom array) of SAMPLE with a conditioning block, as predict_rna.py builds them."""
    from nucleo.data.infer_data_pipeline_rna import NucleoInferenceDataset

    ds = NucleoInferenceDataset.__new__(NucleoInferenceDataset)
    ds.use_msa, ds.configs = False, SimpleNamespace(max_atom_templates=3)
    sample = copy.deepcopy(SAMPLE)
    if conditioning is not None:
        sample["conditioning"] = conditioning
    data, atom_array, _ = ds.process_one(sample)
    return data["input_feature_dict"], atom_array


def itt_features(conditioning, tmp_path, sample_name="q"):
    """The features inference-time training builds from the same block (a conditioning file of one block)."""
    from nucleo.data.dataset_rna import RNADataset

    feat, atom_array = featurize()
    path = tmp_path / "conditioning.json"
    path.write_text(json.dumps(conditioning))
    ds = RNADataset.__new__(RNADataset)
    ds.conditioning_json, ds.max_atom_templates = str(path), 3
    return ds._build_explicit_conditioning(feat, atom_array, sample_name)


def xyz(chain, res, k=0):
    """Template coordinate of atom k of a residue: chains on different axes, 4 A between neighbours."""
    base = {"A": (4.0 * res, 0.0, 0.0), "B": (0.0, 4.0 * res, 30.0), "C": (0.0, 0.0, 60.0)}[chain]
    return np.array(base, dtype=np.float32) + np.float32(0.25) * k


@pytest.fixture(scope="module")
def query():
    return featurize()


@pytest.fixture(scope="module")
def template_cif(query, tmp_path_factory):
    """A structure file with every query atom: C1' at xyz(chain, res), atom k of a residue at xyz(chain, res, k)."""
    import biotite.structure as struc
    import biotite.structure.io.pdbx as pdbx

    _, q = query
    t = struc.AtomArray(len(q))
    for name in ("chain_id", "res_id", "res_name", "atom_name", "element"):
        t.set_annotation(name, getattr(q, name))
    t.hetero = q.mol_type == "ligand"
    k = 0
    for i in range(len(q)):
        k = 0 if i == 0 or (q.chain_id[i], q.res_id[i]) != (q.chain_id[i - 1], q.res_id[i - 1]) else k + 1
        t.coord[i] = xyz(q.chain_id[i], q.res_id[i], 0 if q.atom_name[i] == "C1'" else k + 1)
    f = pdbx.CIFFile()
    pdbx.set_structure(f, t)
    path = tmp_path_factory.mktemp("tpl") / "template.cif"
    f.write(str(path))
    return str(path)


def c1(chain, residues):
    return np.stack([xyz(chain, r) for r in residues])


def slots(feat):
    return feat["template_coords"].numpy(), feat["template_coords_mask"].numpy(), int(feat["n_templates"])


@pytest.fixture
def np_draws(monkeypatch):
    """Record every numpy.random.random call (size, values) made while a test runs."""
    calls, real = [], np.random.random

    def random(size=None):
        out = real(size)
        calls.append(np.atleast_1d(out).copy())
        return out

    monkeypatch.setattr(np.random, "random", random)
    return calls


# ---------------------------------------------------------------- token-level template from one structure file

def test_no_conditioning_gives_no_conditioning_features(query):
    feat, _ = query
    assert not {"template_coords", "contact_map", "atom_template_coords", "rna_pred_distogram"} & set(feat)
    assert feat["asym_id"].tolist() == [0] * N_A + [1] * N_B + [2] * 10


def test_template_cif_one_slot_per_chain(template_cif):
    feat, _ = featurize({"template_cif": template_cif, "template_chain_mapping": MAP})
    coords, mask, n = slots(feat)
    assert n == 2 and coords.shape == (4, 24, 3) and mask.shape == (4, 24)
    assert mask[0, A].all() and mask[0].sum() == N_A and mask[1, B].all() and mask[1].sum() == N_B
    assert not mask[2:].any()
    np.testing.assert_array_equal(coords[0, A], c1("A", range(1, 9)))
    np.testing.assert_array_equal(coords[1, B], c1("B", range(1, 7)))
    assert (coords[mask == 0] == 0).all()


def test_template_unified_slot(template_cif):
    feat, _ = featurize({"template_cif": template_cif, "template_chain_mapping": MAP, "template_unified_slot": True})
    coords, mask, n = slots(feat)
    assert n == 1 and mask[0, A].all() and mask[0, B].all() and mask.sum() == N_A + N_B
    np.testing.assert_array_equal(coords[0, B], c1("B", range(1, 7)))


@pytest.mark.parametrize("offset", [2, {"A": 2, "B": 2}])
def test_template_residue_offset(template_cif, offset):
    # template residue = query residue - offset: query A3 takes template A1; A1 and A2 have no template residue
    feat, _ = featurize({"template_cif": template_cif, "template_chain_mapping": MAP,
                         "template_residue_offset": offset})
    coords, mask, n = slots(feat)
    assert n == 2 and mask[0, A].tolist() == [0, 0, 1, 1, 1, 1, 1, 1] and mask[1, B].tolist() == [0, 0, 1, 1, 1, 1]
    np.testing.assert_array_equal(coords[0, 2:N_A], c1("A", range(1, 7)))


def test_template_residue_map(template_cif):
    # an explicit {query residue: template residue} map for chain A; chain B keeps the offset rule (offset 0)
    feat, _ = featurize({"template_cif": template_cif, "template_chain_mapping": MAP,
                         "template_residue_map": {"A": {"1": 8, "2": 7, "5": 5}}})
    coords, mask, n = slots(feat)
    assert n == 2 and mask[0, A].tolist() == [1, 1, 0, 0, 1, 0, 0, 0] and mask[1, B].all()
    np.testing.assert_array_equal(coords[0, [0, 1, 4]], c1("A", [8, 7, 5]))


def test_template_slot_groups_and_ligand_key(template_cif):
    mapping = {**MAP, "L1": "C"}
    # without groups: the ligand's atom tokens go into every slot
    feat, q = featurize({"template_cif": template_cif, "template_chain_mapping": mapping})
    coords, mask, n = slots(feat)
    assert n == 2 and mask[0, LIG].all() and mask[1, LIG].all()
    lig_atoms = np.flatnonzero(q.mol_type == "ligand")
    np.testing.assert_array_equal(coords[0, LIG], np.stack([xyz("C", 1, k + 1) for k in range(len(lig_atoms))]))
    # with groups: slot 0 = A1-4 and the ligand, slot 1 = chain B and A5-8
    groups = [[["A", [[1, 4]]], "L1"], ["B", ["A", [[5, 8]]]]]
    feat, _ = featurize({"template_cif": template_cif, "template_chain_mapping": mapping,
                         "template_slot_groups": groups})
    coords, mask, n = slots(feat)
    assert n == 2
    assert mask[0, A].tolist() == [1, 1, 1, 1, 0, 0, 0, 0] and not mask[0, B].any() and mask[0, LIG].all()
    assert mask[1, A].tolist() == [0, 0, 0, 0, 1, 1, 1, 1] and mask[1, B].all() and not mask[1, LIG].any()
    with pytest.raises(Exception, match="L9"):
        featurize({"template_cif": template_cif, "template_chain_mapping": mapping,
                   "template_slot_groups": [["A", "L9"]]})


def test_template_include_and_exclude_residues(template_cif):
    base = {"template_cif": template_cif, "template_chain_mapping": MAP}
    # a bare number is a residue of chain A
    feat, _ = featurize({**base, "template_include_residues": [1, 2, {"chain": "B", "res": 6}]})
    _, mask, n = slots(feat)
    assert n == 2 and mask[0, A].tolist() == [1, 1, 0, 0, 0, 0, 0, 0] and mask[1, B].tolist() == [0, 0, 0, 0, 0, 1]
    feat, _ = featurize({**base, "template_exclude_residues": [8, {"chain": "B", "res": 1}]})
    coords, mask, n = slots(feat)
    assert n == 2 and mask[0, A].tolist() == [1] * 7 + [0] and mask[1, B].tolist() == [0, 1, 1, 1, 1, 1]
    assert (coords[0, 7] == 0).all()


def test_include_filter_that_empties_a_slot_keeps_the_slot_count(template_cif):
    # the filters run after the slots are counted: slot 1 (chain B) is emptied and still counted
    feat, _ = featurize({"template_cif": template_cif, "template_chain_mapping": MAP,
                         "template_include_residues": [1, 2, 3]})
    _, mask, n = slots(feat)
    assert n == 2 and mask[0].sum() == 3 and mask[1].sum() == 0


def test_template_dropout_draws_once_per_filled_slot(template_cif, np_draws):
    feat, _ = featurize({"template_cif": template_cif, "template_chain_mapping": MAP, "template_dropout": 0.5})
    _, mask, n = slots(feat)
    assert [len(d) for d in np_draws] == [N_A, N_B] and n == 2  # slot 0 first, one draw per filled token
    assert mask[0, A].tolist() == (np_draws[0] >= 0.5).astype(int).tolist()
    assert mask[1, B].tolist() == (np_draws[1] >= 0.5).astype(int).tolist()


def test_template_cif_wins_over_csv_files(template_cif, tmp_path):
    feat, _ = featurize({"template_cif": template_cif, "template_chain_mapping": MAP,
                         "template_csv_files": {"A": str(tmp_path / "absent.csv")}})
    assert int(feat["n_templates"]) == 2


# ---------------------------------------------------------------- token-level templates from per-chain CSV files

def _csv(path, chain_len, n_tpl):
    """A per-chain template CSV: template k has x = k and y = residue number at every residue."""
    cols = ["ID", "resname", "resid"] + [f"{a}_{k}" for k in range(1, n_tpl + 1) for a in "xyz"]
    rows = [",".join([f"T_{r}", "G", str(r)] + [str(v) for k in range(1, n_tpl + 1) for v in (k, r, 0)])
            for r in range(1, chain_len + 1)]
    path.write_text("\n".join([",".join(cols)] + rows) + "\n")
    return str(path)


def test_template_csv_files_slots_and_slot_mask(tmp_path):
    files = {"A": _csv(tmp_path / "a.templates.csv", N_A, 3), "B": _csv(tmp_path / "b.templates.csv", N_B, 1)}
    feat, _ = featurize({"template_csv_files": files})
    coords, mask, n = slots(feat)
    # slots interleave the chains: A's first, B's first, A's second, A's third; a slot holds one chain
    assert n == 4 and [int(coords[s, np.flatnonzero(mask[s])[0], 0]) for s in range(4)] == [1, 1, 2, 3]
    assert [("A" if mask[s, A].any() else "B") for s in range(4)] == ["A", "B", "A", "A"]
    assert all(mask[s].sum() == (N_B if s == 1 else N_A) for s in range(4)) and not mask[:, LIG].any()
    feat, _ = featurize({"template_csv_files": files, "template_max_slots": 2})
    assert int(feat["n_templates"]) == 2 and feat["template_coords"].shape[0] == 2
    # the mask keeps slots 1 and 3 of the four; they move to the front
    feat, _ = featurize({"template_csv_files": files, "template_slot_mask": [0, 1, 0, 1]})
    coords, mask, n = slots(feat)
    assert n == 2 and mask[0, B].all() and mask[1, A].all() and int(coords[1, 0, 0]) == 3 and not mask[2:].any()
    with pytest.raises(Exception, match="template_gate"):
        featurize({"template_csv_files": files, "template_gate": "strict"})


# ---------------------------------------------------------------- contacts

def test_contact_pairs_forms_and_weights():
    pairs = [
        [1, 8],  # two numbers: residues of chain A, in contact
        {"chain_i": "A", "res_i": 2, "chain_j": "B", "res_j": 5},
        {"chain_i": "A", "res_i": 3, "chain_j": "B", "res_j": 1, "weight": -1},  # far apart
        {"chain_i": "B", "res_i": 2, "chain_j": "B", "res_j": 6, "weight": 0},  # known to be neither
        {"chain_i": "C", "res_i": 1, "atom_i": "N6", "chain_j": "A", "res_j": 4},  # one ligand atom
        {"chain_i": "A", "res_i": 5, "chain_j": "C", "res_j": 1},  # a ligand without an atom name: its last atom
        {"chain_i": "A", "res_i": 99, "chain_j": "A", "res_j": 1},  # no such residue: dropped with a warning
    ]
    feat, q = featurize({"contact_pairs": pairs})
    cm, mk = feat["contact_map"].numpy(), feat["contact_map_mask"].numpy()
    assert cm.shape == mk.shape == (24, 24) and np.array_equal(cm, cm.T) and np.array_equal(mk, mk.T)
    lig_names = list(q.atom_name[q.mol_type == "ligand"])
    n6, last = N_A + N_B + lig_names.index("N6"), 23
    expected = {(0, 7): 1.0, (1, N_A + 4): 1.0, (2, N_A): -1.0, (N_A + 1, N_A + 5): 0.0, (n6, 3): 1.0, (4, last): 1.0}
    assert mk.sum() == 2 * len(expected)
    for (i, j), w in expected.items():
        assert mk[i, j] == 1 and cm[i, j] == w, (i, j)


def test_secondary_structure_both_forms():
    feat, _ = featurize({"secondary_structure": "((....))"})  # a string is chain A
    cm, mk = feat["contact_map"].numpy(), feat["contact_map_mask"].numpy()
    assert {tuple(p) for p in np.argwhere(np.triu(mk))} == {(0, 7), (1, 6)} and (cm[mk > 0] == 1).all()
    feat, _ = featurize({"secondary_structure": {"B": "(.[.)]"}, "contact_pairs": [[1, 8]]})
    mk = feat["contact_map_mask"].numpy()
    assert {tuple(p) for p in np.argwhere(np.triu(mk))} == {(0, 7), (N_A, N_A + 4), (N_A + 2, N_A + 5)}
    with pytest.raises(Exception, match="characters"):
        featurize({"secondary_structure": "((..))"})  # 6 characters for the 8 residues of chain A


def test_contact_dropout_draws_once_over_all_pairs(np_draws):
    pairs = [[1, 8], [2, 7], [3, 6]]
    feat, _ = featurize({"contact_pairs": pairs, "secondary_structure": {"B": "(....)"}, "contact_dropout": 0.5})
    assert [len(d) for d in np_draws] == [4]  # listed pairs first, then the dot-bracket pairs
    kept = np_draws[0] >= 0.5
    mk = feat["contact_map_mask"].numpy() if "contact_map_mask" in feat else np.zeros((24, 24))
    tokens = [(0, 7), (1, 6), (2, 5), (N_A, N_A + 5)]
    assert [int(mk[i, j]) for i, j in tokens] == kept.astype(int).tolist() and mk.sum() == 2 * kept.sum()


# ---------------------------------------------------------------- distance maps

def _distogram_bins(feat):
    dg = feat["rna_pred_distogram"][0].numpy()
    return dg, feat["rna_pred_distogram_mask"][0].numpy(), feat["rna_pred_expdist"][0].numpy()


def test_custom_distogram_npz(tmp_path):
    dist, mask = np.zeros((24, 24), np.float32), np.zeros((24, 24), np.float32)
    for (i, j), d in {(0, 1): 4.0, (0, 2): 4.5, (0, 3): 60.0, (1, 2): 3.0}.items():
        dist[i, j] = dist[j, i] = d
        mask[i, j] = mask[j, i] = 1
    path = tmp_path / "dgram.npz"
    np.savez(path, dist=dist, mask=mask)
    feat, _ = featurize({"custom_distogram_npz": str(path)})
    dg, pm, ed = _distogram_bins(feat)
    assert dg.shape == (24, 24, 39) and int(feat["n_templates"]) == 1 and "template_coords" not in feat
    np.testing.assert_array_equal(pm, mask)
    np.testing.assert_array_equal(ed, dist)
    assert dg[0, 1].argmax() == 0 and dg[0, 1].sum() == 1  # 4.0 A: the first bin, (3.25, 4.5)
    # a distance on a bin edge, outside the range or below it falls in no bin; the pair stays asserted
    assert dg[0, 2].sum() == 0 and dg[0, 3].sum() == 0 and dg[1, 2].sum() == 0
    with pytest.raises(Exception, match="n_tokens"):
        np.savez(path, dist=dist[:5, :5], mask=mask[:5, :5])
        featurize({"custom_distogram_npz": str(path)})


def test_template_block_diagonal(template_cif):
    base = {"template_cif": template_cif, "template_chain_mapping": MAP}
    feat, _ = featurize({**base, "template_block_diagonal": True})
    dg, pm, ed = _distogram_bins(feat)
    # the two slots become one distance map with a block per slot; the slots are kept beside it
    assert int(feat["n_templates"]) == 1 and "template_coords" in feat
    block = np.zeros((24, 24), np.float32)
    block[A, A] = block[B, B] = 1
    np.testing.assert_array_equal(pm, block)
    assert ed[0, 1] == 4.0 and ed[0, 2] == 8.0 and ed[N_A, N_A + 3] == 12.0 and ed[0, N_A] == 0
    assert dg[0, 1].argmax() == 0 and dg[0, 2].argmax() == 3  # 8.0 A: the bin from 7.0
    assert dg[0, 0].sum() == 0 and dg[0, N_A].sum() == 0  # the diagonal (0 A) and pairs across blocks: no bin
    with pytest.raises(Exception, match="template_block_diagonal"):
        featurize({"template_block_diagonal": True})
    with pytest.raises(Exception, match="Choose one"):
        featurize({**base, "template_block_diagonal": True, "custom_distogram_npz": "x.npz"})


def test_distance_on_a_bin_edge_is_in_no_bin(tmp_path, query):
    """4.5 A is the edge between the first two bins. The block-diagonal map puts it in no bin, as the distance-map file
    does (test_custom_distogram_npz) and as the model does for template slots; the pair stays asserted."""
    import biotite.structure as struc
    import biotite.structure.io.pdbx as pdbx

    t = struc.AtomArray(2)
    t.chain_id, t.res_id, t.res_name = np.array(["A", "A"]), np.array([1, 2]), np.array(["G", "G"])
    t.atom_name, t.element = np.array(["C1'", "C1'"]), np.array(["C", "C"])
    t.coord = np.array([[0.0, 0.0, 0.0], [4.5, 0.0, 0.0]], dtype=np.float32)
    f = pdbx.CIFFile()
    pdbx.set_structure(f, t)
    f.write(str(tmp_path / "edge.cif"))
    feat, _ = featurize({"template_cif": str(tmp_path / "edge.cif"), "template_chain_mapping": {"A": "A"},
                         "template_block_diagonal": True})
    dg, pm, ed = _distogram_bins(feat)
    assert ed[0, 1] == 4.5 and pm[0, 1] == 1 and dg[0, 1].sum() == 0


# ---------------------------------------------------------------- atom-level templates

def _mappings(chain, residues, to=None):
    return [{"template_chain": chain, "template_res": (to or {}).get(r, r), "query_chain": chain, "query_res": r}
            for r in residues]


def test_atom_template_path_form(template_cif):
    feat, q = featurize({"atom_template_cif": template_cif, "atom_template_mappings": _mappings("A", [2, 3])})
    coords, mask = feat["atom_template_coords"].numpy(), feat["atom_template_mask"].numpy()
    assert coords.shape == (3, len(q), 3) and mask.shape == (3, len(q))
    want = (q.chain_id == "A") & np.isin(q.res_id, [2, 3])
    assert np.array_equal(mask[0].astype(bool), want) and not mask[1:].any()
    i = int(np.flatnonzero(want & (q.atom_name == "C1'"))[0])
    np.testing.assert_array_equal(coords[0, i], xyz("A", 2))


def test_atom_template_list_form_one_slot_per_entry(template_cif):
    entries = [{"cif": template_cif, "mappings": _mappings("A", [1])},
               {"cif": template_cif, "mappings": _mappings("B", [4, 5])}]
    feat, q = featurize({"atom_template_cif": entries})
    mask = feat["atom_template_mask"].numpy().astype(bool)
    assert np.array_equal(mask[0], (q.chain_id == "A") & (q.res_id == 1))
    assert np.array_equal(mask[1], (q.chain_id == "B") & np.isin(q.res_id, [4, 5])) and not mask[2].any()


def test_atom_template_other_base_gives_the_sugar_phosphate_only(template_cif):
    # query A4 is U, template A1 is G: base atoms of the same name sit elsewhere, so only the backbone is taken
    feat, q = featurize({"atom_template_cif": template_cif,
                         "atom_template_mappings": _mappings("A", [4], to={4: 1})})
    mask = feat["atom_template_mask"].numpy()[0].astype(bool)
    names = set(q.atom_name[mask])
    assert names and "C1'" in names and "P" in names and not names & {"N1", "C2", "N3", "C4", "C5", "C6"}
    assert set(q.res_id[mask]) == {4}


# ---------------------------------------------------------------- inference-time training reads the same block

def test_itt_builds_the_same_features_as_prediction(template_cif, tmp_path):
    block = {"template_cif": template_cif, "template_chain_mapping": MAP, "template_unified_slot": True,
             "contact_pairs": [[1, 8], {"chain_i": "A", "res_i": 2, "chain_j": "B", "res_j": 5, "weight": -1}],
             "atom_template_cif": [{"cif": template_cif, "mappings": _mappings("A", [2, 3])}]}
    pred, _ = featurize(block)
    itt = itt_features(block, tmp_path)
    keys = {"template_coords", "template_coords_mask", "n_templates", "contact_map", "contact_map_mask",
            "atom_template_coords", "atom_template_mask"}
    assert set(itt) == keys
    for k in keys:
        np.testing.assert_array_equal(np.asarray(itt[k]), pred[k].numpy(), err_msg=k)


def test_itt_template_beside_a_distance_map_counts_one_template(template_cif, tmp_path):
    # the distance map sets n_templates to 1 on both paths; the template slots stay in the features
    dist, mask = np.full((24, 24), 8.0, np.float32), np.ones((24, 24), np.float32)
    np.savez(tmp_path / "dgram.npz", dist=dist, mask=mask)
    block = {"template_cif": template_cif, "template_chain_mapping": MAP,
             "custom_distogram_npz": str(tmp_path / "dgram.npz")}
    pred, _ = featurize(block)
    itt = itt_features(block, tmp_path)
    assert int(pred["n_templates"]) == int(itt["n_templates"]) == 1
    np.testing.assert_array_equal(np.asarray(itt["template_coords_mask"]), pred["template_coords_mask"].numpy())


def test_itt_mask_dtype_is_int32(template_cif, tmp_path):
    # prediction converts the masks to int64; inference-time training keeps the builders' int32
    block = {"template_cif": template_cif, "template_chain_mapping": MAP, "contact_pairs": [[1, 8]]}
    itt = itt_features(block, tmp_path)
    pred, _ = featurize(block)
    for k in ("template_coords_mask", "contact_map_mask", "n_templates"):
        assert itt[k].dtype == torch.int32 and pred[k].dtype == torch.int64, k


def test_itt_refuses_keys_it_does_not_apply(template_cif, tmp_path):
    # prediction fields that inference-time training has no code for, and a key that is no field at all
    block = {"template_cif": template_cif, "template_chain_mapping": MAP}
    for extra in ({"secondary_structure": "((....))"}, {"template_dropout": 0.9}, {"template_include_residues": [1]},
                  {"template_block_diagonal": True}, {"template_csv_files": {"A": "a.csv"}}, {"no_such_key": 1},
                  {"max_atom_templates": 4}):  # the slot count is the model's, from the config
        with pytest.raises(ValueError, match=f"does not apply the conditioning keys .*{next(iter(extra))}"):
            itt_features({**block, **extra}, tmp_path)


def test_prediction_warns_once_on_unknown_keys(template_cif, caplog):
    block = {"template_cif": template_cif, "template_chain_mapping": MAP}
    plain, _ = featurize(block)
    with caplog.at_level("WARNING"):
        extra, _ = featurize({**block, "no_such_key": 1, "template_cfi": "x"})
    warnings = [r.getMessage() for r in caplog.records if "not conditioning fields" in r.getMessage()]
    assert len(warnings) == 1 and "no_such_key" in warnings[0] and "template_cfi" in warnings[0]
    assert set(extra) == set(plain)
    for k in ("template_coords", "template_coords_mask", "n_templates"):
        np.testing.assert_array_equal(extra[k].numpy(), plain[k].numpy())


def test_itt_refuses_what_prediction_drops_with_a_warning(template_cif, tmp_path):
    with pytest.raises(ValueError, match="contact pairs"):
        itt_features({"contact_pairs": [[1, 8], [1, 99]]}, tmp_path)  # one pair maps to no token
    with pytest.raises(ValueError, match="mapped ZERO atoms"):
        itt_features({"atom_template_cif": template_cif, "atom_template_mappings": _mappings("A", [77])}, tmp_path)
    dist = np.zeros((24, 24), np.float32)
    np.savez(tmp_path / "empty.npz", dist=dist, mask=dist)
    with pytest.raises(ValueError, match="ZERO pairs"):
        itt_features({"custom_distogram_npz": str(tmp_path / "empty.npz")}, tmp_path)
    with pytest.raises(ValueError, match="no recognised conditioning"):
        itt_features({"contact_pairs": []}, tmp_path)
    with pytest.raises(KeyError, match="no conditioning for sample"):
        itt_features({"other_sample": {"contact_pairs": [[1, 8]]}}, tmp_path)


def test_itt_template_that_maps_nothing_is_refused_with_its_message(template_cif, tmp_path):
    with pytest.raises(ValueError, match="mapped ZERO tokens"):
        itt_features({"template_cif": template_cif, "template_chain_mapping": {"A": "Z"}}, tmp_path)


def test_itt_int_residue_offset(template_cif, tmp_path):
    block = {"template_cif": template_cif, "template_chain_mapping": MAP}
    as_int = itt_features({**block, "template_residue_offset": 2}, tmp_path)
    as_dict = itt_features({**block, "template_residue_offset": {"A": 2, "B": 2}}, tmp_path)
    for k in ("template_coords", "template_coords_mask"):
        np.testing.assert_array_equal(np.asarray(as_int[k]), np.asarray(as_dict[k]))
