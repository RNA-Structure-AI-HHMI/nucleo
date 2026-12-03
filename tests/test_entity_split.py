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

"""data.split_identical_entities, the per-checkpoint entity form at inference (separate entities for Nucleo post-CASP,
one entity for the fleet members, set through each checkpoint's config).
On (the repo default): a predict_rna JSON with `count: N` featurizes exactly as the same chains listed as N entries
(every feature, the MSA included), each copy its own entity (sym_id 0); a ligand of count N stays one entity; covalent
bonds and constraint entity / copy numbers follow the split; and one_entity_per_polymer_chain on the one-entity form
(what runner/inference_rna.py applies to the pkl features) gives the same entity_id / sym_id.
Off: neither entity_split function runs (count N = one entity of N copies); the key reaches the parsed config from
the CLI and from a checkpoint's sidecar (the fleet members' and specialists': false, Nucleo post-CASP's: true).
Run (on LSF, a few minutes): PYTHONPATH=. python -m pytest tests/test_entity_split.py"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nucleo.data.infer_data_pipeline_rna import NucleoInferenceDataset
from nucleo.data.inference.entity_split import expand_polymer_counts, one_entity_per_polymer_chain
from nucleo.data.inference.json_parser import add_entity_atom_array
from nucleo.data.inference.json_to_feature import SampleDictToFeatures
from nucleo.utils.seed import seed_everything

RNA = "GGACGAUACCGCAGCGUAUCC"
PROT = "MKTAYIAKQRQISFVKSHFSRQ"
RNA_MSA = f">query\n{RNA}\n>hit1\nGGACGAUACCGCAGCGUAUCA\n>hit2\nGGAC-AUACCGCAGCGUAUCC\n"
PROT_MSA = f">query\n{PROT}\n>hit1\nMKTAYIAKQRQISFVKSHFSRA\n"


def featurize(sample, split=None):
    """process_one's features; split None = a config without the key (the repo default, on), else the key's value."""
    ds = NucleoInferenceDataset.__new__(NucleoInferenceDataset)
    cfg = SimpleNamespace() if split is None else SimpleNamespace(data=SimpleNamespace(split_identical_entities=split))
    ds.use_msa, ds.esm_enable, ds.configs = True, False, cfg
    seed_everything(seed=101, deterministic=True)
    data, atom_array, _ = ds.process_one(sample)
    return data["input_feature_dict"], atom_array


def rna(n=1):
    return {"rnaSequence": {"sequence": RNA, "count": n, "unpairedMsa": RNA_MSA}}


def prot(n=1):
    return {"proteinChain": {"sequence": PROT, "count": n, "unpairedMsa": PROT_MSA}}


def same(x, y):
    if isinstance(x, dict):
        return isinstance(y, dict) and set(x) == set(y) and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return type(x) is type(y) and len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    if isinstance(x, np.ndarray) or torch.is_tensor(x):
        x, y = (
            torch.as_tensor(np.asarray(x) if isinstance(x, np.ndarray) else x),
            torch.as_tensor(np.asarray(y) if isinstance(y, np.ndarray) else y),
        )
        return x.shape == y.shape and torch.equal(x, y)
    return x == y


def assert_same(a, b):
    assert set(a) == set(b), set(a) ^ set(b)
    for k in a:
        assert same(a[k], b[k]), (k, type(a[k]))


def entities(feat):
    """[(asym, entity, sym)] per chain."""
    return sorted({(int(a), int(e), int(s)) for a, e, s in zip(feat["asym_id"], feat["entity_id"], feat["sym_id"])})


def check_count_vs_listed(count_seqs, listed_seqs, want):
    a, aa = featurize({"name": "t", "sequences": count_seqs})
    b, ab = featurize({"name": "t", "sequences": listed_seqs})
    assert_same(a, b)
    assert list(aa.label_entity_id) == list(ab.label_entity_id)
    assert entities(a) == want, entities(a)
    # the evals path: one-entity features relabelled in place
    one, _, _ = SampleDictToFeatures(add_entity_atom_array({"name": "t", "sequences": count_seqs})).get_feature_dict()
    assert len({int(e) for e in one["entity_id"]}) < len(want) or len(want) == 1
    one_entity_per_polymer_chain(one)
    assert torch.equal(one["entity_id"], a["entity_id"]) and torch.equal(one["sym_id"], a["sym_id"])
    print(f"PASS {entities(a)}")


@pytest.mark.data("ccd")
def test_rna_homodimer():
    check_count_vs_listed([rna(2)], [rna(), rna()], [(0, 0, 0), (1, 1, 0)])


@pytest.mark.data("ccd")
def test_protein_homodimer_with_rna():
    check_count_vs_listed([prot(2), rna()], [prot(), prot(), rna()], [(0, 0, 0), (1, 1, 0), (2, 2, 0)])


@pytest.mark.data("ccd")
def test_ligand_copies_stay_one_entity():
    lig = {"ligand": {"ligand": "CCD_GTP", "count": 2}}
    check_count_vs_listed(
        [rna(3), lig], [rna(), rna(), rna(), lig], [(0, 0, 0), (1, 1, 0), (2, 2, 0), (3, 3, 0), (4, 3, 1)]
    )


@pytest.mark.data("ccd")
def test_covalent_bonds_follow_the_split():
    lig = {"ligand": {"ligand": "CCD_GTP", "count": 2}}
    bond = {"entity1": 1, "position1": len(RNA), "atom1": "O3'", "entity2": 2, "position2": 1, "atom2": "PG"}
    count = {"name": "t", "sequences": [rna(2), lig], "covalent_bonds": [bond]}
    listed = {
        "name": "t",
        "sequences": [rna(), rna(), lig],
        "covalent_bonds": [
            {**bond, "entity1": 1, "copy1": 1, "entity2": 3, "copy2": 1},
            {**bond, "entity1": 2, "copy1": 1, "entity2": 3, "copy2": 2},
        ],
    }
    assert expand_polymer_counts(count)["covalent_bonds"] == listed["covalent_bonds"]
    a, _ = featurize(count)
    b, _ = featurize(listed)
    assert_same(a, b)
    assert int(a["token_bonds"].sum()) > 0
    # explicit copies and the constraint block
    c = {
        "name": "t",
        "sequences": [lig, rna(2)],
        "covalent_bonds": [
            {
                "left_entity": 2,
                "left_copy": 2,
                "left_position": 1,
                "left_atom": "P",
                "right_entity": 1,
                "right_copy": 2,
                "right_position": 1,
                "right_atom": "PG",
            }
        ],
        "constraint": {
            "contact": [
                {"entity1": 2, "copy1": 2, "position1": 3, "entity2": 1, "copy2": 1, "position2": 1, "max_distance": 8}
            ],
            "pocket": {
                "binder_chain": {"entity": 1, "copy": 2},
                "max_distance": 6,
                "contact_residues": [{"entity": 2, "copy": 1, "position": 4}],
            },
        },
    }
    e = expand_polymer_counts(c)
    assert [list(s) for s in e["sequences"]] == [["ligand"], ["rnaSequence"], ["rnaSequence"]]
    assert e["covalent_bonds"][0]["left_entity"] == 3 and e["covalent_bonds"][0]["left_copy"] == 1
    assert e["covalent_bonds"][0]["right_entity"] == 1 and e["covalent_bonds"][0]["right_copy"] == 2
    assert (e["constraint"]["contact"][0]["entity1"], e["constraint"]["contact"][0]["copy1"]) == (3, 1)
    assert e["constraint"]["pocket"]["binder_chain"] == {"entity": 1, "copy": 2}
    assert e["constraint"]["pocket"]["contact_residues"][0] == {"entity": 2, "copy": 1, "position": 4}
    assert c["sequences"][1]["rnaSequence"]["count"] == 2  # input untouched
    print("PASS covalent bonds / constraint")


def test_no_split_returns_input():
    s = {"name": "t", "sequences": [rna(), {"ligand": {"ligand": "CCD_MG", "count": 3}}]}
    assert expand_polymer_counts(s) is s


@pytest.mark.data("ccd")
def test_explicit_on_equals_default():
    a, _ = featurize({"name": "t", "sequences": [rna(2)]}, split=True)
    b, _ = featurize({"name": "t", "sequences": [rna(2)]})
    assert_same(a, b)


@pytest.mark.data("ccd")
def test_off_is_the_code_before_the_split(monkeypatch):
    """Off: neither entity_split function is called, count N is one entity of N copies and N listed entries stay N
    entities."""
    import nucleo.data.infer_data_pipeline_rna as P

    def boom(*a, **k):
        raise AssertionError("entity_split called with data.split_identical_entities false")

    monkeypatch.setattr(P, "expand_polymer_counts", boom)
    monkeypatch.setattr(P, "one_entity_per_polymer_chain", boom)
    a, _ = featurize({"name": "t", "sequences": [rna(2)]}, split=False)
    assert entities(a) == [(0, 0, 0), (1, 0, 1)], entities(a)
    b, _ = featurize({"name": "t", "sequences": [rna(), rna()]}, split=False)
    assert entities(b) == [(0, 0, 0), (1, 1, 0)], entities(b)
    c, _ = featurize({"name": "t", "sequences": [prot(2), rna()]}, split=False)
    assert entities(c) == [(0, 0, 0), (1, 0, 1), (2, 1, 0)], entities(c)
    # the one-entity features off == SampleDictToFeatures on the JSON as given (no expansion, no relabel)
    one, _, _ = SampleDictToFeatures(add_entity_atom_array({"name": "t", "sequences": [rna(2)]})).get_feature_dict()
    for k in ("entity_id", "sym_id", "asym_id", "entity_mol_id"):
        assert torch.equal(torch.as_tensor(one[k]), torch.as_tensor(a[k])), k
    print("PASS off")


@pytest.mark.data("ccd")
def test_off_and_on_differ_only_in_entity_labels():
    """count N, off vs on: the same tensors except entity_id / sym_id / entity_mol_id (the model reads the entity form
    only through those)."""
    a, _ = featurize({"name": "t", "sequences": [rna(2), prot()]}, split=False)
    b, _ = featurize({"name": "t", "sequences": [rna(2), prot()]}, split=True)
    assert set(a) == set(b)
    differ = sorted(k for k in a if not same(a[k], b[k]))
    assert set(differ) <= {"entity_id", "sym_id", "entity_mol_id"} and {"entity_id", "sym_id"} <= set(differ), differ


def test_key_reaches_the_parsed_config(tmp_path):
    """The repo default is on; --data.split_identical_entities false and a fleet member's sidecar turn it off; the
    post-CASP sidecar keeps it on (runner/ckpt_config.apply_checkpoint_config, as predict_rna / inference_rna)."""
    from pathlib import Path
    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from configs.configs_inference_rna import inference_rna_configs
    from nucleo.config import parse_configs
    from nucleo.data.inference.entity_split import split_identical_entities_enabled
    from runner.ckpt_config import apply_checkpoint_config

    repo = Path(__file__).resolve().parents[1]

    def cfg(arg_str=""):
        return parse_configs(
            {**configs_base, "data": data_configs, **inference_rna_configs},
            arg_str=arg_str,
            fill_required_with_null=True,
        )

    assert split_identical_entities_enabled(cfg()) is True
    assert split_identical_entities_enabled(cfg("--data.split_identical_entities false ")) is False
    for pt, want in (
        ("release_data/checkpoints/casp_fleet/PDB-2.pt", False),
        ("release_data/checkpoints/casp_fleet/Distilled-2.pt", False),
        ("release_data/checkpoints/nucleo_post_casp.pt", True),
    ):
        sc = repo / (pt[:-3] + ".nucleo_config.yaml")
        stub = tmp_path / Path(pt).parent.name / Path(pt).name  # a stand-in .pt next to a copy of the sidecar
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_bytes(b"")
        (stub.parent / sc.name).write_text(sc.read_text())
        c = cfg()
        apply_checkpoint_config(c, str(stub), keys=set(), log=lambda *a: None)
        assert split_identical_entities_enabled(c) is want, pt
        # an explicit command line wins over the checkpoint's value (not an architecture key)
        c = cfg(f"--data.split_identical_entities {str(not want).lower()} ")
        apply_checkpoint_config(c, str(stub), keys={"data.split_identical_entities"}, log=lambda *a: None)
        assert split_identical_entities_enabled(c) is (not want), pt
    for prof, want in (("protenix_v1", False), ("conditioning_arch", True)):
        c = cfg()
        apply_checkpoint_config(
            c, None, explicit=str(repo / f"configs/ckpt_profiles/{prof}.yaml"), keys=set(), log=lambda *a: None
        )
        assert split_identical_entities_enabled(c) is want, prof
    print("PASS config key")


if __name__ == "__main__":
    test_rna_homodimer()
    test_protein_homodimer_with_rna()
    test_ligand_copies_stay_one_entity()
    test_covalent_bonds_follow_the_split()
    test_no_split_returns_input()
    test_explicit_on_equals_default()
    test_off_and_on_differ_only_in_entity_labels()
    print("ALL PASS (run under pytest for the off / config tests)")
