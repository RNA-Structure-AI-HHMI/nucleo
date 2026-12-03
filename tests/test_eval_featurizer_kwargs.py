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

"""inference_rna.py builds its eval-cell template featurizers with the training loader's contact / atom-template kwargs.

A featurizer built without these kwargs takes the PerChainTemplateFeaturizer defaults and not the run's settings: with
a checkpoint configured for another number of atom-template slots the input embedder then fails, and a configured
far-apart threshold is not applied.
Checks, on AF3RNAInference.init_data() of a bare instance (no model): the eval cells' featurizers carry the same
contact / atom-template settings as dataloader_rna._build_complex_dataset's featurizer.
Run (on LSF, a few minutes): PYTHONPATH=. python tests/test_eval_featurizer_kwargs.py
"""

import os
import sys

from configs.configs_data import DATA_ROOT_DIR as D

LEAK_SETS = ["eval_internal", "eval_external"]
# The contact / atom-template settings dataloader_rna._build_complex_dataset passes to every featurizer it builds.
KWARGS = [
    "contact_nuc_threshold",
    "contact_ligand_threshold",
    "contact_protein_threshold",
    "contact_intraligand_threshold",
    "contact_no_interaction_threshold",
    "atom_template_pocket_threshold",
    "atom_template_interface_threshold",
    "max_atom_templates",
    "atom_template_min_slot_atoms",
    "atom_template_max_slot_atoms",
]


def _configs():
    sys.argv = [
        "x",
        "--project",
        "p",
        "--run_name",
        "r",
        "--base_dir",
        "/tmp/unused",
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
        ",".join(LEAK_SETS),
        "--data.msa.enable",
        "true",
        "--data.msa.enable_rna_msa",
        "true",
        "--data.template.enable_3D",
        "true",
        "--data.template.enable_contact",
        "true",
        "--data.chemical_mapping.enable_1D",
        "false",
        "--data.chemical_mapping.enable_2D",
        "false",
    ]
    from ml_collections.config_dict import ConfigDict

    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from configs.configs_model_type import model_configs
    from nucleo.config import parse_configs, parse_sys_args

    configs = parse_configs({**configs_base, **{"data": data_configs}}, parse_sys_args())
    configs.update(ConfigDict(model_configs[configs.model_name]))
    return configs


def _featurizers(dataset):
    if hasattr(dataset, "datasets"):  # a union test set (ConcatDataset of its components)
        return [f for d in dataset.datasets for f in _featurizers(d)]
    ds = dataset
    while hasattr(ds, "dataset") and not hasattr(ds, "base_dataset"):
        ds = ds.dataset
    f = getattr(getattr(ds, "base_dataset", ds), "template_featurizer", None)
    return [f] if f is not None else []


def test_leak_featurizers_match_training_loader():
    if not os.path.isdir(D):
        print(f"SKIP test_leak_featurizers_match_training_loader: {D} not found")
        return
    configs = _configs()
    from nucleo.data.dataloader_rna import _build_complex_dataset
    from runner.inference_rna import AF3RNAInference

    ref = _featurizers(_build_complex_dataset(configs, "eval_external", mol_types={"rna", "dna"}, mode="test"))[0]
    want = {k: getattr(ref, k) for k in KWARGS}
    assert want["max_atom_templates"] == int(configs.max_atom_templates) == 3, want["max_atom_templates"]
    assert want["contact_no_interaction_threshold"] == float(configs.data.template.contact_no_interaction_threshold)
    print(f"training loader: {want}")

    runner = AF3RNAInference.__new__(AF3RNAInference)
    runner.configs = configs
    runner.print = lambda m: None
    runner.init_data()
    assert sorted(runner.test_dls) == sorted(LEAK_SETS), sorted(runner.test_dls)
    bad = []
    for name in sorted(runner.test_dls):
        subs = _featurizers(runner.test_dls[name].dataset)
        assert subs, f"{name}: no template featurizer"
        for f in subs:
            got = {k: getattr(f, k) for k in KWARGS}
            diff = {k: (got[k], want[k]) for k in KWARGS if got[k] != want[k]}
            print(f"{name}: {'OK' if not diff else 'DIFF (inference, training) ' + str(diff)}")
            if diff:
                bad.append(name)

    assert not bad, f"{len(bad)} of {len(runner.test_dls)} sets differ from the training loader: {bad}"


if __name__ == "__main__":
    test_leak_featurizers_match_training_loader()
    print("OK")
