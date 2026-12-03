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

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Copyright 2024 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Nucleo Inference Data Pipeline

Extends Protenix's InferenceDataset with the `conditioning` block of an input (docs/input_json.md): token-level
templates, contacts, atom-level templates and distance maps. The block is parsed and turned into model features by
nucleo/data/conditioning (ConditioningSpec, build_conditioning), the features the training loader builds through
PerChainTemplateFeaturizer.
"""

import json
import logging
import time
import traceback
import warnings
from typing import Any, Mapping

import torch
from biotite.structure import AtomArray
from torch.utils.data import DataLoader, Dataset, DistributedSampler

# Imported for its side effect: data_pipeline sets torch's file_system sharing strategy for DataLoader workers.
from nucleo.data.pipeline.data_pipeline import DataPipeline  # noqa: F401
from nucleo.data.conditioning.build import build_conditioning
from nucleo.data.conditioning.spec import ConditioningSpec
from nucleo.data.conditioning.tokens import QueryTokens
from nucleo.data.inference.json_to_feature import SampleDictToFeatures
from nucleo.data.inference.entity_split import (
    expand_polymer_counts,
    one_entity_per_polymer_chain,
    split_identical_entities_enabled,
)
from nucleo.data.msa.msa_featurizer import (
    InferenceMSAFeaturizer,
    merge_single_protein_paired_msa_enabled,
)
from nucleo.data.utils import data_type_transform, make_dummy_feature
from nucleo.utils.distributed import DIST_WRAPPER
from nucleo.utils.torch_utils import collate_fn_identity, dict_to_tensor

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", module="biotite")

# -----------------------------------------------------------------------
# Main inference dataset
# -----------------------------------------------------------------------


def get_rna_inference_dataloader(configs: Any) -> DataLoader:
    """Creates a DataLoader for Nucleo inference with conditioning support."""
    inference_dataset = NucleoInferenceDataset(
        input_json_path=configs.input_json_path,
        configs=configs,
        dump_dir=configs.dump_dir,
        use_msa=configs.use_msa,
    )
    sampler = DistributedSampler(
        dataset=inference_dataset,
        num_replicas=DIST_WRAPPER.world_size,
        rank=DIST_WRAPPER.rank,
        shuffle=False,
    )
    dataloader = DataLoader(
        dataset=inference_dataset,
        batch_size=1,
        sampler=sampler,
        collate_fn=collate_fn_identity,
        num_workers=configs.num_workers,
    )
    return dataloader


class NucleoInferenceDataset(Dataset):
    """
    Inference dataset for Nucleo that supports conditioning features.

    Extends the Protenix InferenceDataset flow:
      1. Parse JSON → SampleDictToFeatures → base features
      2. MSA features (if available)
      3. The query sequence as the MSA when none is given
      4. Conditioning features from the JSON "conditioning" block (nucleo/data/conditioning)
    """

    def __init__(
        self,
        input_json_path: str,
        dump_dir: str,
        use_msa: bool = True,
        configs=None,
    ) -> None:
        self.input_json_path = input_json_path
        self.dump_dir = dump_dir
        self.use_msa = use_msa
        self.configs = configs

        with open(self.input_json_path, "r") as f:
            self.inputs = json.load(f)

    def process_one(
        self,
        single_sample_dict: Mapping[str, Any],
    ) -> tuple[dict[str, torch.Tensor], AtomArray, dict[str, float]]:
        """
        Processes a single sample, including conditioning features.
        """
        # --- Step 1: Base features (same as Protenix) ---
        t0 = time.time()
        # data.split_identical_entities (per checkpoint; nucleo/data/inference/entity_split.py): on,
        # a polymer entry of count N becomes N entries, so count N and N listed entries featurize identically, each
        # polymer chain its own entity; off, the JSON's own entities (count N = one entity of N copies).
        split = split_identical_entities_enabled(self.configs)
        if split:
            single_sample_dict = expand_polymer_counts(single_sample_dict)
        sample2feat = SampleDictToFeatures(single_sample_dict)
        features_dict, atom_array, token_array = sample2feat.get_feature_dict()
        if split:
            one_entity_per_polymer_chain(features_dict)
        features_dict["distogram_rep_atom_mask"] = torch.Tensor(
            atom_array.distogram_rep_atom_mask
        ).long()
        entity_poly_type = sample2feat.entity_poly_type
        t1 = time.time()

        # --- Step 2: MSA features ---
        msa_features = (
            InferenceMSAFeaturizer.make_msa_feature(
                bioassembly=single_sample_dict["sequences"],
                atom_array=atom_array,
                use_rna_msa=True,
                allow_missing_protein_msa=bool(
                    getattr(self.configs, "allow_missing_protein_msa", False)
                ),
                # data.merge_single_protein_paired_msa (per checkpoint): as the eval loader's test sets
                merge_single_protein_paired_msa=merge_single_protein_paired_msa_enabled(
                    self.configs
                ),
            )
            if self.use_msa
            else {}
        )

        # --- Step 3: MSA dummy if needed ---
        if len(msa_features) == 0:
            features_dict = make_dummy_feature(
                features_dict=features_dict,
                dummy_feats=["msa"],
            )
        else:
            msa_features = dict_to_tensor(msa_features)
            features_dict.update(msa_features)

        # --- Step 4: Nucleo conditioning features ---
        conditioning = single_sample_dict.get("conditioning")

        if conditioning is not None:
            spec = ConditioningSpec.from_json(conditioning)
            if spec.unknown_keys:
                logger.warning(
                    f"[Nucleo Inference] conditioning keys that are not conditioning fields and are ignored: "
                    f"{sorted(spec.unknown_keys)}"
                )
            cond_features = build_conditioning(
                spec,
                QueryTokens.from_features(features_dict, atom_array),
                atom_array,
                max_atom_templates=int(getattr(self.configs, "max_atom_templates", 3) or 3),
                unmapped="warn",  # an input that reaches no token of the query is logged and left out
            )
            if cond_features:
                # Convert numpy arrays to tensors and merge
                cond_features = dict_to_tensor(cond_features)
                features_dict.update(cond_features)
                logger.info(
                    f"[Nucleo Inference] Added conditioning features: "
                    f"{list(cond_features.keys())}"
                )
        else:
            logger.info("[Nucleo Inference] No conditioning block — unconditioned mode")

        # --- Step 5: Data type transform ---
        feat = data_type_transform(feat_or_label_dict=features_dict)
        t2 = time.time()

        # --- Step 6: Build output data dict ---
        data = {}
        data["input_feature_dict"] = feat

        N_token = feat["token_index"].shape[0]
        N_atom = feat["atom_to_token_idx"].shape[0]
        N_msa = feat["msa"].shape[0]

        stats = {}
        for mol_type in ["ligand", "protein", "dna", "rna"]:
            mol_type_mask = feat[f"is_{mol_type}"].bool()
            stats[f"{mol_type}/atom"] = int(mol_type_mask.sum(dim=-1).item())
            stats[f"{mol_type}/token"] = len(
                torch.unique(feat["atom_to_token_idx"][mol_type_mask])
            )

        N_asym = len(torch.unique(data["input_feature_dict"]["asym_id"]))
        data.update(
            {
                "N_asym": torch.tensor([N_asym]),
                "N_token": torch.tensor([N_token]),
                "N_atom": torch.tensor([N_atom]),
                "N_msa": torch.tensor([N_msa]),
            }
        )

        def formatted_key(key):
            type_, unit = key.split("/")
            if type_ == "protein":
                type_ = "prot"
            elif type_ == "ligand":
                type_ = "lig"
            return f"N_{type_}_{unit}"

        data.update(
            {
                formatted_key(k): torch.tensor([stats[k]])
                for k in [
                    "protein/atom",
                    "ligand/atom",
                    "dna/atom",
                    "rna/atom",
                    "protein/token",
                    "ligand/token",
                    "dna/token",
                    "rna/token",
                ]
            }
        )
        data.update({"entity_poly_type": entity_poly_type})

        t3 = time.time()
        time_tracker = {
            "crop": t1 - t0,
            "featurizer": t2 - t1,
            "added_feature": t3 - t2,
        }

        return data, atom_array, time_tracker

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], AtomArray, str]:
        try:
            single_sample_dict = self.inputs[index]
            sample_name = single_sample_dict["name"]
            logger.info(f"Featurizing {sample_name}...")

            data, atom_array, _ = self.process_one(
                single_sample_dict=single_sample_dict
            )
            error_message = ""
        except Exception as e:
            data, atom_array = {}, None
            error_message = f"{e}:\n{traceback.format_exc()}"
        data["sample_name"] = single_sample_dict["name"]
        data["sample_index"] = index
        return data, atom_array, error_message
