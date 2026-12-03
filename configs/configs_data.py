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

# pylint: disable=C0114,C0301
import os
import sys
from copy import deepcopy

from nucleo.config.extend_types import GlobalConfigValue, ListValue

default_test_configs = {
    "cropping_configs": {
        "method_weights": [
            0.0,  # ContiguousCropping
            0.0,  # SpatialCropping
            1.0,  # SpatialInterfaceCropping
        ],
        "crop_size": -1,
    },
    "lig_atom_rename": GlobalConfigValue("test_lig_atom_rename"),
    "shuffle_mols": GlobalConfigValue("test_shuffle_mols"),
    "shuffle_sym_ids": GlobalConfigValue("test_shuffle_sym_ids"),
}

default_weighted_pdb_configs = {
    "cropping_configs": {
        "method_weights": ListValue([0.2, 0.4, 0.4]),
        "crop_size": GlobalConfigValue("train_crop_size"),
    },
    "limits": -1,
    "lig_atom_rename": GlobalConfigValue("train_lig_atom_rename"),
    "shuffle_mols": GlobalConfigValue("train_shuffle_mols"),
    "shuffle_sym_ids": GlobalConfigValue("train_shuffle_sym_ids"),
}

# Data root: every cell reads $NUCLEO_DATA_ROOT/<cell>/ (docs/datasets.md, section 1; docs/data.md lists the files).
DATA_ROOT_DIR = os.environ.get("NUCLEO_DATA_ROOT", "")
# Repo root, for the files that ship with the code (configs/resources/, benchmark/data/).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# A local PDB mmCIF mirror (optional): recorded as the PDB cells' mmcif_dir, which the loaders do not read.
PDB_MMCIF_DIR = os.environ.get("NUCLEO_PDB_MMCIF_DIR", "")

# CCD cache written by scripts/gen_ccd_cache.py (the file without a date in its name first).
CCD_COMPONENTS_FILE_PATH = os.path.join(DATA_ROOT_DIR, "ccd_cache/components.cif")
CCD_COMPONENTS_RDKIT_MOL_FILE_PATH = os.path.join(DATA_ROOT_DIR, "ccd_cache/components.cif.rdkit_mol.pkl")
PDB_CLUSTER_FILE_PATH = os.path.join(DATA_ROOT_DIR, "ccd_cache/clusters-by-entity-40.txt")

if (not os.path.exists(CCD_COMPONENTS_FILE_PATH)) or (not os.path.exists(CCD_COMPONENTS_RDKIT_MOL_FILE_PATH)):
    CCD_COMPONENTS_FILE_PATH = os.path.join(DATA_ROOT_DIR, "ccd_cache/components.v20240608.cif")
    CCD_COMPONENTS_RDKIT_MOL_FILE_PATH = os.path.join(DATA_ROOT_DIR, "ccd_cache/components.v20240608.cif.rdkit_mol.pkl")


# Fallback for inference without a data root (e.g. runner/predict_rna.py or tutorial/launchers/eval_checkpoint.sh run
# from a fresh checkout): look for the CCD cache under release_data/ccd_cache in the code directory.
if (
    (not os.path.exists(CCD_COMPONENTS_FILE_PATH))
    or (not os.path.exists(CCD_COMPONENTS_RDKIT_MOL_FILE_PATH))
    or (not os.path.exists(PDB_CLUSTER_FILE_PATH))
):
    print("Try to find the ccd cache data in the code directory for inference.", file=sys.stderr)
    current_file_path = os.path.abspath(__file__)
    current_directory = os.path.dirname(current_file_path)
    code_directory = os.path.dirname(current_directory)

    data_cache_dir = os.path.join(code_directory, "release_data/ccd_cache")
    CCD_COMPONENTS_FILE_PATH = os.path.join(data_cache_dir, "components.cif")
    CCD_COMPONENTS_RDKIT_MOL_FILE_PATH = os.path.join(data_cache_dir, "components.cif.rdkit_mol.pkl")
    PDB_CLUSTER_FILE_PATH = os.path.join(data_cache_dir, "clusters-by-entity-40.txt")
    if (not os.path.exists(CCD_COMPONENTS_FILE_PATH)) or (not os.path.exists(CCD_COMPONENTS_RDKIT_MOL_FILE_PATH)):
        CCD_COMPONENTS_FILE_PATH = os.path.join(data_cache_dir, "components.v20240608.cif")
        CCD_COMPONENTS_RDKIT_MOL_FILE_PATH = os.path.join(data_cache_dir, "components.v20240608.cif.rdkit_mol.pkl")

# CCD supplement built by scripts/gen_custom_ccd.py: wwPDB codes released after the main CCD plus SMILES-only custom
# ligands. nucleo/data/core/ccd.py reads it only when both files exist, and only for codes the main CCD lacks.
CCD_CUSTOM_COMPONENTS_FILE_PATH = os.path.join(DATA_ROOT_DIR, "ccd_cache/supplement_components_20261001.cif")
CCD_CUSTOM_COMPONENTS_RDKIT_MOL_FILE_PATH = os.path.join(
    DATA_ROOT_DIR, "ccd_cache/supplement_components_20261001.cif.rdkit_mol.pkl"
)

RESOURCES_DIR = os.path.join(REPO_ROOT, "configs/resources")
# The cell directories under the data root (docs/datasets.md, section 1).
TRAIN_PDB_DIR = os.path.join(DATA_ROOT_DIR, "train_pdb")
DISTILL_ZWD_DIR = os.path.join(DATA_ROOT_DIR, "distill_zwd")
DISTILL_RFAM_DIR = os.path.join(DATA_ROOT_DIR, "distill_rfam")
DISTILL_OPENKNOT_R9_DIR = os.path.join(DATA_ROOT_DIR, "distill_openknot_r9")
DISTILL_OPENKNOTBENCH_DIR = os.path.join(DATA_ROOT_DIR, "distill_openknotbench")
DISTILL_RIBONANZA2_DIR = os.path.join(DATA_ROOT_DIR, "distill_ribonanza2")
# The internal part of the evaluation set: test_processed/, test_processed_indices.csv, RNA_MSA/,
# RNA_MSA_seq_to_pdb_idx.json, templates_mmseqs/ (its mmcif_dir, cif/, is recorded only; the loaders do not read it).
EVAL_INTERNAL_DIR = os.path.join(DATA_ROOT_DIR, "eval_internal")
# The external part: the same layout plus protein_MSA/ and protein_seq_to_dir.json.
EVAL_EXTERNAL_DIR = os.path.join(DATA_ROOT_DIR, "eval_external")
# Validation sets of the defaults: eval_external, and eval_internal where its data are present (its inputs are not
# released; docs/data.md).
DEFAULT_TEST_SETS = (
    ["eval_internal"] if os.path.isfile(os.path.join(EVAL_INTERNAL_DIR, "test_processed_indices.csv")) else []
) + ["eval_external"]
# Template settings of the eval cells, also applied on the prediction path by conditioning.template_gate "eval"
# (TemplateGate.from_settings in nucleo/data/conditioning/template_csv.py): MMseqs templates under the training gate
# (local identity >= 0.9 and n_aligned >= min(25, ceil(0.8 L))), one slot per coordinate-identical copy of a template
# entry (GT-free dup_of columns), and the homolog fallback (a chain > 150 nt with no gate-passing slot of
# qcov >= 0.3 is fed homologs of local identity 0.7-0.9, the aligned rule, qcov >= 0.3, before its gate-passing slots).
EVAL_TEMPLATE_GATE = {
    "template_gate_feature": "local_identity",
    "template_min_similarity": 0.9,
    "template_min_aligned": 25,
    "template_min_aligned_frac": 0.8,
    "template_dedup_identical": True,
    "template_homolog_fallback": {
        "enabled": True,
        "min_query_len": 150,
        "min_local_identity": 0.7,
        "min_coverage": 0.3,
    },
}


def _rna_pdb_train_cell():
    """The train_pdb entry: RNA-containing PDB entries released by 2025-06-30 (docs/datasets.md, section 2)."""
    d, msa = TRAIN_PDB_DIR, os.path.join(TRAIN_PDB_DIR, "msa")
    return {
        "base_info": {
            "mmcif_dir": PDB_MMCIF_DIR + "/",
            "bioassembly_dict_dir": os.path.join(d, "train_processed/"),
            "indices_fpath": os.path.join(d, "train_processed_indices.csv"),
            "pdb_list": os.path.join(d, "train_pdb_ids.txt"),
            # MMseqs templates with the agreement columns the training floor and the homolog fallback read
            "templates_dir_mmseqs": os.path.join(d, "templates_mmseqs"),
            "pdb_method_tsv": os.path.join(d, "pdb_method.tsv"),
            # whitelisted ions (sandwiched between RNA); its .manifest.tsv (the sha256 of every pkl) must sit beside it
            "ion_whitelist_tsv": os.path.join(d, "ion_whitelist.tsv"),
            # DSSR base pairs per entry, read only by the "ss" contact regime (data.template.contact_regimes.ss > 0)
            "contact_ss_dir": os.path.join(d, "ss_dssr"),
            # Per-chain chemical-mapping annotations (nucleo/data/chemmap_store.py), keyed (PDB, pkl chain_id) under
            # items/<chemmap_store_cell>; "" = none.
            "chemmap_store_cell": "core",
            "chemmap_store": os.path.join(d, "chemmap_store.h5"),
            "random_sample_if_failed": True,
            "max_n_token": GlobalConfigValue("train_max_n_token"),
            "reassign_continuous_chain_ids": True,
            "allowed_mol_types": ListValue(["rna", "dna", "protein", "ligand"]),
            # Pool: RNA-anchored units only (required: the chain cap adds ion rows), no aid / excluded-ligand anchors.
            "require_rna_anchor": True,
            "drop_aid_ligand_anchors": True,
            # A dna_rna_hybrid chain anchors only with >= 50% ribonucleotides. Crops of a unit with a non-RNA chain
            # centre on its RNA side (interface: near the partner; spatial: any RNA token, redrawn while the crop lacks
            # the partner), and a contiguous crop without the anchor RNA is redrawn, so every crop holds the anchor RNA.
            "hybrid_anchor_min_ribo_frac": 0.5,
            "rna_anchored_crop": True,
            # Draw weights: one weight per PDB entry that fits a crop; larger entries capped at k = 1.5.
            "collapse_small_pdb_units": True,
            "large_pdb_unit_cap": 1.5,
            # Label quality: NMR x0.33, cryo-EM at >= 8 A x0.5 (method from pdb_method_tsv).
            "method_weights": {"NMR": 0.33},
            "em_resolution_threshold": 8.0,
            "em_low_res_weight": 0.5,
            # MMseqs templates: identity gate (local identity >= 0.9 AND n_aligned >= min(25, ceil(0.8 L))),
            # agreement floor against the entry's own structure and identical-copy dedup (training only), then a
            # pool of 10.
            "template_gate_feature": "local_identity",
            "template_min_similarity": 0.9,
            "template_min_aligned": 25,
            "template_min_aligned_frac": 0.8,
            "template_gt_floor": {
                "lddt30_min": 0.6,
                "tm_min": 0.5,
                "rmsd_max": 5.0,
                "rescue_tm_min": 0.8,
                "rescue_n_common_min": 100,
            },
            "template_dedup_identical": True,
            "template_pool_size": 10,
            # Homolog fallback: a chain > 150 nt with no gate-passing slot of qcov >= 0.3 also admits homologs (local
            # identity 0.7-0.9, the aligned rule above, qcov >= 0.3) after its gate-passing slots; floor, dedup and
            # the pool act on them as above. The floor needs the homologs' agreement columns, which templates_mmseqs
            # carries.
            "template_homolog_fallback": {
                "enabled": True,
                "min_query_len": 150,
                "min_local_identity": 0.7,
                "min_coverage": 0.3,
            },
            # protein MSA depth cap when the crop holds RNA
            "prot_msa_depth_cap_with_rna": 512,
            # training-input strip of ions / crystallization aids, whitelisted ions kept at p = 0.5
            "strip_ligand_codes_tsv": os.path.join(RESOURCES_DIR, "ligand_strip_codes.tsv"),
            "whitelist_keep_prob": 0.5,
            # PDB ids dropped from the pool; CLI: a comma list of ids and / or id-file paths.
            "exclude_pdb_ids": ListValue([], dtype=str),
            # Keep only rows whose resolution lies in [min, max] (the indices CSV column is the pkl value the
            # confidence-loss gate reads); max 0 = off. The confidence stage sets loss.resolution's 0.1 / 4.0, so
            # every draw carries a confidence loss.
            "resolution_filter": {"min": 0.0, "max": 0.0},
        },
        "cluster_based_sample_reweighting": {
            "enable": True,
            "cluster_csv_fpath": os.path.join(d, "cluster_mmseqs.csv"),
            "pdb_id_col": "pdb_id",
            "chain_id_col": "chain_id",
            "threshold": "mmseqs_0.900",
            "sqrt_cluster_size": True,
            "seq_fallback": True,
            "beta_interface": 1.0,
            "beta_chain": 1.0,
        },
        "cropping_configs": {
            "method_weights": ListValue([0.2, 0.4, 0.4]),
            "crop_size": GlobalConfigValue("train_crop_size"),
        },
        "msa": {
            "rna": {
                "seq_to_pdb_idx_path": os.path.join(msa, "RNA_MSA_seq_to_pdb_idx.json"),
                "rna_msa_dir": os.path.join(msa, "RNA_MSA"),
            },
            "prot": {
                "pairing_db": "pairing",
                "non_pairing_db": "non_pairing",
                "pdb_mmseqs_dir": os.path.join(msa, "protein_MSA"),
                "seq_to_pdb_idx_path": os.path.join(msa, "protein_seq_to_dir.json"),
                "indexing_method": "sequence",
            },
        },
        **{k: v for k, v in deepcopy(default_weighted_pdb_configs).items() if k not in ["cropping_configs"]},
    }


# The training and validation cells, their files and how each set was built: docs/datasets.md.
data_configs = {
    "num_dl_workers": 16,
    "epoch_size": 10000,
    "train_ref_pos_augment": True,
    "test_ref_pos_augment": True,
    # The training mixture (docs/training.md, section 4): PDB entries and the five distillation sets.
    "train_sets": ListValue(
        [
            "train_pdb",
            "distill_zwd",
            "distill_rfam",
            "distill_openknot_r9",
            "distill_openknotbench",
            "distill_ribonanza2",
        ]
    ),
    "train_sampler": {
        # Sampling weights mapped 1:1 to train_sets (same order, same length).
        "train_sample_weights": ListValue([70.0, 8.0, 9.0, 8.0, 5.0, 20.0]),
    },
    # The validation sets: the two parts of the evaluation set (eval_internal only where its data are present).
    "test_sets": ListValue(DEFAULT_TEST_SETS),
    # Global override for every dataset's base_info.allowed_mol_types; empty = no override. ["rna"] strips the non-RNA
    # chains of every train and test set (RNA-only training or eval) without a flag per test set.
    "global_allowed_mol_types": ListValue([], dtype=str),
    # Inference only: every protein / RNA / DNA chain its own entity (sym_id 0), identical copies included; a JSON entry
    # of count N then featurizes exactly as N listed entries (nucleo/data/inference/entity_split.py). Read by
    # NucleoInferenceDataset.process_one (predict_rna / fleet_predict) and by runner/inference_rna.py on each eval batch;
    # training and its pkls keep one entity per identical set whatever this says. A per-checkpoint setting: true for
    # Nucleo post-CASP, false in the configs of the CASP fleet members and the specialists (docs/checkpoints.md).
    "split_identical_entities": True,
    # Inference only: with one unique protein sequence in an input (no species pairing applies), that protein's paired MSA
    # (pairing.a3m) is appended to its unpaired MSA, deduplicated, instead of being dropped
    # (nucleo/data/msa/msa_featurizer.FeatureAssemblyLine). Read by the eval loader's test sets (get_msa_featurizer,
    # stage != train) and by NucleoInferenceDataset.process_one (predict_rna / fleet_predict); training never merges. A
    # per-checkpoint setting like split_identical_entities: true for Nucleo post-CASP, false for the older checkpoints.
    "merge_single_protein_paired_msa": True,
    # Train / test overlap check at dataloader build (dataloader_rna.check_train_test_overlap): every test target whose
    # PDB id or RNA chain sequence (identical, or contained, >= 20 nt) appears in a training cell with an indices table is
    # logged and written to <run_dir>/overlap_check.tsv. "warn" | "error" | "off". overlap_check_allow: test targets
    # whose overlap a run accepts (they are listed but never raise).
    "overlap_check": "warn",
    "overlap_check_allow": ListValue([], dtype=str),
    # Per-category eval panels pooled across test sets (categories by origin: natural, selected, designed). Logged as
    # {name}_{natural|selected|designed}/..., only when every one of test_sets is evaluated (runner/train_rna.py).
    "category_combined": {
        "name": "eval_combined",
        "test_sets": ListValue(["eval_internal", "eval_external"], dtype=str),
        "category_map": os.path.join(REPO_ROOT, "benchmark/data/target_rna_type.tsv"),
        "category_column": "origin",
    },
    # Distillation cells: predicted structures as labels (docs/datasets.md, section 3). Each reads a manifest TSV (one
    # model per item, B-factor = pLDDT; atoms under distillation_plddt_threshold are masked from the loss) and the
    # set's own chemical-mapping store; no confidence losses (nucleo/data/dataloader_rna.py, _distill_name).
    # OpenKnot Round 9 designs (240 nt), gated on the measured 2A3 reactivity; weights 1 / |MMseqs 80% cluster|.
    "distill_openknot_r9": {
        "base_info": {
            "manifest_tsv_fpath": os.path.join(DISTILL_OPENKNOT_R9_DIR, "manifest.tsv"),
            "max_n_token": 240,
            "chemmap_store": os.path.join(DISTILL_OPENKNOT_R9_DIR, "chemmap_store.h5"),
            "distillation_plddt_threshold": 50.0,
            "is_distillation": True,
        },
        "cluster_based_sample_reweighting": {
            "enable": True,
            "column_name": "seq_cluster_id",
            "sqrt_cluster_size": False,
        },
        "cropping_configs": {
            "crop_size": GlobalConfigValue("train_crop_size"),
        },
        **{k: v for k, v in deepcopy(default_weighted_pdb_configs).items() if k not in ["cropping_configs"]},
    },
    # ZWD natural families and comparative intron structures; draws carry the family alignment as MSA; the cluster is
    # the family, at 1 / sqrt(size).
    "distill_zwd": {
        "base_info": {
            "manifest_tsv_fpath": os.path.join(DISTILL_ZWD_DIR, "manifest.tsv"),
            "max_n_token": 1024,
            # a dir of {seq_id}.MSA.fasta (the family alignment, query-anchored) turns MSAs on for this cell, with
            # data.msa.explicit_dropout per draw; "" = MSA-free
            "rna_msa_dir": os.path.join(DISTILL_ZWD_DIR, "msa"),
            "chemmap_store": os.path.join(DISTILL_ZWD_DIR, "chemmap_store.h5"),
            "distillation_plddt_threshold": 50.0,
            "is_distillation": True,
        },
        "cluster_based_sample_reweighting": {
            "enable": True,
            "column_name": "seq_cluster_id",
            "sqrt_cluster_size": True,
        },
        "cropping_configs": {
            "crop_size": GlobalConfigValue("train_crop_size"),
        },
        **{k: v for k, v in deepcopy(default_weighted_pdb_configs).items() if k not in ["cropping_configs"]},
    },
    # OpenKnotBench Rounds 1-4 designs (240 nt), gated on the measured 2A3 reactivity; weights 1 / |MMseqs 80% cluster|.
    "distill_openknotbench": {
        "base_info": {
            "manifest_tsv_fpath": os.path.join(DISTILL_OPENKNOTBENCH_DIR, "manifest.tsv"),
            "max_n_token": 240,
            "chemmap_store": os.path.join(DISTILL_OPENKNOTBENCH_DIR, "chemmap_store.h5"),
            "distillation_plddt_threshold": 50.0,
            "is_distillation": True,
        },
        "cluster_based_sample_reweighting": {
            "enable": True,
            "column_name": "seq_cluster_id",
            "sqrt_cluster_size": False,
        },
        "cropping_configs": {
            "crop_size": GlobalConfigValue("train_crop_size"),
        },
        **{k: v for k, v in deepcopy(default_weighted_pdb_configs).items() if k not in ["cropping_configs"]},
    },
    # Rfam families (seed alignments), MSA-free in training; the cluster is the family, at 1 / sqrt(size).
    "distill_rfam": {
        "base_info": {
            "manifest_tsv_fpath": os.path.join(DISTILL_RFAM_DIR, "manifest.tsv"),
            "max_n_token": 240,
            "rna_msa_dir": "",
            "chemmap_store": os.path.join(DISTILL_RFAM_DIR, "chemmap_store.h5"),
            "distillation_plddt_threshold": 50.0,
            "is_distillation": True,
        },
        "cluster_based_sample_reweighting": {
            "enable": True,
            "column_name": "seq_cluster_id",
            "sqrt_cluster_size": True,
        },
        "cropping_configs": {
            "crop_size": GlobalConfigValue("train_crop_size"),
        },
        **{k: v for k, v in deepcopy(default_weighted_pdb_configs).items() if k not in ["cropping_configs"]},
    },
    # Ribonanza-2 sequences (20-130 nt), read from a packed HDF5 store (nucleo/data/atlas_packed.py) with each label's
    # draw weight built in (source groups at sqrt(K) under a 15% family cap, tRNA / rRNA at 2% of draws, a per-cluster
    # ceiling), so cluster reweighting is off. With the packed store the loader reads the 1D chemistry from the store
    # and checks only the chemmap file's name: keep it.
    "distill_ribonanza2": {
        "base_info": {
            "manifest_tsv_fpath": os.path.join(DISTILL_RIBONANZA2_DIR, "train_manifest.tsv"),
            "packed_store": os.path.join(DISTILL_RIBONANZA2_DIR, "train_store.h5"),
            "max_n_token": 240,
            "rna_msa_dir": os.path.join(DISTILL_RIBONANZA2_DIR, "msa"),
            "chemmap_store": os.path.join(DISTILL_RIBONANZA2_DIR, "chemmap_store_ribo2_v20261108.h5"),
            # A designed label is drawn only when its chemistry beats the all-unpaired baseline in both probes
            # (atlas_packed.apply_draw_knobs; the family and tRNA / rRNA caps are re-enforced afterwards).
            "designed_chem_lift": "both",
            "distillation_plddt_threshold": 50.0,
            "is_distillation": True,
        },
        "cluster_based_sample_reweighting": {
            "enable": False,
            "column_name": "seq_cluster_id",
            "sqrt_cluster_size": False,
        },
        "cropping_configs": {
            "crop_size": GlobalConfigValue("train_crop_size"),
        },
        **{k: v for k, v in deepcopy(default_weighted_pdb_configs).items() if k not in ["cropping_configs"]},
    },
    # Inference-time training on one motif example (docs/training.md, section 10): set
    # --data.itt_motif.base_info.{sequences,coords}_csv_fpath.
    "itt_motif": {
        "base_info": {
            "sequences_csv_fpath": "",
            "coords_csv_fpath": "",
            "max_n_token": -1,
            # Optional explicit conditioning during ITT, in the JSON shape runner/predict_rna.py accepts; "" = off. ITT
            # applies contact_pairs, custom_distogram_npz, template_cif with template_chain_mapping /
            # template_residue_offset / template_residue_map / template_unified_slot / template_slot_groups, and
            # atom_template_cif with atom_template_mappings; it refuses any other key. itt_motif has no template
            # featurizer, so this is the only way conditioning reaches ITT; prediction and ITT build the features with
            # the same code (nucleo/data/conditioning/build.py).
            "conditioning_json_fpath": "",
        },
        "cropping_configs": {"crop_size": -1},
        **{k: v for k, v in deepcopy(default_weighted_pdb_configs).items() if k not in ["cropping_configs"]},
    },
    # RNA-containing PDB entries (docs/datasets.md, section 2).
    "train_pdb": _rna_pdb_train_cell(),
    #
    "msa": {
        "enable": True,
        "enable_rna_msa": True,
        "prot": {
            "pairing_db": "uniref100",
            "non_pairing_db": "mmseqs_other",
            "pdb_mmseqs_dir": os.path.join(DATA_ROOT_DIR, "mmcif_msa"),
            "seq_to_pdb_idx_path": os.path.join(DATA_ROOT_DIR, "seq_to_pdb_index.json"),
            "indexing_method": "sequence",
        },
        "rna": {
            # train_pdb's store. Every cell names its own store or none; only a cell with no msa.rna block that goes
            # through get_msa_featurizer falls back here.
            "seq_to_pdb_idx_path": os.path.join(TRAIN_PDB_DIR, "msa/RNA_MSA_seq_to_pdb_idx.json"),
            "rna_msa_dir": os.path.join(TRAIN_PDB_DIR, "msa/RNA_MSA"),
            "indexing_method": "sequence",
        },
        "strategy": "random",
        "min_size": {
            "train": 1,
            "test": 1,
        },
        "max_size": {
            "train": 16384,
            "test": 16384,
        },
        "sample_cutoff": {
            "train": 16384,
            "test": 16384,
        },
        # Per-sample probability of dropping all homologs (training only): keeps the query row (depth-1 MSA) and
        # rebuilds profile / deletion_mean to match, so the model learns the depth-1 inference regime.
        "explicit_dropout": 0.25,
    },
    "template": {  # Whether to use RNA templates
        "enable_3D": True,
        "enable_2D": True,
        "enable_1D": True,
        # Max templates after featurization (used by RnaTemplateEmbedder; each = 1 pairformer pass)
        "max_template_features": 4,
        "residue_dropout_3D": 0.15,  # Per-residue coordinate dropout rate for 3D templates (training only)
        "explicit_dropout_3D": 0.5,  # Per-sample probability of dropping all 3D templates (training only), for template-free inference
        # Template-quality gate of the per-chain template CSVs: drop any slot whose score (the
        # {template_gate_feature}_{k} column) is below this threshold; 0.0 = off. A cell's
        # base_info.template_min_similarity overrides it (the PDB and eval cells gate on local identity).
        "template_min_similarity": 0.0,
        # Which per-slot score the gate thresholds on: "similarity" (JohnTBM CSVs) or "local_identity" (MMseqs CSVs).
        # Requires the per-chain CSV to carry the corresponding {feature}_k columns.
        "template_gate_feature": "similarity",
        # Ground-truth template leaking: replace loaded templates with augmented GT coords
        "leak_gt_probability": 0.05,  # Per-sample probability of leaking GT as template (0 = disabled)
        "leak_gt_noise_std": 0.5,  # Gaussian noise std (Angstroms) added to leaked GT coords
        "leak_gt_dropout": 0.15,  # Fraction of residue positions to drop from leaked GT template
        #
        # Ground-truth contact map leaking: provide binary contact map derived from GT coords
        "enable_contact": True,  # Whether to process contact map in RnaTemplateEmbedder
        "leak_contact_probability": 0.1,  # Per-sample probability of providing GT contact map (0 = disabled)
        # Training: share of in-contact and far-apart entries hidden (dense regime: as unknown; without regimes: as 0)
        "contact_dropout": 0.5,
        "contact_nuc_threshold": 12.0,  # Distance threshold (Å) for nuc-nuc contacts
        "contact_ligand_threshold": 10.0,  # Distance threshold (Å) for nuc-ligand contacts
        "contact_protein_threshold": 12.0,  # Distance threshold (Å) for protein-protein and nuc-protein contacts
        "contact_intraligand_threshold": 4.0,  # Distance threshold (Å) for intra-ligand atom-atom contacts (tight, captures internal geometry)
        # Distance (Å) above which a pair is encoded as -1 (not in contact). Pairs in (contact_threshold,
        # no_interaction_threshold] stay 0 (ambiguous). One value for all pair types.
        "contact_no_interaction_threshold": 60.0,
        # Training contact regimes (per-sample choice by weight; all 0 = the whole map, dropped entries kept as a
        # defined 0, the map of checkpoints trained without regimes). With any weight > 0 every regime marks what it does not show as unknown (mask 0), as
        # contacts arrive at inference: dense (full map, contact_dropout -> unknown), sparse (k true contacts, k
        # log-uniform, + far pairs half the time), region (pairs touching a ligand / a chain-pair interface / a
        # window), ss (DSSR canonical pairs from base_info.contact_ss_dir; falls back to sparse). Training sets only.
        "contact_regimes": {"dense": 0.25, "sparse": 0.35, "region": 0.2, "ss": 0.2},
        #
        # Leaked atom-level 3D template (training): exact atom coordinates of sub-structures as an input.
        "leak_atom_template_probability": 0.0,  # per-sample probability of an atom template; above 0 switches it on
        "atom_template_noise_std": 0.0,  # Gaussian noise std (Å) on revealed atom coords (0.0 = exact coordinates)
        "atom_template_pocket_threshold": 6.0,  # Distance threshold (Å) for binding pocket selection (atom-level)
        "atom_template_interface_threshold": 6.0,  # Distance threshold (Å) for interface selection (atom-level)
        "atom_template_inject_mode": "input",  # "input", or "both" for the atom template and contacts specialist (docs/checkpoints.md)
        # Multi-slot atom template: the featurizer emits (T, N_atom, 3) / (T, N_atom) tensors and an
        # `n_atom_templates` scalar.
        "max_atom_templates": GlobalConfigValue("max_atom_templates"),  # T (set in model_configs.max_atom_templates)
        # Per-slot atom budget for non-ligand slots; size sampled Uniform(min_slot_atoms, max_slot_atoms).
        "atom_template_min_slot_atoms": 30,
        "atom_template_max_slot_atoms": 300,  # Per-slot cap for non-ligand atoms.
    },
    "chemical_mapping": {  # Whether to use RNA chemical mapping
        "enable_2D": True,
        "enable_1D": True,
    },
    "ccd_components_file": CCD_COMPONENTS_FILE_PATH,
    "ccd_components_rdkit_mol_file": CCD_COMPONENTS_RDKIT_MOL_FILE_PATH,
    "ccd_custom_components_file": CCD_CUSTOM_COMPONENTS_FILE_PATH,
    "ccd_custom_components_rdkit_mol_file": CCD_CUSTOM_COMPONENTS_RDKIT_MOL_FILE_PATH,
    "pdb_cluster_file": PDB_CLUSTER_FILE_PATH,
}


# ---------------------------------------------------------------------------
# The eval cells: the two parts of the evaluation set (docs/datasets.md, section 4). tmscore_casp scores against the
# benchmark's references where it has the target, else the eval-written ground truth.
#   eval_internal = the 33 internal targets (EVAL_INTERNAL_DIR, members in configs/resources/eval_internal_ids.txt).
#   eval_external = the 27 PDB entries (EVAL_EXTERNAL_DIR, members in configs/resources/eval_external_ids.txt); the four
#                   entries deposited as two crystal copies of one RNA (9M6C, 9M6D, 9G4Q, 9HRD) are their one-chain
#                   variants <id>mono (RNA chain A + its ligands).
# eval_strip_ion_codes_tsv: every strip code of the training strip list (single-atom ions, crystallization aids such as
# PO4 / SO4 / GOL, additives) is dropped from every eval cell's input and ground truth, as training strips them and real
# inputs lack them; biological ligands stay.
# ---------------------------------------------------------------------------
data_configs["eval_internal"] = {
    "base_info": {
        "mmcif_dir": os.path.join(EVAL_INTERNAL_DIR, "cif/"),
        "bioassembly_dict_dir": os.path.join(EVAL_INTERNAL_DIR, "test_processed/"),
        "indices_fpath": os.path.join(EVAL_INTERNAL_DIR, "test_processed_indices.csv"),
        "pdb_list": os.path.join(REPO_ROOT, "configs/resources/eval_internal_ids.txt"),
        "max_n_token": GlobalConfigValue("test_max_n_token"),
        "sort_by_n_token": False,
        "group_by_pdb_id": True,
        "find_eval_chain_interface": True,
        "reassign_continuous_chain_ids": True,
        "templates_dir_mmseqs": os.path.join(EVAL_INTERNAL_DIR, "templates_mmseqs"),
        **deepcopy(EVAL_TEMPLATE_GATE),
        # Targets dropped per run (CLI: a comma list, case-insensitive).
        "exclude_pdb_ids": ListValue([], dtype=str),
        "allowed_mol_types": ListValue(["rna", "dna", "protein", "ligand"]),
        "category_map": os.path.join(REPO_ROOT, "benchmark/data/target_rna_type.tsv"),
        "category_column": "origin",
        "eval_strip_ion_codes_tsv": os.path.join(RESOURCES_DIR, "ligand_strip_codes.tsv"),
    },
    "msa": {
        "rna": {
            "seq_to_pdb_idx_path": os.path.join(EVAL_INTERNAL_DIR, "RNA_MSA_seq_to_pdb_idx.json"),
            "rna_msa_dir": os.path.join(EVAL_INTERNAL_DIR, "RNA_MSA"),
        },
    },
    **deepcopy(default_test_configs),
}
data_configs["eval_external"] = {
    "base_info": {
        "mmcif_dir": PDB_MMCIF_DIR + "/",
        "bioassembly_dict_dir": os.path.join(EVAL_EXTERNAL_DIR, "test_processed/"),
        "indices_fpath": os.path.join(EVAL_EXTERNAL_DIR, "test_processed_indices.csv"),
        "pdb_list": os.path.join(REPO_ROOT, "configs/resources/eval_external_ids.txt"),
        "max_n_token": GlobalConfigValue("test_max_n_token"),
        "sort_by_n_token": False,
        "group_by_pdb_id": True,
        "find_eval_chain_interface": True,
        "reassign_continuous_chain_ids": True,
        # EVAL_TEMPLATE_GATE without the dedup (these CSVs carry no dup_of columns). A template source whose gate is
        # not local identity (agentic, john_tbm) must set template_homolog_fallback.enabled false.
        "templates_dir_mmseqs": os.path.join(EVAL_EXTERNAL_DIR, "templates_mmseqs"),
        **{k: deepcopy(v) for k, v in EVAL_TEMPLATE_GATE.items() if k != "template_dedup_identical"},
        # Targets dropped per run (CLI: a comma list, case-insensitive).
        "exclude_pdb_ids": ListValue([], dtype=str),
        "allowed_mol_types": ListValue(["rna", "dna", "protein", "ligand"]),
        "eval_strip_ion_codes_tsv": os.path.join(RESOURCES_DIR, "ligand_strip_codes.tsv"),
    },
    "msa": {
        "rna": {
            "seq_to_pdb_idx_path": os.path.join(EVAL_EXTERNAL_DIR, "RNA_MSA_seq_to_pdb_idx.json"),
            "rna_msa_dir": os.path.join(EVAL_EXTERNAL_DIR, "RNA_MSA"),
        },
        "prot": {
            "pairing_db": "pairing",
            "non_pairing_db": "non_pairing",
            "pdb_mmseqs_dir": os.path.join(EVAL_EXTERNAL_DIR, "protein_MSA"),
            "seq_to_pdb_idx_path": os.path.join(EVAL_EXTERNAL_DIR, "protein_seq_to_dir.json"),
            "indexing_method": "sequence",
        },
    },
    **deepcopy(default_test_configs),
}
