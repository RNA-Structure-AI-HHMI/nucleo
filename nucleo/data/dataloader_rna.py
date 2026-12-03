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

"""Training and evaluation loaders: the training mixture, the evaluation sets and their template featurizers.

get_dataloaders builds one weighted training loader over the configured training sets (PDB entries, the
distillation sets, the inference-time training example) and one loader per evaluation set. The PDB adapter fills
chemical-mapping profiles from a per-chain store and mirrors them into the input features.
"""

import warnings
import pandas as pd
import numpy as np
from collections import defaultdict, Counter
import os
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import ConcatDataset, Dataset, DataLoader, DistributedSampler
from Bio import BiopythonWarning
from Bio.PDB.PDBExceptions import PDBConstructionWarning

warnings.simplefilter("ignore", BiopythonWarning)
warnings.simplefilter("ignore", PDBConstructionWarning)

from ml_collections.config_dict import ConfigDict
from nucleo.data.pipeline.dataloader import (
    DistributedDataLoader,
    DistributedWeightedSampler,
    WeightedSampler,
    IterDataLoader,
    MULTINOMIAL_MAX_CATEGORIES,
)
from nucleo.data.pipeline.dataset import (
    BaseSingleDataset,
    WeightedMultiDataset,
    get_msa_featurizer,
)
from nucleo.data.dataset_rna import RNADataset
from nucleo.data.per_chain_template_featurizer import (
    build_template_featurizer,
)
from nucleo.utils.distributed import DIST_WRAPPER
from nucleo.utils.logger import get_logger
from nucleo.utils.torch_utils import collate_fn_first

logger = get_logger(__name__)


class BaseSingleDatasetTrainAdapter(Dataset):
    """
    Wraps a BaseSingleDataset so its output can be consumed by train_rna.py.

    BaseSingleDataset returns:
        {"input_feature_dict": ..., "label_dict": {...}, "label_full_dict": {...}, "basic": {...}}

    RNADataset returns a flat dict:
        {"input_feature_dict": ..., "coordinate": ..., "coordinate_mask": ..., "N_asym": ..., ...}

    This adapter keeps label_dict and label_full_dict as nested dicts (matching
    the original Protenix train.py format), and only flattens basic info.
    Chemical mapping zero profiles are added to label_dict directly.
    """

    def __init__(
        self,
        base_dataset: BaseSingleDataset,
        enable_chemical_mapping_1D: bool = False,
        enable_chemical_mapping_2D: bool = False,
        c_out_1D: int = 10,
        c_out_2D: int = 7,
        chemmap_store: Optional[str] = None,
        chemmap_store_cell: Optional[str] = None,
    ):
        self.base_dataset = base_dataset
        self.name = base_dataset.name
        self.indices_list = base_dataset.indices_list
        self.enable_chemical_mapping_1D = enable_chemical_mapping_1D
        self.enable_chemical_mapping_2D = enable_chemical_mapping_2D
        self.c_out_1D = c_out_1D
        self.c_out_2D = c_out_2D
        # Per-chain chemmap annotations, structure-support gated (nucleo/data/chemmap_store.py).
        self.chemmap_store = None
        if chemmap_store and (enable_chemical_mapping_1D or enable_chemical_mapping_2D):
            from nucleo.data.chemmap_store import ChemmapStore

            self.chemmap_store = ChemmapStore(chemmap_store, chemmap_store_cell)
            logger.info(
                f"[{self.name}] chemmap_store {chemmap_store} cell {chemmap_store_cell}: "
                f"{len(self.chemmap_store.items)} annotated chains"
            )

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        data = self.base_dataset[idx]

        out = {
            "input_feature_dict": data["input_feature_dict"],
            "label_dict": data["label_dict"],
            "label_full_dict": data["label_full_dict"],
        }

        # Flatten basic info to top-level (N_asym, N_token, N_atom, etc.)
        if "basic" in data:
            for k, v in data["basic"].items():
                out[k] = v

        # Forward structure data for saving in inference/eval mode
        if "cropped_atom_array" in data:
            out["cropped_atom_array"] = data["cropped_atom_array"]
        if "cropped_token_array" in data:
            out["cropped_token_array"] = data["cropped_token_array"]
        if "entity_poly_type" in data:
            out["entity_poly_type"] = data["entity_poly_type"]

        # Default zero-fill (mask=0 → no loss contribution).
        N_token = data["input_feature_dict"]["token_index"].shape[0]
        if self.enable_chemical_mapping_1D:
            out["label_dict"]["profile_1D"] = torch.zeros(
                N_token, self.c_out_1D, dtype=torch.float32
            )
            out["label_dict"]["profile_1D_mask"] = torch.zeros(
                N_token, self.c_out_1D, dtype=torch.long
            )
        if self.enable_chemical_mapping_2D:
            out["label_dict"]["profile_2D"] = torch.zeros(
                N_token, N_token, self.c_out_2D, dtype=torch.float32
            )
            out["label_dict"]["profile_2D_mask"] = torch.zeros(
                N_token, N_token, self.c_out_2D, dtype=torch.long
            )
            out["input_feature_dict"]["profile_2D"] = out["label_dict"]["profile_2D"]
            out["input_feature_dict"]["profile_2D_mask"] = out["label_dict"][
                "profile_2D_mask"
            ]

        if self.chemmap_store is not None:
            try:
                self._fill_chemmap_store(out, data)
            except Exception as e:
                logger.warning(
                    f"[{self.name}] chemmap_store fill failed ({e}); keeping zero-fill for "
                    f"pdb_id={data.get('basic', {}).get('pdb_id', '?')}"
                )

        # Mirror profile_1D into input_feature_dict (model consumes it as input), after the store fill.
        if self.enable_chemical_mapping_1D:
            out["input_feature_dict"]["profile_1D"] = out["label_dict"]["profile_1D"]
            out["input_feature_dict"]["profile_1D_mask"] = out["label_dict"][
                "profile_1D_mask"
            ]
        # Same mirror for 2D: the template module reads profile_2D from input_feature_dict (Supplementary Algorithm 2).
        if self.enable_chemical_mapping_2D:
            out["input_feature_dict"]["profile_2D"] = out["label_dict"]["profile_2D"]
            out["input_feature_dict"]["profile_2D_mask"] = out["label_dict"][
                "profile_2D_mask"
            ]

        return out

    _RESTYPE_LETTER = {21: "A", 22: "G", 23: "C", 24: "U"}

    def _fill_chemmap_store(self, out: dict, data: dict) -> None:
        """Fill profile_1D / profile_2D per RNA chain of the crop from the chemmap store, keyed (PDB, pkl chain_id).
        basic['chain_id'] lists the crop's chains in asym_id order; a token is filled only if its residue_index is
        annotated and its nucleotide equals the annotated one."""
        basic = data.get("basic", {})
        pdb_id, chain_ids = basic.get("pdb_id"), basic.get("chain_id")
        if pdb_id is None or chain_ids is None:
            return
        feat = data["input_feature_dict"]
        asym = (
            feat["asym_id"].cpu().numpy()
            if isinstance(feat["asym_id"], torch.Tensor)
            else np.asarray(feat["asym_id"])
        )
        resi = (
            feat["residue_index"].cpu().numpy()
            if isinstance(feat["residue_index"], torch.Tensor)
            else np.asarray(feat["residue_index"])
        )
        rt = feat["restype"]
        rt = (
            (rt.argmax(-1) if rt.ndim == 2 else rt).cpu().numpy()
            if isinstance(rt, torch.Tensor)
            else np.asarray(rt)
        )
        letters = np.array([self._RESTYPE_LETTER.get(int(x), "X") for x in rt])
        uniq = sorted(set(asym.tolist()))
        if len(uniq) != len(chain_ids):
            return
        lab = out["label_dict"]
        for a, cid in zip(uniq, chain_ids):
            toks = np.nonzero(asym == a)[0]
            r = self.chemmap_store.profiles(
                f"{str(pdb_id).upper()}|{cid}",
                resi[toks],
                letters=list(letters[toks]),
                c_out_1D=self.c_out_1D,
                c_out_2D=self.c_out_2D,
                want_2d=self.enable_chemical_mapping_2D,
            )
            if r is None:
                continue
            p1d, m1d, p2d, m2d, _ = r
            t = torch.from_numpy(toks)
            if self.enable_chemical_mapping_1D:
                lab["profile_1D"][t] = torch.from_numpy(p1d)
                lab["profile_1D_mask"][t] = torch.from_numpy(m1d).long()
            if self.enable_chemical_mapping_2D and p2d is not None:
                ii, jj = torch.meshgrid(t, t, indexing="ij")
                lab["profile_2D"][ii, jj] = torch.from_numpy(p2d.astype(np.float32))
                lab["profile_2D_mask"][ii, jj] = torch.from_numpy(m2d.astype(np.int64))


_STRIP_KEYS = ("strip_ligand_codes_tsv", "ion_whitelist_tsv", "whitelist_keep_prob")


def _make_test_dataloader(dataset, configs, seed):
    """Create a test DataLoader with DistributedSampler for a single dataset."""
    sampler = DistributedSampler(
        dataset=dataset,
        num_replicas=DIST_WRAPPER.world_size,
        rank=DIST_WRAPPER.rank,
        shuffle=False,
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=configs.data.num_dl_workers,
        sampler=sampler,
        collate_fn=collate_fn_first,
    )


def template_featurizer_kwargs(configs) -> dict:
    """Contact and atom-template featurizer settings from configs.data.template (training and eval featurizers)."""
    return {
        "contact_nuc_threshold": configs.data.template.get(
            "contact_nuc_threshold", 12.0
        ),
        "contact_ligand_threshold": configs.data.template.get(
            "contact_ligand_threshold", 10.0
        ),
        "contact_protein_threshold": configs.data.template.get(
            "contact_protein_threshold", 12.0
        ),
        "contact_intraligand_threshold": configs.data.template.get(
            "contact_intraligand_threshold", 4.0
        ),
        "contact_no_interaction_threshold": configs.data.template.get(
            "contact_no_interaction_threshold", 60.0
        ),
        "atom_template_pocket_threshold": configs.data.template.get(
            "atom_template_pocket_threshold", 6.0
        ),
        "atom_template_interface_threshold": configs.data.template.get(
            "atom_template_interface_threshold", 6.0
        ),
        # Multi-slot atom template knobs (featurizer emits (T, N_atom, 3) / (T, N_atom)).
        "max_atom_templates": configs.data.template.get("max_atom_templates", 3),
        "atom_template_min_slot_atoms": configs.data.template.get(
            "atom_template_min_slot_atoms", 30
        ),
        "atom_template_max_slot_atoms": configs.data.template.get(
            "atom_template_max_slot_atoms", 300
        ),
    }


def _build_complex_dataset(configs, config_name, mol_types, mode="train"):
    """Build a BaseSingleDataset + TrainAdapter for a PDB-style cell (train_pdb, eval cells).

    Args:
        configs: Global config object
        config_name: Key in configs.data (e.g., "train_pdb").
            Each test set is its own config entry; token templates are built
            when the entry's base_info declares templates_dir_mmseqs.
        mol_types: Set of mol types for PerChainTemplateFeaturizer (e.g., {"rna"})
        mode: "train" or "test"

    Returns:
        BaseSingleDatasetTrainAdapter wrapping the dataset
    """
    ds_config = getattr(configs.data, config_name).to_dict()
    base_info = ds_config["base_info"]

    # Honour data.global_allowed_mol_types when set. Lets a single training-launcher
    # flag (`--data.global_allowed_mol_types rna`) propagate to every complex-style
    # train/test set without per-config CLI overrides that miss newly-added entries.
    _global_amt = configs.data.get("global_allowed_mol_types", None)
    if _global_amt is not None:
        _amt_list = (
            list(_global_amt.value)
            if hasattr(_global_amt, "value")
            else list(_global_amt)
        )
        if len(_amt_list) > 0:
            base_info = {**base_info, "allowed_mol_types": _amt_list}

    # Training-input strip of ions / crystallization aids (BaseSingleDataset._strip_ligands): training sets only, so the
    # evaluation ground truth is never stripped.
    _strip_keys = [k for k in _STRIP_KEYS if base_info.get(k, None) is not None]
    if _strip_keys and mode != "train":
        raise ValueError(
            f"[{config_name}] base_info {_strip_keys} is for training sets only (mode={mode})"
        )

    _enable_3D = configs.data.template.enable_3D
    _enable_contact = configs.data.template.get("enable_contact", False)

    def _gated_leak(name: str, prob: float, enabled: bool) -> float:
        """Master switch: if enable_<feature>=False, force the corresponding
        leak prob to 0. Warn if user explicitly set a nonzero leak for a
        disabled feature (silent zeroing would be confusing)."""
        if not enabled and prob > 0:
            from nucleo.utils.logger import get_logger as _get_logger

            _get_logger(__name__).warning(
                f"{name}={prob} but corresponding enable flag is False; "
                f"forcing leak probability to 0. Set the enable flag to True "
                f"to make this leak active."
            )
            return 0.0
        return prob if enabled else 0.0

    # Leaking is a training-time augmentation; an eval set gets none.
    # All three GT leaks (atom-template, GT C1' template, contact map) are
    # rolled as INDEPENDENT Bernoullis per sample: they may co-fire, which
    # gives the model exposure to multi-conditioning input distributions
    # that match deployment. The atom-template leak has no enable flag: its
    # probability alone switches it.
    leak_kwargs = {}
    if mode == "train":
        leak_kwargs = {
            "leak_gt_probability": _gated_leak(
                "leak_gt_probability",
                configs.data.template.get("leak_gt_probability", 0.0),
                _enable_3D,
            ),
            "leak_gt_noise_std": configs.data.template.get("leak_gt_noise_std", 0.5),
            "leak_gt_dropout": configs.data.template.get("leak_gt_dropout", 0.15),
            "leak_contact_probability": _gated_leak(
                "leak_contact_probability",
                configs.data.template.get("leak_contact_probability", 0.0),
                _enable_contact,
            ),
            "contact_dropout": configs.data.template.get("contact_dropout", 0.15),
            "leak_atom_template_probability": configs.data.template.get("leak_atom_template_probability", 0.0),
            "atom_template_noise_std": configs.data.template.get(
                "atom_template_noise_std", 0.0
            ),
            "contact_regimes": dict(
                configs.data.template.get("contact_regimes", {}) or {}
            ),
            "contact_ss_dir": base_info.get("contact_ss_dir", None),
        }

    contact_kwargs = template_featurizer_kwargs(configs)

    # The factory returns None when no template feature is enabled, or when the cell's base_info
    # declares no templates_dir_mmseqs and neither leak channel is on.
    template_featurizer = build_template_featurizer(
        base_info=base_info,
        template_cfg=configs.data.template,
        mol_types=mol_types,
        max_templates=configs.data.template.get("max_template_features", 4),
        leak_kwargs=leak_kwargs,
        contact_kwargs=contact_kwargs,
        # Eval must be deterministic: no shuffle, no stochastic subset,
        # no residue dropout. Training gets full augmentation.
        inference_mode=(mode != "train"),
    )
    dataset_param = {
        "name": config_name,
        **base_info,
        "cropping_configs": ds_config["cropping_configs"],
        "error_dir": None,
        "msa_featurizer": get_msa_featurizer(configs, config_name, mode),
        "template_featurizer": template_featurizer,
        "lig_atom_rename": ds_config.get("lig_atom_rename", False),
        "shuffle_mols": ds_config.get("shuffle_mols", False),
        "shuffle_sym_ids": ds_config.get("shuffle_sym_ids", False),
    }
    if mode == "test":
        dataset_param["return_atom_token_array"] = True
    ref_key = "test_ref_pos_augment" if mode == "test" else "train_ref_pos_augment"
    dataset_param["ref_pos_augment"] = configs.data.get(ref_key, True)

    base_dataset = BaseSingleDataset(**dataset_param)

    return BaseSingleDatasetTrainAdapter(
        base_dataset,
        enable_chemical_mapping_1D=configs.data.chemical_mapping.enable_1D,
        enable_chemical_mapping_2D=configs.data.chemical_mapping.enable_2D,
        chemmap_store=base_info.get("chemmap_store", "") or None,
        chemmap_store_cell=base_info.get("chemmap_store_cell", "") or None,
    )


_RNA_SUBMOL_TYPES = {"rna", "modified_rna", "dna_rna_hybrid"}
_QUALITY_KEYS = (
    "method_weights",
    "em_resolution_threshold",
    "em_low_res_weight",
    "pdb_method_tsv",
)


def _pdb_quality_multipliers(
    indices_df,
    method_weights,
    em_resolution_threshold,
    em_low_res_weight,
    pdb_method_tsv,
):
    """Per-row label-quality multiplier: method_weights[method] x (em_low_res_weight if the PDB is EM at
    resolution >= em_resolution_threshold). Method comes from pdb_method_tsv (columns pdb_id, method; the
    indices and pkls carry no method); resolution from the indices (the value the confidence gate reads).
    Returns (multipliers, n_method_scaled_pdbs, n_em_lowres_pdbs)."""
    method_weights = {str(k): float(v) for k, v in (method_weights or {}).items()}
    em_rule = em_resolution_threshold is not None or em_low_res_weight is not None
    if em_rule and (em_resolution_threshold is None or em_low_res_weight is None):
        raise ValueError(
            "em_resolution_threshold and em_low_res_weight must be set together"
        )
    if any(v <= 0 for v in method_weights.values()) or (
        em_rule and float(em_low_res_weight) <= 0
    ):
        raise ValueError(
            f"quality multipliers must be > 0 (drop a PDB via membership instead): "
            f"method_weights={method_weights} em_low_res_weight={em_low_res_weight}"
        )
    if pdb_method_tsv is not None and not Path(pdb_method_tsv).is_file():
        raise FileNotFoundError(f"declared pdb_method_tsv not found: {pdb_method_tsv}")
    if not (method_weights or em_rule):
        return None, 0, 0
    if pdb_method_tsv is None:
        raise ValueError(
            "method_weights / em_resolution_threshold need base_info pdb_method_tsv"
        )
    tsv = pd.read_csv(pdb_method_tsv, sep="\t", dtype=str, keep_default_na=False)
    if not {"pdb_id", "method"} <= set(tsv.columns):
        raise ValueError(
            f"{pdb_method_tsv} needs columns pdb_id, method; has {list(tsv.columns)}"
        )
    method_of = dict(zip(tsv["pdb_id"].str.upper(), tsv["method"]))
    unknown = sorted(set(method_weights) - set(method_of.values()))
    if unknown:
        raise ValueError(
            f"method_weights keys {unknown} are not methods in {pdb_method_tsv} "
            f"({sorted(set(method_of.values()))})"
        )
    pdbs = indices_df["pdb_id"].astype(str).str.upper().tolist()
    missing = sorted(set(pdbs) - set(method_of))
    if missing:
        raise ValueError(
            f"{len(missing)} pool PDBs have no row in {pdb_method_tsv}: {missing[:10]}"
        )
    res = pd.to_numeric(indices_df["resolution"], errors="coerce").fillna(-1.0).tolist()
    mult, m_scaled, em_low = [], set(), set()
    for p, r in zip(pdbs, res):
        m = method_weights.get(method_of[p], 1.0)
        if m != 1.0:
            m_scaled.add(p)
        if em_rule and method_of[p] == "EM" and r >= float(em_resolution_threshold):
            m *= float(em_low_res_weight)
            em_low.add(p)
        mult.append(m)
    return mult, len(m_scaled), len(em_low)


def _rna_anchor_intra_weights(
    indices_df,
    cfg,
    collapse_crop_size=None,
    large_pdb_unit_cap=None,
    method_weights=None,
    em_resolution_threshold=None,
    em_low_res_weight=None,
    pdb_method_tsv=None,
    hybrid_is_rna=None,
):
    """Per-sample intra-cell weights of an RNA PDB cell (train_pdb) under the
    RNA-anchored co-fold design:

        w(unit) = beta(unit) / |C_RNA| ** gamma          (gamma = 0.5)

    |C_RNA| is the number of DISTINCT (pdb, rna_chain) folds in the unit's RNA
    sequence cluster (a dedup: NOT the indices row count, which is inflated by
    interface multiplicity / homo-copies), resolved via the mmseqs metadata with
    a sequence fallback on a cluster-map miss (so multi-copy assemblies collapse
    instead of each becoming a weight-1.0 singleton).
    beta weights RNA-context interfaces (rna-protein/-ligand/-rna/-dna) above intra_rna chains and rna-ion
    interfaces.
    The dataset's require_rna_anchor filter guarantees every row contains >=1 RNA
    chain.

    collapse_crop_size (base_info collapse_small_pdb_units; None = off): a PDB whose
    whole assembly fits in one crop (num_tokens <= crop size) yields the same crop
    from every unit, so it is drawn as ONE unit: its weight is the MAX of its unit
    weights (the rarest RNA fold it carries, the same rarer-cluster rule a unit
    uses), split evenly over its units. Larger PDBs keep per-unit weights.

    large_pdb_unit_cap (base_info, k; None = off; needs the collapse): a PDB above
    the crop size has its total weight capped at max unit weight x min(n_units, k),
    its units scaled down together.

    method_weights / em_resolution_threshold + em_low_res_weight / pdb_method_tsv (base_info; all
    None = off): a per-PDB label-quality multiplier (e.g. NMR x0.33, EM at >= 8 A x0.5), applied
    after the collapse and the cap, so it scales each PDB's total. See _pdb_quality_multipliers.

    hybrid_is_rna (callable (pdb_id, chain_id) -> bool; None = every hybrid counts): with base_info
    hybrid_anchor_min_ribo_frac the dataset's _hybrid_is_rna, so a dna_rna_hybrid chain below that share is not an RNA
    chain of |C_RNA| either (no cluster member, no say in the unit's rarer cluster), as in the anchor rule.
    Returns (weights: list[float], diag: str).
    """
    if large_pdb_unit_cap is not None and (
        not collapse_crop_size or float(large_pdb_unit_cap) < 1
    ):
        raise ValueError(
            f"large_pdb_unit_cap={large_pdb_unit_cap} needs collapse_small_pdb_units and k >= 1"
        )
    quality, n_method_scaled, n_em_lowres = _pdb_quality_multipliers(
        indices_df,
        method_weights,
        em_resolution_threshold,
        em_low_res_weight,
        pdb_method_tsv,
    )
    pdb_col = cfg.get("pdb_id_col", "pdb_id")
    chain_col = cfg.get("chain_id_col", "chain_id")  # LABEL asym_id
    cluster_df = pd.read_csv(
        cfg.cluster_csv_fpath, usecols=[pdb_col, chain_col, cfg.threshold]
    )
    cluster_map = {
        f"{str(p).upper()}_{c}": v
        for p, c, v in zip(
            cluster_df[pdb_col], cluster_df[chain_col], cluster_df[cfg.threshold]
        )
    }
    beta_iface = float(cfg.get("beta_interface", 1.0))
    beta_chain = float(cfg.get("beta_chain", 0.5))
    seq_fallback = bool(cfg.get("seq_fallback", True))
    sqrt = bool(cfg.get("sqrt_cluster_size", True))

    rows = indices_df[
        [
            "pdb_id",
            "type",
            "mol_1_type",
            "mol_2_type",
            "sub_mol_1_type",
            "sub_mol_2_type",
            "chain_1_id",
            "chain_2_id",
            "cluster_1_id",
            "cluster_2_id",
        ]
    ].to_dict("records")

    def _cluster_id(pdb, chain, seq):
        cid = cluster_map.get(f"{str(pdb).upper()}_{chain}")
        if (cid is None or cid == "") and "." in str(chain):
            # Assembly copy X.N: the cluster CSV lists only its base label chain X.
            cid = cluster_map.get(f"{str(pdb).upper()}_{str(chain).split('.')[0]}")
        if cid is None or cid == "":
            # cluster_*_id is the residue sequence for nuc chains, so identical
            # copies collapse to one cluster under the sequence fallback.
            return f"seq:{seq}" if (seq_fallback and seq) else f"__miss:{pdb}:{chain}"
        return cid

    # Pass A: dedup member sets -> |C| = distinct (pdb, rna_chain) per cluster.
    members = defaultdict(set)
    row_clusters = []
    n_fallback = n_hybrid_not_rna = 0
    for r in rows:
        cl = []
        for col_chain, col_seq, col_sub in (
            ("chain_1_id", "cluster_1_id", "sub_mol_1_type"),
            ("chain_2_id", "cluster_2_id", "sub_mol_2_type"),
        ):
            if r[col_sub] not in _RNA_SUBMOL_TYPES:
                continue
            if (
                hybrid_is_rna is not None
                and r[col_sub] == "dna_rna_hybrid"
                and not hybrid_is_rna(r["pdb_id"], r[col_chain])
            ):
                n_hybrid_not_rna += 1
                continue
            c = _cluster_id(r["pdb_id"], r[col_chain], r[col_seq])
            if c.startswith("seq:") or c.startswith("__miss:"):
                n_fallback += 1
            members[c].add((r["pdb_id"], r[col_chain]))
            cl.append(c)
        row_clusters.append(cl)
    sizes = {c: len(s) for c, s in members.items()}

    # Pass B: per-unit weight = beta / |C(rarer RNA cluster)| ** gamma.
    weights = []
    for r, cl in zip(rows, row_clusters):
        n = min((sizes[c] for c in cl), default=1)
        if r["type"] == "chain":
            beta = beta_chain
        else:
            mset = {r["mol_1_type"], r["mol_2_type"]}
            beta = beta_chain if mset == {"nuc", "ions"} else beta_iface
        weights.append(beta / (n**0.5 if sqrt else float(n)))

    n_collapsed = n_capped = 0
    if collapse_crop_size:
        by_pdb, large_by_pdb = defaultdict(list), defaultdict(list)
        for i, (p, t) in enumerate(
            zip(indices_df["pdb_id"].astype(str), indices_df["num_tokens"].astype(int))
        ):
            (by_pdb if t <= collapse_crop_size else large_by_pdb)[p].append(i)
        for idxs in by_pdb.values():
            w_pdb = max(weights[i] for i in idxs)
            for i in idxs:
                weights[i] = w_pdb / len(idxs)
            n_collapsed += len(idxs) > 1
        if large_pdb_unit_cap is not None:
            k = float(large_pdb_unit_cap)
            for idxs in large_by_pdb.values():
                total = sum(weights[i] for i in idxs)
                cap = max(weights[i] for i in idxs) * min(len(idxs), k)
                if len(idxs) > k and total > cap:
                    for i in idxs:
                        weights[i] *= cap / total
                    n_capped += 1
    if quality is not None:
        weights = [w * m for w, m in zip(weights, quality)]

    # Diagnostic: per-eval_type draw share + cluster summary.
    total = sum(weights) or 1.0
    evt_mass = defaultdict(float)
    for e, w in zip(indices_df["eval_type"].tolist(), weights):
        evt_mass[e] += w
    evt_str = " ".join(
        f"{e}={100 * m / total:.0f}%"
        for e, m in sorted(evt_mass.items(), key=lambda kv: -kv[1])[:5]
    )
    diag = (
        f"n_units={len(weights)} n_folds={len(sizes)} seq_fallback={n_fallback} "
        + (
            f"hybrid_not_rna_slots={n_hybrid_not_rna} "
            if hybrid_is_rna is not None
            else ""
        )
        + f"collapsed_pdbs={n_collapsed} capped_pdbs={n_capped} (crop {collapse_crop_size}, k {large_pdb_unit_cap}) "
        f"method_scaled_pdbs={n_method_scaled} em_lowres_pdbs={n_em_lowres} "
        f"(method {method_weights}, EM >= {em_resolution_threshold} A x {em_low_res_weight}) "
        f"beta(iface/chain)={beta_iface}/{beta_chain} "
        f"gamma={'0.5' if sqrt else '1.0'} | draw-share {evt_str}"
    )
    return weights, diag


def _indices_frame(ds):
    """The indices rows behind a dataset (an adapter, a ConcatDataset of adapters, or a BaseSingleDataset), or None."""
    if isinstance(ds, ConcatDataset):
        frames = [_indices_frame(d) for d in ds.datasets]
        frames = [f for f in frames if f is not None]
        return pd.concat(frames, ignore_index=True) if frames else None
    base = getattr(ds, "dataset", ds)
    idx = getattr(base, "indices_list", None)
    if idx is None:
        return None
    return (
        idx
        if isinstance(idx, pd.DataFrame)
        else pd.concat(list(idx), ignore_index=True)
    )


def _rna_entries(df):
    """{pdb_id (upper): set of RNA chain sequences} from indices rows (chain and interface rows alike)."""
    out = {}
    for k in ("1", "2"):
        cols = [f"mol_{k}_type", f"sub_mol_{k}_type", f"cluster_{k}_id"]
        if not all(c in df.columns for c in cols):
            continue
        sel = df[
            (df[cols[0]].astype(str) == "nuc") & (df[cols[1]].astype(str) == "rna")
        ]
        for pid, seq in zip(sel["pdb_id"].astype(str), sel[cols[2]].astype(str)):
            ent = out.setdefault(pid.upper(), set())
            if seq and seq != "nan":
                ent.add(seq)
    for pid in df["pdb_id"].astype(str):
        out.setdefault(pid.upper(), set())
    return out


def check_train_test_overlap(configs, train_named, test_dls, out_dir=None):
    """Flag test targets whose PDB id or RNA chain sequence is in a training set. Sequence overlap = identical, or one
    contained in the other (>= 20 nt, catching a scaffold-free target inside its deposited construct).
    data.overlap_check: "warn" (default: a log table), "error" (raise), "off". data.overlap_check_allow: test targets
    whose overlap is known and accepted. Writes overlap_check.tsv to out_dir. Only datasets with an indices table are
    compared (the PDB cells, eval sets). Prediction-distillation sets are skipped by design: their labels are
    predictions, never a test target's structure."""
    mode = str(configs.data.get("overlap_check", "warn"))
    if mode == "off" or not test_dls or not train_named:
        return None
    if all(name == "itt_motif" for name, _ in train_named):
        # Inference-time training overfits one target on purpose: no overlap check.
        logger.info(
            "[overlap_check] skipped: inference-time training (train_sets = itt_motif)"
        )
        return None
    allow = configs.data.get("overlap_check_allow", None) or []
    allow = {
        str(x).lower() for x in (allow.value if hasattr(allow, "value") else allow)
    }
    train, skipped = {}, []
    for name, ds in train_named:
        df = _indices_frame(ds)
        if df is None:
            skipped.append(name)
            continue
        ent = _rna_entries(df)
        seq_to_ids = {}
        for pid, seqs in ent.items():
            for sq in seqs:
                seq_to_ids.setdefault(sq, set()).add(pid)
        train[name] = (set(ent), seq_to_ids)
    rows = []
    for test_name, dl in test_dls.items():
        df = _indices_frame(dl.dataset)
        if df is None:
            continue
        for pid, seqs in _rna_entries(df).items():
            for tr_name, (ids, seq_to_ids) in train.items():
                hits = {}
                if pid in ids:
                    hits[pid] = "same id"
                for sq in seqs:
                    for tsq, tids in seq_to_ids.items():
                        if tsq == sq:
                            kind = "identical sequence"
                        elif min(len(sq), len(tsq)) >= 20 and (sq in tsq or tsq in sq):
                            kind = "contained sequence"
                        else:
                            continue
                        for t in tids:
                            hits.setdefault(t, kind)
                if hits:
                    rows.append(
                        {
                            "test_set": test_name,
                            "target": pid,
                            "train_set": tr_name,
                            "allowed": pid.lower() in allow,
                            "n_train_entries": len(hits),
                            "kinds": ",".join(sorted(set(hits.values()))),
                            "train_entries": ",".join(sorted(hits)[:12]),
                        }
                    )
    res = pd.DataFrame(
        rows,
        columns=[
            "test_set",
            "target",
            "train_set",
            "allowed",
            "n_train_entries",
            "kinds",
            "train_entries",
        ],
    )
    if out_dir is not None and DIST_WRAPPER.rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        res.to_csv(os.path.join(out_dir, "overlap_check.tsv"), sep="\t", index=False)
    bad = res[~res.allowed]
    msg = (
        f"[overlap_check] train / test overlap: {len(bad)} unaccepted, {int(res.allowed.sum())} accepted "
        f"(data.overlap_check_allow); skipped by design (no indices table, e.g. prediction distillation): {skipped}"
    )
    if len(bad):
        msg += "\n" + bad.to_string(index=False, max_colwidth=60)
        if mode == "error":
            raise ValueError(msg)
        logger.warning(msg)
    else:
        logger.info(msg)
    return res


def get_dataloaders(
    configs: ConfigDict, world_size: int, seed: int, error_dir: Optional[str] = None
) -> tuple[DataLoader, dict[str, DataLoader]]:
    """
    Generate data loaders for training and testing based on the given configurations and seed.

    Only datasets listed in configs.data.train_sets and configs.data.test_sets are constructed.
    configs.data.train_sampler.train_sample_weights maps 1:1 to train_sets (same order, same length).

    Args:
        configs (ConfigDict): An object containing the data configuration information.
        world_size (int): The number of processes in the distributed environment.
        seed (int): The random seed used for data sampling.
        error_dir (str, optional): The directory to store error information. Defaults to None.

    Returns:
        tuple: A tuple containing the training data loader and a dictionary of testing data loaders.
    """
    train_sets = (
        configs.data.train_sets.value
        if hasattr(configs.data.train_sets, "value")
        else list(configs.data.train_sets)
    )
    test_sets = (
        configs.data.test_sets.value
        if hasattr(configs.data.test_sets, "value")
        else list(configs.data.test_sets)
    )

    if not train_sets:
        raise ValueError("train_sets is empty — at least one training dataset required")
    _no_cell = [
        n
        for n in dict.fromkeys(list(train_sets) + list(test_sets))
        if configs.data.get(n, None) is None
    ]
    if _no_cell:
        raise ValueError(
            f"train_sets / test_sets name(s) with no cell in this release's data configs "
            f"(configs/configs_data.py): {_no_cell}"
        )

    # ==================== Create Training Datasets ====================
    # Only construct datasets listed in train_sets

    all_train_datasets = []
    all_train_names = []  # constructed dataset.name (for logging/downstream)
    all_train_user_names = []  # user-supplied train_sets entry (the lookup key
    # for train_sample_weights). Always parallel to
    # all_train_datasets / all_train_names.

    if "itt_motif" in train_sets:
        # Inference-time training (ITT): one example whose ground truth is resolved only at the motif (residues
        # absent from the coordinates CSV are unresolved), so the diffusion loss supervises the motif alone.
        # MSA and searched templates off.
        _cfg = configs.data.itt_motif
        all_train_datasets.append(
            RNADataset(
                sequences_csv_fpath=_cfg.base_info.sequences_csv_fpath,
                coords_csv_fpath=_cfg.base_info.coords_csv_fpath,
                max_n_token=_cfg.base_info.max_n_token,
                cropping_configs=_cfg.cropping_configs,
                # Explicit conditioning for ITT, built by the same functions as prediction. The cell gets no
                # template featurizer, so no ground-truth input is drawn.
                conditioning_json=_cfg.base_info.get("conditioning_json_fpath", ""),
                max_atom_templates=configs.data.template.get("max_atom_templates", 3),
                name="itt_motif",
                enable_chemical_mapping_1D=configs.data.chemical_mapping.enable_1D,
                enable_chemical_mapping_2D=configs.data.chemical_mapping.enable_2D,
                enable_msa=False,
                rna_msa_dir=None,
                source="motif_csv",
            )
        )
        all_train_names.append("itt_motif")
        all_train_user_names.append("itt_motif")

    # Atlas-distillation train sets: model-predicted structures used as teacher
    # labels. Each manifest TSV lists (seq_id, design_sequence, pdb_off_relaxed)
    # for one upstream-filtered confident subset. Per-atom pLDDT (in PDB
    # B-factor column) is read at load time and applied to coordinate_mask via
    # `distillation_plddt_threshold`. The `is_distillation=True` flag reaches
    # feat_dict["is_distillation"], and the loss skips the four confidence-head
    # losses (pLDDT, PDE, PAE, resolved) on these items.
    for _distill_name in (
        "distill_openknot_r9",
        "distill_zwd",
        "distill_openknotbench",
        "distill_rfam",
        "distill_ribonanza2",
    ):
        if _distill_name in train_sets:
            _cfg = getattr(configs.data, _distill_name)
            _ds = RNADataset(
                sequences_csv_fpath=None,
                coords_csv_fpath=None,
                max_n_token=_cfg.base_info.max_n_token,
                cropping_configs=_cfg.cropping_configs,
                name=_distill_name,
                enable_chemical_mapping_1D=configs.data.chemical_mapping.enable_1D,
                enable_chemical_mapping_2D=configs.data.chemical_mapping.enable_2D,
                # MSA only for a cell that names an rna_msa_dir ({seq_id}.MSA.fasta, query-aligned)
                enable_msa=bool(_cfg.base_info.get("rna_msa_dir", ""))
                and configs.data.msa.enable_rna_msa,
                rna_msa_dir=_cfg.base_info.get("rna_msa_dir", "") or None,
                msa_explicit_dropout=configs.data.msa.explicit_dropout,
                source="atlas_distillation",
                manifest_tsv_fpath=_cfg.base_info.manifest_tsv_fpath,
                distillation_plddt_threshold=_cfg.base_info.get(
                    "distillation_plddt_threshold", 0.0
                ),
                chemmap_store_fpath=_cfg.base_info.get("chemmap_store", "") or None,
                packed_store_fpath=_cfg.base_info.get("packed_store", "") or None,
                designed_chem_lift=str(
                    _cfg.base_info.get("designed_chem_lift", "none")
                ),
                is_distillation=True,
            )
            all_train_datasets.append(_ds)
            all_train_names.append(_distill_name)
            all_train_user_names.append(_distill_name)

    if "train_pdb" in train_sets:
        all_train_datasets.append(
            _build_complex_dataset(
                configs, "train_pdb", mol_types={"rna", "dna"}, mode="train"
            )
        )
        all_train_names.append("train_pdb")
        all_train_user_names.append("train_pdb")

    # Validate that we actually built something
    if not all_train_datasets:
        raise ValueError(
            f"No training datasets were constructed. train_sets={train_sets} "
            f"did not match any known datasets."
        )

    # ==================== Setup Weighted Sampling ====================

    dataset_sizes = [len(ds) for ds in all_train_datasets]
    total_size = sum(dataset_sizes)

    # train_sample_weights is positional against the user-supplied train_sets
    # list. The dataset construction blocks above run in a fixed order, not the
    # user's order, so each constructed dataset's weight is looked up by its
    # user-facing name, not by its construction index.
    raw_user_weights = configs.data.train_sampler.get("train_sample_weights", None)

    # Validate that user-supplied train_sets and the constructed dataset list
    # cover exactly the same set of names. If a user typo-ed a name, this is
    # where it gets caught (the if-block didn't fire, so the dataset wasn't
    # built, so the assertion below fails loudly).
    user_train_sets_set = set(train_sets)
    constructed_set = set(all_train_user_names)
    missing = user_train_sets_set - constructed_set
    extra = constructed_set - user_train_sets_set
    if missing or extra:
        raise ValueError(
            f"Mismatch between user-specified train_sets and constructed datasets.\n"
            f"  user_train_sets:        {sorted(user_train_sets_set)}\n"
            f"  constructed datasets:   {sorted(constructed_set)}\n"
            f"  missing (in user, not built — typo or unsupported name): {sorted(missing)}\n"
            f"  extra   (built, not in user — code bug): {sorted(extra)}"
        )

    if raw_user_weights is None:
        # Default: size-proportional weights, in CONSTRUCTION order (no user
        # ordering to honor when no weights were supplied).
        dataset_sample_weights = [float(s) for s in dataset_sizes]
    else:
        raw_user_weights = (
            raw_user_weights.value
            if hasattr(raw_user_weights, "value")
            else list(raw_user_weights)
        )
        if len(raw_user_weights) != len(train_sets):
            raise ValueError(
                f"train_sample_weights has {len(raw_user_weights)} entries "
                f"but train_sets has {len(train_sets)} entries. They must be "
                f"1:1 in user-specified order: {train_sets}"
            )
        # Build a name → weight dict from the user-supplied ordering, then look
        # up each constructed dataset's weight by its user-facing name.
        name_to_weight = dict(zip(train_sets, raw_user_weights))
        dataset_sample_weights = [name_to_weight[n] for n in all_train_user_names]

    # Check for empty datasets with non-zero weight (use construction-order
    # zip: all three lists are parallel and weights are mapped by name).
    empty_datasets = [
        (name, weight)
        for name, size, weight in zip(
            all_train_names, dataset_sizes, dataset_sample_weights
        )
        if size == 0 and weight > 0
    ]
    if empty_datasets:
        empty_info = ", ".join(f"{name} (weight={w})" for name, w in empty_datasets)
        raise ValueError(
            f"Training datasets have 0 samples but non-zero weight: {empty_info}. "
            f"Check that pdb_list IDs match the indices CSV (case-sensitive), "
            f"or set their weight to 0."
        )

    # Normalize weights to sum to 1
    total_weight = sum(dataset_sample_weights)
    if total_weight == 0:
        raise ValueError("All train_sample_weights are zero")
    dataset_sample_weights = [w / total_weight for w in dataset_sample_weights]

    # Log the user → constructed mapping side by side, so a weight-vs-dataset
    # mismatch shows in the log.
    size_info = ", ".join(f"{n}={s}" for n, s in zip(all_train_names, dataset_sizes))
    logger.info(f"Dataset sizes: {size_info}, total={total_size}")
    weight_info = ", ".join(
        f"user[{u}]→built[{n}]={w:.4f}"
        for u, n, w in zip(
            all_train_user_names, all_train_names, dataset_sample_weights
        )
    )
    logger.info(f"Dataset weights (after user→built name lookup): {weight_info}")

    # Build per-datapoint intra-dataset weights, with optional cluster-based
    # sample reweighting (mirrors the AF3-paper convention of downweighting
    # large clusters by 1/sqrt(|C|) so heavily-redundant folds don't dominate
    # the training signal).
    #
    # Cluster-source resolution per cell:
    #   - any cell whose enabled cluster_based_sample_reweighting block names a
    #     cluster_csv_fpath (train_pdb):  RNA-anchored weights,
    #                                     key = "{pdb_id_upper}_{chain_1_id}"
    #   - rna_distill_*:                  cluster id column from the manifest
    #                                     (preserved in coords_dict at load time)
    #   - everything else:                uniform per-sample weight
    # An enabled reweighting block that none of these consumes raises.
    #
    train_datapoint_weights = []
    cluster_diag_lines: list[str] = []  # diagnostic lines for the INFO log

    def _summary_from_sizes(sizes: list[int]) -> str:
        if not sizes:
            return "(no clusters)"
        ssorted = sorted(sizes, reverse=True)
        top5 = ssorted[:5]
        return (
            f"n_clusters={len(ssorted)} top5_sizes={top5} "
            f"singletons={sum(1 for s in ssorted if s == 1)}/{len(ssorted)}"
        )

    for name, ds in zip(all_train_names, all_train_datasets):
        ds_size = len(ds)
        sample_clusters: list = []
        sqrt: bool = True
        ds_cfg = getattr(configs.data, name, None)
        rw_cfg = (
            ds_cfg.get("cluster_based_sample_reweighting", None)
            if ds_cfg is not None
            else None
        )
        rw_enabled = rw_cfg is not None and rw_cfg.get("enable", False) == True
        rw_consumed = False

        if getattr(ds, "item_weights", None) is not None:
            # Packed atlas store: the within-cell draw weights were set when the store was built (cluster and class
            # caps included), so no cluster reweighting block may be enabled on top.
            if rw_enabled:
                raise ValueError(
                    f"[cluster reweight] {name}: a packed store carries its own draw weights; disable "
                    f"cluster_based_sample_reweighting"
                )
            w = [float(x) for x in ds.item_weights]
            train_datapoint_weights.append(w)
            cluster_diag_lines.append(
                f"  [cluster reweight] {name}: packed-store item weights, n={len(w)} "
                f"max_share={max(w) / sum(w) * 100:.4f}%"
            )
            continue

        # Resolve per-cell cluster cfg + cluster id per sample
        if rw_enabled and rw_cfg.get("cluster_csv_fpath", None):
            # RNA-anchored co-fold reweighting (computed directly, not via the
            # shared Counter block): w(unit) = beta / |C_RNA|**gamma with |C_RNA|
            # deduped to distinct (pdb, rna_chain), sequence fallback on miss, and
            # beta up-weighting RNA-context interfaces. The require_rna_anchor
            # base_info filter has already restricted the pool to RNA units.
            # Dispatched on the config (enabled block + cluster_csv_fpath), not on
            # the dataset name. base_info collapse_small_pdb_units collapses the
            # units of PDBs that fit in one crop, large_pdb_unit_cap caps the
            # larger ones, and the _QUALITY_KEYS scale each PDB by method /
            # coarse-EM resolution (see _rna_anchor_intra_weights).
            base_ds = getattr(ds, "base_dataset", ds)
            collapse = ds_cfg.base_info.get("collapse_small_pdb_units", False)
            crop_size = int(base_ds.cropping_configs["crop_size"]) if collapse else None
            mw = ds_cfg.base_info.get("method_weights", None)
            intra_weights, diag = _rna_anchor_intra_weights(
                base_ds.indices_list,
                rw_cfg,
                collapse_crop_size=crop_size,
                large_pdb_unit_cap=ds_cfg.base_info.get("large_pdb_unit_cap", None),
                method_weights={k: v for k, v in mw.items()} if mw else None,
                em_resolution_threshold=ds_cfg.base_info.get(
                    "em_resolution_threshold", None
                ),
                em_low_res_weight=ds_cfg.base_info.get("em_low_res_weight", None),
                pdb_method_tsv=ds_cfg.base_info.get("pdb_method_tsv", None),
                hybrid_is_rna=(
                    base_ds._hybrid_is_rna
                    if getattr(base_ds, "hybrid_anchor_min_ribo_frac", None) is not None
                    else None
                ),
            )
            train_datapoint_weights.append(intra_weights)
            cluster_diag_lines.append(f"  [cluster reweight] {name}: {diag}")
            continue  # skip the shared sample_clusters Counter block below

        elif (
            name.startswith("distill_")
            and getattr(configs.data, name, None) is not None
            and getattr(
                getattr(configs.data, name), "cluster_based_sample_reweighting", None
            )
            is not None
            and getattr(configs.data, name).cluster_based_sample_reweighting.get(
                "enable", False
            )
            == True
        ):
            cfg = getattr(configs.data, name).cluster_based_sample_reweighting
            col = cfg.get("column_name", "struct_cluster_id")
            n_missing = 0
            for entry in ds.data_list:
                cd = (
                    ds.coords_dict.get(entry["name"], {})
                    if ds.coords_dict is not None
                    else {}
                )
                cid = cd.get(col)
                if cid is None:
                    n_missing += 1
                    cid = f"__missing_{entry['name']}"
                sample_clusters.append(cid)
            if n_missing > 0:
                logger.info(
                    f"  [cluster reweight] {name}: {n_missing}/{ds_size} samples "
                    f"missing '{col}' in coords_dict (treated as singletons)"
                )
            sqrt = cfg.sqrt_cluster_size
            rw_consumed = True

        if ds_cfg is not None and any(
            ds_cfg.base_info.get(k, None) is not None for k in _QUALITY_KEYS
        ):
            raise ValueError(
                f"[cluster reweight] {name}: base_info sets {list(_QUALITY_KEYS)} but only the RNA-anchored "
                f"weights (cluster_based_sample_reweighting with cluster_csv_fpath) apply them"
            )

        if rw_enabled and not rw_consumed:
            raise ValueError(
                f"[cluster reweight] {name}: cluster_based_sample_reweighting.enable=True but no reweighting "
                f"path consumes it (needs cluster_csv_fpath, or the rna_train / rna_distill_* forms); refusing "
                f"to fall back to uniform within-cell sampling"
            )

        if sample_clusters:
            cluster_sizes = Counter(sample_clusters)
            if sqrt:
                intra_weights = [
                    1.0 / (cluster_sizes[c] ** 0.5) for c in sample_clusters
                ]
            else:
                intra_weights = [1.0 / cluster_sizes[c] for c in sample_clusters]
            train_datapoint_weights.append(intra_weights)
            # Diagnostic: report per-cell cluster summary + top-5 cluster batch-shares
            sizes_list = list(cluster_sizes.values())
            total_w = sum(intra_weights)
            # Compute share of total intra-cell prob mass concentrated in top-5 clusters
            sorted_cids = [c for c, _ in cluster_sizes.most_common(5)]
            top5_w_share = (
                sum(
                    cluster_sizes[c]
                    * (cluster_sizes[c] ** -0.5 if sqrt else cluster_sizes[c] ** -1)
                    for c in sorted_cids
                )
                / total_w
                if total_w > 0
                else 0.0
            )
            cluster_diag_lines.append(
                f"  [cluster reweight] {name}: {_summary_from_sizes(sizes_list)} "
                f"sqrt={sqrt} top5_intra_share={top5_w_share*100:.2f}%"
            )
        else:
            train_datapoint_weights.append([1.0 / ds_size] * ds_size)
            cluster_diag_lines.append(
                f"  [cluster reweight] {name}: DISABLED — uniform within-cell sampling"
            )

    # Print all cluster reweight diagnostic lines together for easy grep
    if cluster_diag_lines:
        logger.info("Cluster-based sample reweighting summary:")
        for line in cluster_diag_lines:
            logger.info(line)

    # Create weighted multi-dataset
    weighted_train_dataset = WeightedMultiDataset(
        datasets=all_train_datasets,
        dataset_names=all_train_names,
        datapoint_weights=train_datapoint_weights,
        dataset_sample_weights=dataset_sample_weights,
    )

    # Diagnostic: confirm post-merge per-cell weight sums match cell weights,
    # and report top-K cluster sampling rates globally (as a fraction of all
    # training batches) after WeightedMultiDataset's normalization.
    try:
        import numpy as _np

        merged_w = (
            weighted_train_dataset.merged_datapoint_weights.cpu().numpy()
            if hasattr(weighted_train_dataset.merged_datapoint_weights, "cpu")
            else _np.asarray(weighted_train_dataset.merged_datapoint_weights)
        )
        total_w = float(merged_w.sum())
        logger.info(
            f"[cluster reweight] merged weights: sum={total_w:.4f} (should be ~1.0)"
        )
        # Per-cell weight sum check
        offset = 0
        for name, ds, target_w in zip(
            all_train_names, all_train_datasets, dataset_sample_weights
        ):
            ds_size = len(ds)
            cell_w_sum = float(merged_w[offset : offset + ds_size].sum())
            logger.info(
                f"  [cluster reweight] {name}: sum_w={cell_w_sum:.4f} (target cell weight={target_w:.4f})"
            )
            # For distill cells, also report top-K cluster batch shares globally
            if (
                name.startswith("distill_")
                and ds.coords_dict is not None
                and getattr(ds, "item_weights", None) is None
            ):
                cfg = getattr(
                    getattr(configs.data, name, None),
                    "cluster_based_sample_reweighting",
                    None,
                )
                if cfg is not None and cfg.get("enable", False):
                    col = cfg.get("column_name", "struct_cluster_id")
                    cluster_to_w = {}
                    for i, entry in enumerate(ds.data_list):
                        cid = ds.coords_dict.get(entry["name"], {}).get(col)
                        if cid is None:
                            cid = f"__missing_{entry['name']}"
                        cluster_to_w[cid] = cluster_to_w.get(cid, 0.0) + float(
                            merged_w[offset + i]
                        )
                    top5 = sorted(cluster_to_w.values(), reverse=True)[:5]
                    logger.info(
                        f"    [cluster reweight] {name}: top-5 cluster GLOBAL batch-share = "
                        f"{[f'{100*w:.3f}%' for w in top5]}"
                    )
            offset += ds_size
    except Exception as _e:
        logger.warning(f"[cluster reweight] diagnostic failed: {_e}")

    epoch_size = configs.data.get("epoch_size", total_size)
    logger.info(f"Epoch size: {epoch_size} samples (total dataset size: {total_size})")

    # ==================== Create Training DataLoader ====================
    if len(weighted_train_dataset) > MULTINOMIAL_MAX_CATEGORIES:
        raise ValueError(
            f"the training mixture has {len(weighted_train_dataset)} items; the weighted samplers draw with "
            f"torch.multinomial, which takes at most 2^24 = {MULTINOMIAL_MAX_CATEGORIES}. Reduce the mixture "
            f"(data.train_sets, or a cell's max_n_token / item list)"
        )

    if world_size > 1:
        train_sampler = DistributedWeightedSampler(
            dataset=weighted_train_dataset,
            weights=weighted_train_dataset.merged_datapoint_weights,
            num_samples=epoch_size,
            num_replicas=DIST_WRAPPER.world_size,
            rank=DIST_WRAPPER.rank,
            replacement=True,
            seed=seed,
        )
        train_dl = DistributedDataLoader(
            dataset=weighted_train_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=configs.data.num_dl_workers,
            sampler=train_sampler,
            collate_fn=collate_fn_first,
        )
    else:
        train_sampler = WeightedSampler(
            weights=weighted_train_dataset.merged_datapoint_weights,
            num_samples=epoch_size,
            replacement=True,
            seed=seed,
        )
        train_dl = IterDataLoader(
            dataset=weighted_train_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=configs.data.num_dl_workers,
            sampler=train_sampler,
            collate_fn=collate_fn_first,
        )

    # ==================== Create Test Datasets & DataLoaders ====================
    # Only construct datasets listed in test_sets

    test_dls = {}

    # The eval cells (configs_data.py eval_internal, eval_external; one cell each).
    for _name in test_sets:
        if _name in ("eval_internal", "eval_external"):
            ds = _build_complex_dataset(
                configs, _name, mol_types={"rna", "dna"}, mode="test"
            )
            test_dls[ds.name] = _make_test_dataloader(ds, configs, seed)

    unbuilt = sorted(set(test_sets) - set(test_dls))
    if unbuilt:
        raise ValueError(
            f"data.test_sets {unbuilt}: no such test set is built here (a typo?); remove them or use a "
            "set get_dataloaders builds"
        )
    check_train_test_overlap(
        configs,
        list(zip(all_train_user_names, all_train_datasets)),
        test_dls,
        out_dir=os.path.dirname(error_dir) if error_dir else None,
    )
    return train_dl, test_dls
