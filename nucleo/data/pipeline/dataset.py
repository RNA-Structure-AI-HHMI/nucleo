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

import hashlib
import json
import os
import random
import traceback
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import pandas as pd
import torch
from biotite.structure.atoms import AtomArray
from ml_collections.config_dict import ConfigDict
from torch.utils.data import Dataset

from nucleo.data.constants import EvaluationChainInterface
from nucleo.data.core.featurizer import Featurizer
from nucleo.data.data_contract import DataContractError
from nucleo.data.msa.msa_featurizer import (
    MSAFeaturizer,
    merge_single_protein_paired_msa_enabled,
)
from nucleo.data.pipeline.data_pipeline import DataPipeline
from nucleo.data.tokenizer import TokenArray
from nucleo.data.utils import (
    data_type_transform,
    make_dummy_feature,
)
from nucleo.utils.cropping import CropData
from nucleo.utils.file_io import read_indices_csv
from nucleo.utils.logger import get_logger
from nucleo.utils.torch_utils import dict_to_tensor

logger = get_logger(__name__)

# PDB entries dropped from EVERY dataset read through read_indices_list (training and test), whatever a cell's own
# exclude_pdb_ids says (a CLI value replaces that list; it cannot re-admit these). id (lower case) -> reason.
ALWAYS_EXCLUDE_PDB_IDS = {
    "9tca": "tRNA acceptor-stem mimic of four 5 / 10-nt chains (excluded from training and evaluation)",
}

# Cobalt / iridium hexammine: phasing and crystallisation aids soaked into RNA crystals.
AID_LIGAND_CODES = {"NCO", "IRI"}
# Metal elements (training-input strip: a strip-code residue holding one is never kept as bonded).
METAL_ELEMENTS = set(
    "LI BE NA MG AL K CA SC TI V CR MN FE CO NI CU ZN GA RB SR Y ZR NB MO TC RU RH PD AG CD IN SN CS BA LA CE PR ND PM "
    "SM EU GD TB DY HO ER TM YB LU HF TA W RE OS IR PT AU HG TL PB BI TH U".split()
)


class StripInvariantError(DataContractError):
    """A training-input strip invariant failed at draw time: a code or data bug, never a bad sample, so
    BaseSingleDataset.__getitem__ re-raises it (as every DataContractError) instead of resampling under
    random_sample_if_failed."""


def whitelist_manifest_path(wl_tsv: str) -> str:
    """The manifest the whitelist builder writes beside a whitelist: pdb_id, sha256 of every pkl it scanned."""
    return os.path.splitext(wl_tsv)[0] + ".manifest.tsv"


class BaseSingleDataset(Dataset):
    """
    dataset for a single data source
    data = self.__item__(idx)
    return a dict of features and labels, the keys and the shape are defined in nucleo.data.utils
    """

    def __init__(
        self,
        mmcif_dir: Union[str, Path],
        bioassembly_dict_dir: Optional[Union[str, Path]],
        indices_fpath: Union[str, Path],
        cropping_configs: dict[str, Any],
        msa_featurizer: Optional[MSAFeaturizer] = None,
        template_featurizer: Optional[Any] = None,
        name: str = None,
        **kwargs,
    ) -> None:
        super(BaseSingleDataset, self).__init__()

        # Configs
        self.mmcif_dir = mmcif_dir
        self.bioassembly_dict_dir = bioassembly_dict_dir
        self.indices_fpath = indices_fpath
        self.cropping_configs = cropping_configs
        self.name = name
        # General dataset configs
        self.ref_pos_augment = kwargs.get("ref_pos_augment", True)
        self.lig_atom_rename = kwargs.get("lig_atom_rename", False)
        self.reassign_continuous_chain_ids = kwargs.get(
            "reassign_continuous_chain_ids", False
        )
        self.shuffle_mols = kwargs.get("shuffle_mols", False)
        self.shuffle_sym_ids = kwargs.get("shuffle_sym_ids", False)

        # Typically used for test sets
        self.find_pocket = kwargs.get("find_pocket", False)
        self.find_all_pockets = kwargs.get("find_all_pockets", False)  # for dev
        self.find_eval_chain_interface = kwargs.get("find_eval_chain_interface", False)
        self.group_by_pdb_id = kwargs.get("group_by_pdb_id", False)  # for test set
        self.sort_by_n_token = kwargs.get("sort_by_n_token", False)

        # Typically used for training set
        self.random_sample_if_failed = kwargs.get("random_sample_if_failed", False)
        self.use_reference_chains_only = kwargs.get("use_reference_chains_only", False)
        self.is_distillation = kwargs.get("is_distillation", False)

        # Configs for data filters
        self.max_n_token = kwargs.get("max_n_token", -1)
        self.min_n_token = kwargs.get("min_n_token", -1)
        self.pdb_list = kwargs.get("pdb_list", None)
        if len(self.pdb_list) == 0:
            self.pdb_list = None
        # RNA-anchor pool filter: when True, read_indices_list keeps only sample
        # units (chains/interfaces) that contain >=1 RNA chain, WITHOUT stripping
        # atoms (unlike allowed_mol_types). See read_indices_list.
        self.require_rna_anchor = kwargs.get("require_rna_anchor", False)
        # With require_rna_anchor: also drop RNA-ligand anchor units on NCO / IRI /
        # excluded ligands (read_indices_list). Default False = every RNA-anchored unit.
        self.drop_aid_ligand_anchors = kwargs.get("drop_aid_ligand_anchors", False)
        # base_info hybrid_anchor_min_ribo_frac (None = off): a dna_rna_hybrid chain counts as RNA (the anchor rule and
        # the RNA side of rna_anchored_crop) only when at least this share of its residues are ribonucleotides (carry an
        # O2' atom); read from the pkls of the pool's hybrid chains in read_indices_list (_hybrid_ribo_fractions).
        self.hybrid_anchor_min_ribo_frac = kwargs.get(
            "hybrid_anchor_min_ribo_frac", None
        )
        if self.hybrid_anchor_min_ribo_frac is not None:
            self.hybrid_anchor_min_ribo_frac = float(self.hybrid_anchor_min_ribo_frac)
            if not 0.0 < self.hybrid_anchor_min_ribo_frac <= 1.0:
                raise ValueError(
                    f"[{name}] hybrid_anchor_min_ribo_frac={self.hybrid_anchor_min_ribo_frac} outside (0, 1]"
                )
            if not bioassembly_dict_dir:
                raise ValueError(
                    f"[{name}] hybrid_anchor_min_ribo_frac needs bioassembly_dict_dir"
                )
        self.hybrid_ribo_frac = {}
        self.hybrid_anchor_info = None
        # base_info rna_anchored_crop (False = AF3 crops): spatial / interface crops of a unit with a non-RNA chain take
        # their centre on the unit's RNA chain, so every such crop holds the anchor RNA (crop, CropData).
        self.rna_anchored_crop = bool(kwargs.get("rna_anchored_crop", False))
        # Used for removing rows in the indices list. Column names and excluded values are specified in this dict.
        self.exclusion_dict = kwargs.get("exclusion", {})
        # base_info exclude_pdb_ids: PDB ids dropped from the pool in read_indices_list (None = off). exclude_info
        # records the effect for telemetry.
        self.exclude_pdb_ids = self._load_exclude_pdb_ids(
            kwargs.get("exclude_pdb_ids", None)
        )
        self.exclude_info = None
        # base_info resolution_filter {min, max}: rows outside [min, max] dropped in read_indices_list (max 0 = off)
        rf = kwargs.get("resolution_filter", None) or {}
        self.resolution_filter = (
            (float(rf["min"]), float(rf["max"]))
            if float(rf.get("max", 0) or 0) > 0
            else None
        )
        # Whitelist of mol types (one or more of {"rna", "dna", "protein", "ligand"}).
        # When non-empty, (1) indices CSV rows are filtered to those whose reference
        # entities are all in the allowed set, and (2) inside __getitem__ tokens
        # belonging to chains with a disallowed mol_type are dropped from the
        # loaded bioassembly before cropping. Default empty = no filter.
        _allowed = kwargs.get("allowed_mol_types", []) or []
        if hasattr(_allowed, "value"):
            _allowed = _allowed.value
        _allowed_set = set(str(x) for x in _allowed)
        # "No filter" iff empty or the full canonical set: short-circuit both paths below.
        _CANON_MOL_TYPES = {"rna", "dna", "protein", "ligand"}
        if _allowed_set == _CANON_MOL_TYPES or not _allowed_set:
            self.allowed_mol_types = set()
        else:
            self.allowed_mol_types = _allowed_set
        self.limits = kwargs.get(
            "limits", -1
        )  # Limit number of indices rows, mainly for test

        self.error_dir = kwargs.get("error_dir", None)
        if self.error_dir is not None:
            os.makedirs(self.error_dir, exist_ok=True)

        self.msa_featurizer = msa_featurizer
        self.template_featurizer = template_featurizer

        # Whether __getitem__ should surface the cropped atom/token arrays into
        # the returned dict. Set True for test datasets so downstream code in
        # train_rna.py can save predicted structures and populate the wandb
        # eval-table (gated by dict["cropped_atom_array"] presence).
        self.return_atom_token_array = kwargs.get("return_atom_token_array", False)

        # Training-input strip (base_info strip_ligand_codes_tsv / ion_whitelist_tsv / whitelist_keep_prob; all off by
        # default): see _load_strip_config and _strip_ligands. Loaded before the pool, which drops units anchored on a
        # stripped chain.
        (
            self.strip_codes,
            self.ion_whitelist,
            self.whitelist_keep_prob,
            self.ion_whitelist_sha256,
        ) = self._load_strip_config(kwargs)
        self.ion_whitelist_manifest = self._load_whitelist_manifest(
            kwargs.get("ion_whitelist_tsv", None)
        )
        # Eval-side strip (base_info eval_strip_ion_codes_tsv, set by a union test set): every action-strip code of the
        # training strip list (single-atom ions, crystallization aids, additives), dropped from input and ground
        # truth alike, except a residue bonded to a kept molecule (as training).
        # Training's ion whitelist does not apply: eval drops every ion. None = keep everything.
        self.eval_strip_ion_codes = self._load_eval_ion_codes(
            kwargs.get("eval_strip_ion_codes_tsv", None)
        )
        self.last_strip_info = None

        # Read data
        self.indices_list = self.read_indices_list(indices_fpath)
        if self.ion_whitelist_manifest is not None:
            self._check_whitelist_pkls()
        # template_gt_floor (training): the declared template dirs must carry the GT columns for this pool, checked
        # here instead of failing at draw time. Featurizers without the method (Protenix's) have no floor.
        check_gt_floor = getattr(self.template_featurizer, "check_gt_floor_pool", None)
        if check_gt_floor is not None:
            check_gt_floor(self.indices_list)

    def _load_eval_ion_codes(self, codes_tsv) -> Optional[frozenset]:
        """Residue names with action strip in configs/resources/ligand_strip_codes.tsv (every class), or None."""
        if not codes_tsv:
            return None
        df = pd.read_csv(codes_tsv, sep="\t", dtype=str, keep_default_na=False)
        codes = frozenset(df.code[df.action == "strip"])
        if not (codes & frozenset(df.code[df["class"] == "single_atom_ion"])):
            raise ValueError(
                f"[{self.name}] {codes_tsv}: no single_atom_ion strip rows"
            )
        return codes

    def _load_strip_config(self, kwargs) -> tuple:
        """base_info strip_ligand_codes_tsv (configs/resources/ligand_strip_codes.tsv: code, action strip|keep),
        ion_whitelist_tsv (one file per cell and pkl revision, e.g. $NUCLEO_DATA_ROOT/train_pdb/ion_whitelist.tsv; per
        kept instance pdb_id, chain_id, res_id, code, partner_residues, pkl_sha256) and whitelist_keep_prob (default
        0.5). Training sets only. Returns (strip codes, {pdb_id: {(chain_id, res_id, code): {(chain_id, res_id) of the
        residues holding the ion}}}, keep prob, {pdb_id: pkl sha256}) or Nones."""
        codes_tsv = kwargs.get("strip_ligand_codes_tsv", None)
        wl_tsv = kwargs.get("ion_whitelist_tsv", None)
        prob = kwargs.get("whitelist_keep_prob", None)
        if not codes_tsv:
            if wl_tsv or prob is not None:
                raise ValueError(
                    f"[{self.name}] ion_whitelist_tsv / whitelist_keep_prob need strip_ligand_codes_tsv"
                )
            return None, None, None, None
        if self.group_by_pdb_id or self.find_eval_chain_interface or self.find_pocket:
            raise ValueError(
                f"[{self.name}] strip_ligand_codes_tsv is for training sets only (eval ground truth is never "
                f"stripped)"
            )
        if self.use_reference_chains_only:
            raise ValueError(
                f"[{self.name}] strip_ligand_codes_tsv is not supported with use_reference_chains_only (it "
                f"drops chains after the strip, so a kept ion could lose its partner residues)"
            )
        if not os.path.isfile(codes_tsv):
            raise FileNotFoundError(
                f"[{self.name}] declared strip_ligand_codes_tsv not found: {codes_tsv}"
            )
        df = pd.read_csv(codes_tsv, sep="\t", dtype=str, keep_default_na=False)
        if not {"code", "action"} <= set(df.columns):
            raise ValueError(
                f"{codes_tsv} needs columns code, action; has {list(df.columns)}"
            )
        if df.code.duplicated().any() or not set(df.action) <= {"strip", "keep"}:
            raise ValueError(
                f"{codes_tsv}: duplicate codes or an action other than strip / keep"
            )
        codes = frozenset(df.code[df.action == "strip"])
        if not codes:
            raise ValueError(f"{codes_tsv}: no strip rows")
        whitelist, wl_sha = {}, {}
        if wl_tsv:
            if not os.path.isfile(wl_tsv):
                raise FileNotFoundError(
                    f"[{self.name}] declared ion_whitelist_tsv not found: {wl_tsv}"
                )
            wl = pd.read_csv(wl_tsv, sep="\t", dtype=str, keep_default_na=False)
            need = [
                "pdb_id",
                "chain_id",
                "res_id",
                "code",
                "partner_residues",
                "pkl_sha256",
            ]
            if not set(need) <= set(wl.columns):
                raise ValueError(
                    f"{wl_tsv} needs columns {', '.join(need)}; has {list(wl.columns)}"
                )
            if not set(wl.code) <= codes:
                raise ValueError(
                    f"{wl_tsv}: whitelisted codes {sorted(set(wl.code) - codes)} are not strip codes"
                )
            if wl.duplicated(["pdb_id", "chain_id", "res_id", "code"]).any():
                raise ValueError(f"{wl_tsv}: duplicate instances")
            if (wl.partner_residues == "").any() or (wl.pkl_sha256 == "").any():
                raise ValueError(
                    f"{wl_tsv}: rows without partner_residues or pkl_sha256"
                )
            n_sha = wl.groupby(wl.pdb_id.str.lower()).pkl_sha256.nunique()
            if (n_sha != 1).any():
                raise ValueError(
                    f"{wl_tsv}: entries with more than one pkl_sha256: {sorted(n_sha.index[n_sha != 1])[:5]}"
                )
            for p, c, r, n, pr, h in zip(
                wl.pdb_id.str.lower(),
                wl.chain_id,
                wl.res_id.astype(int),
                wl.code,
                wl.partner_residues,
                wl.pkl_sha256,
            ):
                whitelist.setdefault(p, {})[(c, r, n)] = frozenset(
                    (x.rsplit(":", 1)[0], int(x.rsplit(":", 1)[1]))
                    for x in pr.split(",")
                )
                wl_sha[p] = h
            prob = 0.5 if prob is None else float(prob)
            if not 0.0 <= prob <= 1.0:
                raise ValueError(
                    f"[{self.name}] whitelist_keep_prob={prob} outside [0, 1]"
                )
        elif prob is not None:
            raise ValueError(
                f"[{self.name}] whitelist_keep_prob needs ion_whitelist_tsv"
            )
        logger.info(
            f"[{self.name}] strip_ligand_codes: {len(codes)} codes from {codes_tsv}; whitelist "
            f"{sum(len(v) for v in whitelist.values())} instances in {len(whitelist)} entries, keep prob {prob}"
        )
        return codes, whitelist, prob, wl_sha

    def _load_whitelist_manifest(self, wl_tsv) -> Optional[dict]:
        """{pdb_id: sha256} of every pkl ion_whitelist.py scanned to build wl_tsv (whitelist_manifest_path), or None
        without a whitelist. Required with one: _check_whitelist_pkls refuses a pool pkl the whitelist never judged."""
        if not wl_tsv:
            return None
        mf = whitelist_manifest_path(wl_tsv)
        if not os.path.isfile(mf):
            raise FileNotFoundError(
                f"[{self.name}] ion_whitelist_tsv {wl_tsv} has no manifest {mf} (ion_whitelist.py "
                f"writes it beside the whitelist: every pkl it scanned)"
            )
        df = pd.read_csv(mf, sep="\t", dtype=str, keep_default_na=False)
        if not {"pdb_id", "sha256"} <= set(df.columns):
            raise ValueError(
                f"{mf} needs columns pdb_id, sha256; has {list(df.columns)}"
            )
        ids = df.pdb_id.str.lower()
        if ids.duplicated().any() or (df.sha256 == "").any():
            raise ValueError(f"{mf}: duplicate pdb_id or rows without sha256")
        return dict(zip(ids, df.sha256))

    def _check_whitelist_pkls(self) -> None:
        """Init-time check that ion_whitelist_tsv was built on the pkls this dataset reads, so a config or data mismatch
        fails the run here instead of being resampled away at draw time: every whitelisted entry has a pkl in
        bioassembly_dict_dir (a whitelist of another cell or pkl set fails); every pool entry is in the whitelist's
        manifest with its pkl's sha256 (a pkl added or rebuilt after the whitelist could hold an ion the whitelist never
        judged, whitelisted or not); and every whitelisted pool entry has the whitelist's pkl_sha256. Every pool pkl is
        hashed."""
        if not self.bioassembly_dict_dir:
            raise ValueError(
                f"[{self.name}] ion_whitelist_tsv needs bioassembly_dict_dir"
            )

        def path(p):
            return os.path.join(self.bioassembly_dict_dir, p + ".pkl.gz")

        missing = sorted(
            p for p in self.ion_whitelist_sha256 if not os.path.isfile(path(p))
        )
        if missing:
            raise ValueError(
                f"[{self.name}] {len(missing)} whitelisted entries have no pkl in {self.bioassembly_dict_dir} "
                f"(a whitelist built for another cell / pkl set?): {missing[:5]}"
            )
        pool = sorted(set(self.indices_list.pdb_id.str.lower()))
        unscanned = [p for p in pool if p not in self.ion_whitelist_manifest]
        if unscanned:
            raise ValueError(
                f"[{self.name}] {len(unscanned)} of {len(pool)} pool entries are not in the whitelist manifest "
                f"(ion_whitelist.py never scanned their pkls: regenerate the whitelist on this pkl set): "
                f"{unscanned[:5]}"
            )
        changed, bad = [], []
        for p in pool:
            h = hashlib.sha256()
            with open(path(p), "rb") as fh:
                for b in iter(lambda: fh.read(1 << 20), b""):
                    h.update(b)
            if h.hexdigest() != self.ion_whitelist_manifest[p]:
                changed.append(p)
            elif (
                p in self.ion_whitelist_sha256
                and h.hexdigest() != self.ion_whitelist_sha256[p]
            ):
                bad.append(p)
        if changed:
            raise ValueError(
                f"[{self.name}] {len(changed)} of {len(pool)} pool entries have a pkl whose sha256 differs from "
                f"the whitelist manifest (rebuilt after the whitelist: regenerate the whitelist on these "
                f"pkls): {changed[:5]}"
            )
        n_wl = sum(p in self.ion_whitelist_sha256 for p in pool)
        if bad:
            raise ValueError(
                f"[{self.name}] {len(bad)} of {n_wl} whitelisted pool entries have a pkl whose sha256 "
                f"differs from ion_whitelist_tsv's pkl_sha256 (regenerate the whitelist on these pkls): "
                f"{bad[:5]}"
            )
        logger.info(
            f"[{self.name}] ion whitelist matches the pkls: {len(self.ion_whitelist_sha256)} entries present; "
            f"{len(pool)} pool entries ({n_wl} whitelisted) in the manifest with the recorded sha256"
        )

    def _load_exclude_pdb_ids(self, value) -> Optional[frozenset]:
        """base_info exclude_pdb_ids: a list (CLI: a comma list) of PDB ids and / or paths to id files (an item with a
        '/' is a path: one or more ids per line, '#' starts a comment), or one path string. Case-insensitive. Returns
        the lower-case ids, or None when empty. A declared file that does not exist raises."""
        if value is None:
            return None
        if hasattr(value, "value"):
            value = value.value
        items = [value] if isinstance(value, str) else list(value)
        ids = []
        for item in (str(x).strip() for x in items):
            if "/" not in item:
                ids.append(item)
                continue
            if not os.path.isfile(item):
                raise FileNotFoundError(
                    f"[{self.name}] exclude_pdb_ids file not found: {item}"
                )
            with open(item) as fh:
                for line in fh:
                    ids.extend(line.split("#", 1)[0].split())
        ids = frozenset(x.lower() for x in ids if x)
        return ids or None

    def _apply_exclude_pdb_ids(self, indices_list: pd.DataFrame) -> pd.DataFrame:
        """Drop every row of an excluded PDB (read_indices_list, after the pdb_list filter, so before any weight is
        computed). Logs the rows / PDBs removed and warns with every id that is not in this cell's pool."""
        pdb = indices_list["pdb_id"].astype(str).str.lower()
        hit = pdb.isin(self.exclude_pdb_ids)
        removed = sorted(set(pdb[hit]))
        absent = sorted(self.exclude_pdb_ids - set(pdb))
        self.exclude_info = {
            "requested": sorted(self.exclude_pdb_ids),
            "removed_pdbs": removed,
            "removed_rows": int(hit.sum()),
            "not_in_pool": absent,
        }
        logger.info(
            f"[{self.name}] [exclude_pdb_ids] removed {int(hit.sum())} rows / {len(removed)} PDBs "
            f"{[p.upper() for p in removed]}; #Rows: {len(indices_list)} -> {int((~hit).sum())}"
        )
        if absent:
            logger.warning(
                f"[{self.name}] [exclude_pdb_ids] {len(absent)} of {len(self.exclude_pdb_ids)} ids are not in "
                f"this cell's pool (nothing removed for them): {[p.upper() for p in absent]}"
            )
        return indices_list[~hit]

    @staticmethod
    def read_pdb_list(pdb_list: Union[list, str]) -> Optional[list]:
        """
        Reads a list of PDB IDs from a file or directly from a list.

        Args:
            pdb_list: A list of PDB IDs or a file path containing PDB IDs.

        Returns:
            A list of PDB IDs if the input is valid, otherwise None.
        """
        if pdb_list is None:
            return None

        if isinstance(pdb_list, list):
            return pdb_list

        with open(pdb_list, "r") as f:
            pdb_filter_list = []
            for l in f.readlines():
                l = l.strip()
                if l:
                    pdb_filter_list.append(l)
        return pdb_filter_list

    def read_indices_list(self, indices_fpath: Union[str, Path]) -> pd.DataFrame:
        """
        Reads and processes a list of indices from a CSV file.

        Args:
            indices_fpath: Path to the CSV file containing the indices.

        Returns:
            A DataFrame containing the processed indices.
        """
        indices_list = read_indices_csv(indices_fpath)
        num_data = len(indices_list)
        logger.info(f"#Rows in indices list: {num_data}")
        # Filter by pdb_list (case-insensitive: a train_pdb_ids.txt may be
        # uppercase while the indices CSV uses lowercase pdb_id strings; we
        # normalize both sides so the filter isn't silently empty).
        if self.pdb_list is not None:
            pdb_filter_list = {
                p.lower() for p in self.read_pdb_list(pdb_list=self.pdb_list)
            }
            indices_list = indices_list[
                indices_list["pdb_id"].str.lower().isin(pdb_filter_list)
            ]
            logger.info(f"[filtered by pdb_list] #Rows: {len(indices_list)}")
        if getattr(self, "exclude_pdb_ids", None):
            indices_list = self._apply_exclude_pdb_ids(indices_list)
        always = (
            indices_list["pdb_id"].astype(str).str.lower().isin(ALWAYS_EXCLUDE_PDB_IDS)
        )
        if always.any():
            gone = sorted(set(indices_list["pdb_id"].astype(str).str.upper()[always]))
            logger.info(
                f"[{self.name}] [ALWAYS_EXCLUDE_PDB_IDS] removed {int(always.sum())} rows / {gone}"
            )
            indices_list = indices_list[~always]
        if getattr(self, "resolution_filter", None):
            lo, hi = self.resolution_filter
            res = pd.to_numeric(indices_list["resolution"], errors="coerce")
            keep = (res >= lo) & (res <= hi)
            logger.info(
                f"[{self.name}] [resolution_filter {lo}-{hi}] removed {int((~keep).sum())} rows / "
                f"{indices_list.loc[~keep, 'pdb_id'].nunique()} PDBs; #Rows: {len(indices_list)} -> {int(keep.sum())}"
            )
            indices_list = indices_list[keep]

        # Filter by max_n_token
        if self.max_n_token > 0:
            valid_mask = indices_list["num_tokens"].astype(int) <= self.max_n_token
            removed_list = indices_list[~valid_mask]
            indices_list = indices_list[valid_mask]
            logger.info(f"[removed] #Rows: {len(removed_list)}")
            logger.info(f"[removed] #PDB: {removed_list['pdb_id'].nunique()}")
            logger.info(
                f"[filtered by n_token ({self.max_n_token})] #Rows: {len(indices_list)}"
            )

        if self.min_n_token > 0:
            valid_mask = indices_list["num_tokens"].astype(int) >= self.min_n_token
            removed_list = indices_list[~valid_mask]
            indices_list = indices_list[valid_mask]
            logger.info(f"[removed] #Rows: {len(removed_list)}")
            logger.info(f"[removed] #PDB: {removed_list['pdb_id'].nunique()}")
            logger.info(
                f"[filtered by min_n_token ({self.min_n_token})] #Rows: {len(indices_list)}"
            )

        if getattr(self, "hybrid_anchor_min_ribo_frac", None) is not None:
            self.hybrid_ribo_frac = self._hybrid_ribo_fractions(indices_list)

        # RNA-anchor filter: keep only sample units (chain or interface) with
        # >=1 RNA chain. Drops standalone protein/ion/ligand/DNA chains and pure
        # non-RNA interfaces AS ANCHORS, while leaving the full atom array intact
        # (kept as co-fold context): unlike allowed_mol_types, which strips
        # atoms. RNA = {rna, modified_rna, dna_rna_hybrid}; sub_mol_*_type is the
        # only column that distinguishes RNA from DNA.
        #
        # ALSO drop rna-ion interfaces. Ions are NOT stripped from most crops:
        # remove_metal acts only in ContiguousCropping (method weight 0.2); the
        # spatial crops keep ions as co-fold context. The drop is still right: when
        # the assembly fits in crop_size every crop takes the whole assembly, so an
        # rna-ion unit is an exact duplicate of the RNA chain's draw; above that it
        # re-centres crops on ion sites. Either way it oversamples ion-rich RNAs by
        # their ion count, and the RNA is already covered by its intra_rna chain row.
        if getattr(self, "require_rna_anchor", False):
            _RNA = {"rna", "modified_rna", "dna_rna_hybrid"}
            before = len(indices_list)
            has_rna = indices_list["sub_mol_1_type"].isin(_RNA) | indices_list[
                "sub_mol_2_type"
            ].isin(_RNA)
            is_rna_ion = (indices_list["type"] == "interface") & (
                (
                    (indices_list["mol_1_type"] == "nuc")
                    & (indices_list["mol_2_type"] == "ions")
                )
                | (
                    (indices_list["mol_1_type"] == "ions")
                    & (indices_list["mol_2_type"] == "nuc")
                )
            )
            # hybrid_anchor_min_ribo_frac: a dna_rna_hybrid chain below the ribonucleotide share is not an RNA anchor
            if getattr(self, "hybrid_anchor_min_ribo_frac", None) is not None:
                has_rna_hyb = self._rna_anchor_mask(
                    indices_list, 1
                ) | self._rna_anchor_mask(indices_list, 2)
                gone = has_rna & ~has_rna_hyb & ~is_rna_ion
                self.hybrid_anchor_info["dropped_rows"] = int(gone.sum())
                self.hybrid_anchor_info["dropped_pdbs"] = sorted(
                    set(indices_list.loc[gone, "pdb_id"].astype(str))
                )
                logger.info(
                    f"[hybrid_anchor_min_ribo_frac] dropping {int(gone.sum())} units whose only RNA is a hybrid "
                    f"chain below {self.hybrid_anchor_min_ribo_frac} ribonucleotides: "
                    f"{[p.upper() for p in self.hybrid_anchor_info['dropped_pdbs']]}"
                )
                has_rna = has_rna_hyb
            keep = has_rna & ~is_rna_ion
            # drop_aid_ligand_anchors (base_info; off by default): also drop RNA-ligand
            # units whose ligand is a phasing aid (NCO, IRI) or an AF3 excluded ligand. As
            # with rna-ion units, each bound copy adds a draw of the same RNA, not a fold.
            if getattr(self, "drop_aid_ligand_anchors", False):
                is_aid = (indices_list["type"] == "interface") & (
                    (
                        (indices_list["mol_1_type"] == "ligand")
                        & (
                            indices_list["cluster_1_id"].isin(AID_LIGAND_CODES)
                            | (indices_list["sub_mol_1_type"] == "excluded_ligand")
                        )
                    )
                    | (
                        (indices_list["mol_2_type"] == "ligand")
                        & (
                            indices_list["cluster_2_id"].isin(AID_LIGAND_CODES)
                            | (indices_list["sub_mol_2_type"] == "excluded_ligand")
                        )
                    )
                )
                logger.info(
                    f"[drop_aid_ligand_anchors] dropping {int((keep & is_aid).sum())} aid-ligand units"
                )
                keep &= ~is_aid
            indices_list = indices_list[keep].reset_index(drop=True)
            logger.info(
                f"[require_rna_anchor] #Rows: {before} -> {len(indices_list)} "
                f"(RNA-containing units; rna-ion interfaces dropped)"
            )

        # strip_ligand_codes_tsv: drop units anchored on a ligand / ion chain whose codes (cluster id, '_'-joined CCD
        # codes) are all strip codes. The strip removes that chain before cropping, whitelisted instances included in
        # the draws whose coin strips them; ions never anchor under require_rna_anchor anyway.
        strip_codes = getattr(self, "strip_codes", None)
        if strip_codes:

            def _gone(mol, cl):
                return mol.isin(["ligand", "ions"]) & cl.map(
                    lambda c: isinstance(c, str)
                    and c != ""
                    and all(x in strip_codes for x in c.split("_"))
                )

            gone = _gone(indices_list["mol_1_type"], indices_list["cluster_1_id"]) | (
                (indices_list["type"] != "chain")
                & _gone(indices_list["mol_2_type"], indices_list["cluster_2_id"])
            )
            logger.info(
                f"[strip_ligand_codes] dropping {int(gone.sum())} units anchored on a stripped chain; "
                f"#Rows: {len(indices_list)} -> {int((~gone).sum())}"
            )
            indices_list = indices_list[~gone].reset_index(drop=True)

        # Filter by allowed_mol_types (chain-level ablation).
        # Maps CSV mol_*_type / sub_mol_*_type vocabulary onto the atom_array.mol_type
        # vocabulary ({"protein", "rna", "dna", "ligand"}). Intra-chain rows
        # (mol_2_type NaN) only need mol_1 to pass. Hybrid chains
        # (sub_mol = "dna_rna_hybrid") require BOTH "rna" and "dna" in allowed.
        if self.allowed_mol_types:
            _SUB_TO_ATOM = {
                "prot": "protein",
                "modified_prot": "protein",
                "glycosylation_prot": "protein",
                "rna": "rna",
                "modified_rna": "rna",
                "dna": "dna",
                "ions": "ligand",
                "ligand": "ligand",
                "non_bonded_ligand": "ligand",
                "bonded_ligand": "ligand",
                "excluded_ligand": "ligand",
                "glycans": "ligand",
            }
            _MOL_TO_ATOM = {
                "prot": "protein",
                "ions": "ligand",
                "ligand": "ligand",
                # "nuc" is ambiguous (rna/dna/hybrid): fall back to sub
            }

            def _row_ok(row):
                def effective_ok(mol, sub):
                    mol = ("" if mol is None else str(mol)).lower()
                    sub = ("" if sub is None else str(sub)).lower()
                    if mol in ("", "nan", "none"):
                        return None  # intra-chain (only for mol_2)
                    if sub == "dna_rna_hybrid":
                        # Hybrid passes only if both RNA and DNA are allowed.
                        return {"rna", "dna"}.issubset(self.allowed_mol_types)
                    mapped = _SUB_TO_ATOM.get(sub) or _MOL_TO_ATOM.get(mol)
                    if mapped is None:
                        return False  # unknown vocab → reject conservatively
                    return mapped in self.allowed_mol_types

                t1 = effective_ok(row.get("mol_1_type"), row.get("sub_mol_1_type"))
                if t1 is False or t1 is None:
                    return False
                t2 = effective_ok(row.get("mol_2_type"), row.get("sub_mol_2_type"))
                if t2 is None:  # intra-chain row
                    return True
                return t2 is True

            before = len(indices_list)
            valid_mask = indices_list.apply(_row_ok, axis=1)
            indices_list = indices_list[valid_mask].reset_index(drop=True)
            logger.info(
                f"[allowed_mol_types={sorted(self.allowed_mol_types)}] "
                f"#Rows: {before} -> {len(indices_list)}"
            )

        # Filter by exclusion_dict
        for col_name, exclusion_list in self.exclusion_dict.items():
            cols = col_name.split("|")
            exclusion_set = {tuple(excl.split("|")) for excl in exclusion_list}

            def is_valid(row):
                return tuple(row[col] for col in cols) not in exclusion_set

            valid_mask = indices_list.apply(is_valid, axis=1)
            indices_list = indices_list[valid_mask].reset_index(drop=True)
            logger.info(
                f"[Excluded by {col_name} -- {exclusion_list}] #Rows: {len(indices_list)}"
            )
        self.print_data_stats(indices_list)

        # Group by pdb_id
        # A list of dataframe. Each contains one pdb with multiple rows.
        if self.group_by_pdb_id:
            indices_list = [
                df.reset_index() for _, df in indices_list.groupby("pdb_id", sort=True)
            ]

        if self.sort_by_n_token:
            # Sort the dataset in a descending order, so that if OOM it will raise Error at an early stage.
            if self.group_by_pdb_id:
                indices_list = sorted(
                    indices_list,
                    key=lambda df: int(df["num_tokens"].iloc[0]),
                    reverse=True,
                )
            else:
                indices_list = indices_list.sort_values(
                    by="num_tokens", key=lambda x: x.astype(int), ascending=False
                ).reset_index(drop=True)

        if self.find_eval_chain_interface:
            # Remove data that does not contain eval_type in the EvaluationChainInterface list
            if self.group_by_pdb_id:
                indices_list = [
                    df
                    for df in indices_list
                    if len(
                        set(df["eval_type"].to_list()).intersection(
                            set(EvaluationChainInterface)
                        )
                    )
                    > 0
                ]
            else:
                indices_list = indices_list[
                    indices_list["eval_type"].apply(
                        lambda x: x in EvaluationChainInterface
                    )
                ]
        if self.limits > 0 and len(indices_list) > self.limits:
            logger.info(
                f"Limit indices list size from {len(indices_list)} to {self.limits}"
            )
            indices_list = indices_list[: self.limits]
        return indices_list

    def _hybrid_ribo_fractions(self, indices_list: pd.DataFrame) -> dict:
        """{(pdb_id, chain_id): share of residues with an O2' atom} for every dna_rna_hybrid chain of the rows (the pool
        before the anchor rule), read from the pkls (residues = res_id of the chain, resolved or not). Records
        hybrid_anchor_info."""
        pairs = set()
        for k in (1, 2):
            m = indices_list[f"sub_mol_{k}_type"] == "dna_rna_hybrid"
            pairs |= set(
                zip(
                    indices_list.loc[m, "pdb_id"].astype(str),
                    indices_list.loc[m, f"chain_{k}_id"].astype(str),
                )
            )
        out = {}
        for pdb in sorted({p for p, _ in pairs}):
            aa = DataPipeline.get_data_bioassembly(
                os.path.join(self.bioassembly_dict_dir, pdb + ".pkl.gz")
            )["atom_array"]
            for _, c in sorted(x for x in pairs if x[0] == pdb):
                m = aa.chain_id == c
                n = len(np.unique(aa.res_id[m]))
                if n == 0:
                    raise ValueError(
                        f"[{self.name}] hybrid chain {pdb}:{c} of the indices is not in its pkl"
                    )
                out[(pdb, c)] = (
                    len(np.unique(aa.res_id[m & (aa.atom_name == "O2'")])) / n
                )
        thr = self.hybrid_anchor_min_ribo_frac
        below = sorted((p, c, round(f, 4)) for (p, c), f in out.items() if f < thr)
        self.hybrid_anchor_info = {
            "hybrid_chains": len(out),
            "hybrid_pdbs": len({p for p, _ in out}),
            "below": below,
            "dropped_rows": 0,
            "dropped_pdbs": [],
        }
        logger.info(
            f"[hybrid_anchor_min_ribo_frac] {len(out)} dna_rna_hybrid chains in "
            f"{self.hybrid_anchor_info['hybrid_pdbs']} PDBs; {len(below)} below {thr} ribonucleotides: "
            f"{[f'{p.upper()}:{c}={f}' for p, c, f in below]}"
        )
        return out

    def _hybrid_is_rna(self, pdb_id, chain_id) -> bool:
        """A dna_rna_hybrid chain counts as RNA: always without hybrid_anchor_min_ribo_frac, else at that share."""
        thr = getattr(self, "hybrid_anchor_min_ribo_frac", None)
        if thr is None:
            return True
        frac = self.hybrid_ribo_frac.get((str(pdb_id), str(chain_id)))
        if frac is None:
            raise DataContractError(
                f"[{self.name}] hybrid chain {pdb_id}:{chain_id} has no ribonucleotide share "
                f"(_hybrid_ribo_fractions covers the pool's hybrid chains only)"
            )
        return frac >= thr

    def _rna_anchor_mask(self, indices_list: pd.DataFrame, k: int) -> pd.Series:
        """Rows whose chain k is an RNA anchor: rna / modified_rna, or a dna_rna_hybrid chain _hybrid_is_rna."""
        sub = indices_list[f"sub_mol_{k}_type"]
        hyb = sub == "dna_rna_hybrid"
        ok = pd.Series(
            [
                self._hybrid_is_rna(p, c)
                for p, c in zip(
                    indices_list.loc[hyb, "pdb_id"],
                    indices_list.loc[hyb, f"chain_{k}_id"],
                )
            ],
            index=indices_list.index[hyb],
            dtype=bool,
        )
        return sub.isin(["rna", "modified_rna"]) | ok.reindex(
            indices_list.index, fill_value=False
        )

    def _rna_anchor_chain_ids(self, sample_indice: pd.Series) -> list:
        """chain_id of the unit's RNA anchor chains (rna_anchored_crop): rna / modified_rna, or a hybrid _hybrid_is_rna."""
        out = []
        for k in (1,) if sample_indice.type == "chain" else (1, 2):
            c, sub = sample_indice[f"chain_{k}_id"], sample_indice[f"sub_mol_{k}_type"]
            if sub in ("rna", "modified_rna") or (
                sub == "dna_rna_hybrid" and self._hybrid_is_rna(sample_indice.pdb_id, c)
            ):
                out.append(c)
        return out

    def print_data_stats(self, df: pd.DataFrame) -> None:
        """
        Prints statistics about the dataset, including the distribution of molecular group types.

        Args:
            df: A DataFrame containing the indices list.
        """
        if self.name:
            logger.info("-" * 10 + f" Dataset {self.name}" + "-" * 10)
        df["mol_group_type"] = df.apply(
            lambda row: "_".join(
                sorted(
                    [
                        str(row["mol_1_type"]),
                        str(row["mol_2_type"]).replace("nan", "intra"),
                    ]
                )
            ),
            axis=1,
        )

        group_size_dict = dict(df["mol_group_type"].value_counts())
        for i, n_i in group_size_dict.items():
            logger.info(f"{i}: {n_i}/{len(df)}({round(n_i*100/len(df), 2)}%)")

        logger.info("-" * 30)
        if "cluster_id" in df.columns:
            n_cluster = df["cluster_id"].nunique()
            for i in group_size_dict:
                n_i = df[df["mol_group_type"] == i]["cluster_id"].nunique()
                logger.info(f"{i}: {n_i}/{n_cluster}({round(n_i*100/n_cluster, 2)}%)")
            logger.info("-" * 30)

        logger.info(f"Final pdb ids: {len(set(df.pdb_id.tolist()))}")
        logger.info("-" * 30)

    def __len__(self) -> int:
        return len(self.indices_list)

    def save_error_data(self, idx: int, error_message: str) -> None:
        """
        Saves the error data for a specific index to a JSON file in the error directory.

        Args:
            idx: The index of the data sample that caused the error.
            error_message: The error message to be saved.
        """
        if self.error_dir is not None:
            sample_indice = self._get_sample_indice(idx=idx)
            data = sample_indice.to_dict()
            data["error"] = error_message

            filename = f"{sample_indice.pdb_id}-{sample_indice.chain_1_id}-{sample_indice.chain_2_id}.json"
            fpath = os.path.join(self.error_dir, filename)
            if not os.path.exists(fpath):
                with open(fpath, "w") as f:
                    json.dump(data, f)

    def __getitem__(self, idx: int):
        """
        Retrieves a data sample by processing the given index.
        If an error occurs, it attempts to handle it by either saving the error data or randomly sampling another index.
        A DataContractError (a code / config / data bug, never a bad sample) is re-raised, never resampled.

        Args:
            idx: The index of the data sample to retrieve.

        Returns:
            A dictionary containing the processed data sample.
        """
        # Try at most 10 times
        for _ in range(10):
            try:
                data = self.process_one(
                    idx, return_atom_token_array=self.return_atom_token_array
                )
                return data
            except DataContractError:
                raise
            except Exception as e:
                error_message = f"{e} at idx {idx}:\n{traceback.format_exc()}"
                self.save_error_data(idx, error_message)

                if self.random_sample_if_failed:
                    logger.exception(f"[skip data {idx}] {error_message}")
                    # Random sample an index
                    idx = random.choice(range(len(self.indices_list)))
                    continue
                else:
                    raise Exception(e)
        return data

    def _get_bioassembly_data(
        self, idx: int
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        sample_indice = self._get_sample_indice(idx=idx)
        if self.bioassembly_dict_dir is not None:
            bioassembly_dict_fpath = os.path.join(
                self.bioassembly_dict_dir, sample_indice.pdb_id + ".pkl.gz"
            )
        else:
            bioassembly_dict_fpath = None

        bioassembly_dict = DataPipeline.get_data_bioassembly(
            bioassembly_dict_fpath=bioassembly_dict_fpath
        )
        bioassembly_dict["pdb_id"] = sample_indice.pdb_id
        return sample_indice, bioassembly_dict, bioassembly_dict_fpath

    @staticmethod
    def _reassign_atom_array_chain_id(atom_array: AtomArray):
        """
        Renumber `asym_id_int`, `entity_id_int` and `sym_id_int` independently to contiguous, zero-based ids, since
        filtering can leave gaps in a stored AtomArray (e.g. asym_id_int [0, 1, ..., 18, 20] -> [0, 1, ..., 18, 19]).
        """

        def _get_contiguous_array(array):
            array_uniq = np.sort(np.unique(array))
            map_dict = {i: idx for idx, i in enumerate(array_uniq)}
            new_array = np.vectorize(map_dict.get)(array)
            return new_array

        atom_array.asym_id_int = _get_contiguous_array(atom_array.asym_id_int)
        atom_array.entity_id_int = _get_contiguous_array(atom_array.entity_id_int)
        atom_array.sym_id_int = _get_contiguous_array(atom_array.sym_id_int)
        return atom_array

    @staticmethod
    def _shuffle_array_based_on_mol_id(token_array: TokenArray, atom_array: AtomArray):
        """
        Shuffle both token_array and atom_array.
        Atoms/tokens with the same mol_id will be shuffled as a integrated component.
        """

        # Get token mol_id
        centre_atom_indices = token_array.get_annotation("centre_atom_index")
        token_mol_id = atom_array[centre_atom_indices].mol_id

        # Get unique molecule IDs and shuffle them in place
        shuffled_mol_ids = np.unique(token_mol_id).copy()
        np.random.shuffle(shuffled_mol_ids)

        # Get shuffled token indices
        original_token_indices = np.arange(len(token_mol_id))
        shuffled_token_indices = []
        for mol_id in shuffled_mol_ids:
            mol_token_indices = original_token_indices[token_mol_id == mol_id]
            shuffled_token_indices.append(mol_token_indices)
        shuffled_token_indices = np.concatenate(shuffled_token_indices)

        # Get shuffled token and atom array
        # Use `CropData.select_by_token_indices` to shuffle safely
        (token_array, atom_array, _, _) = CropData.select_by_token_indices(
            token_array=token_array,
            atom_array=atom_array,
            selected_token_indices=shuffled_token_indices,
        )

        return token_array, atom_array

    @staticmethod
    def _assign_random_sym_id(atom_array: AtomArray):
        """
        Assign random sym_id for chains of the same entity_id
        e.g.
        when entity_id = 0
            sym_id_int = [0, 1, 2] -> random_sym_id_int = [2, 0, 1]
        when entity_id = 1
            sym_id_int = [0, 1, 2, 3] -> random_sym_id_int = [3, 0, 1, 2]
        """

        def _shuffle(x):
            x_unique = np.sort(np.unique(x))
            x_shuffled = x_unique.copy()
            np.random.shuffle(x_shuffled)  # shuffle in-place
            map_dict = dict(zip(x_unique, x_shuffled))
            new_x = np.vectorize(map_dict.get)(x)
            return new_x.copy()

        for entity_id in np.unique(atom_array.label_entity_id):
            mask = atom_array.label_entity_id == entity_id
            atom_array.sym_id_int[mask] = _shuffle(atom_array.sym_id_int[mask])
        return atom_array

    def process_one(
        self, idx: int, return_atom_token_array: bool = False
    ) -> dict[str, dict]:
        """
        Processes a single data sample by retrieving bioassembly data, applying various transformations, and cropping the data.
        It then extracts features and labels, and optionally returns the processed atom and token arrays.

        Args:
            idx: The index of the data sample to process.
            return_atom_token_array: Whether to return the processed atom and token arrays.

        Returns:
            A dict containing the input features, labels, basic_info and optionally the processed atom and token arrays.
        """

        (
            sample_indice,
            bioassembly_dict,
            bioassembly_dict_fpath,
        ) = self._get_bioassembly_data(idx=idx)

        # Chain-level mol-type ablation: drop tokens whose centre atom's mol_type
        # is not in allowed_mol_types. Leaves `sequences` / `entity_poly_type` /
        # `num_prot_chains` stale by design (same pattern as use_reference_chains_only);
        # downstream featurizers read atom_array / token_array, not those summaries.
        if self.allowed_mol_types:
            centre_atom_indices = bioassembly_dict["token_array"].get_annotation(
                "centre_atom_index"
            )
            token_mol_type = bioassembly_dict["atom_array"][
                centre_atom_indices
            ].mol_type
            keep = np.isin(token_mol_type, sorted(self.allowed_mol_types))
            if keep.sum() == 0:
                # Nothing to keep: propagate an empty sample and let the caller
                # handle retries / random fallback via random_sample_if_failed.
                raise ValueError(
                    f"[allowed_mol_types] no tokens survive filter for "
                    f"pdb_id={sample_indice.pdb_id}; allowed={sorted(self.allowed_mol_types)}"
                )
            if not keep.all():
                (
                    bioassembly_dict["token_array"],
                    bioassembly_dict["atom_array"],
                    _,
                    _,
                ) = CropData.select_by_token_indices(
                    token_array=bioassembly_dict["token_array"],
                    atom_array=bioassembly_dict["atom_array"],
                    selected_token_indices=np.arange(len(keep))[keep],
                )

        if self.eval_strip_ion_codes:
            atoms = bioassembly_dict["atom_array"]
            strip_atom = (atoms.mol_type == "ligand") & np.isin(
                atoms.res_name, sorted(self.eval_strip_ion_codes)
            )
            if strip_atom.any():
                strip_atom &= ~self._bonded_strip_keep(atoms, strip_atom)
            keep = ~strip_atom[
                bioassembly_dict["token_array"].get_annotation("centre_atom_index")
            ]
            if not keep.all():
                (
                    bioassembly_dict["token_array"],
                    bioassembly_dict["atom_array"],
                    _,
                    _,
                ) = CropData.select_by_token_indices(
                    token_array=bioassembly_dict["token_array"],
                    atom_array=bioassembly_dict["atom_array"],
                    selected_token_indices=np.arange(len(keep))[keep],
                )

        if self.strip_codes:
            self._strip_ligands(sample_indice, bioassembly_dict)

        if self.use_reference_chains_only:
            # Get the reference chains
            ref_chain_ids = [sample_indice.chain_1_id, sample_indice.chain_2_id]
            if sample_indice.type == "chain":
                ref_chain_ids.pop(-1)
            # Remove other chains from the bioassembly_dict
            # Remove them safely using the crop method
            token_centre_atom_indices = bioassembly_dict["token_array"].get_annotation(
                "centre_atom_index"
            )
            token_chain_id = bioassembly_dict["atom_array"][
                token_centre_atom_indices
            ].chain_id
            is_ref_chain = np.isin(token_chain_id, ref_chain_ids)
            (
                bioassembly_dict["token_array"],
                bioassembly_dict["atom_array"],
                _,
                _,
            ) = CropData.select_by_token_indices(
                token_array=bioassembly_dict["token_array"],
                atom_array=bioassembly_dict["atom_array"],
                selected_token_indices=np.arange(len(is_ref_chain))[is_ref_chain],
            )

        if self.shuffle_mols:
            (
                bioassembly_dict["token_array"],
                bioassembly_dict["atom_array"],
            ) = self._shuffle_array_based_on_mol_id(
                token_array=bioassembly_dict["token_array"],
                atom_array=bioassembly_dict["atom_array"],
            )

        if self.shuffle_sym_ids:
            bioassembly_dict["atom_array"] = self._assign_random_sym_id(
                bioassembly_dict["atom_array"]
            )

        if self.reassign_continuous_chain_ids:
            bioassembly_dict["atom_array"] = self._reassign_atom_array_chain_id(
                bioassembly_dict["atom_array"]
            )

        max_entity_mol_id = bioassembly_dict["atom_array"].entity_mol_id.max()

        # Crop
        (
            crop_method,
            cropped_token_array,
            cropped_atom_array,
            cropped_msa_features,
            cropped_template_features,
            reference_token_index,
        ) = self.crop(
            sample_indice=sample_indice,
            bioassembly_dict=bioassembly_dict,
            **self.cropping_configs,
        )

        feat, label, label_full = self.get_feature_and_label(
            idx=idx,
            token_array=cropped_token_array,
            atom_array=cropped_atom_array,
            msa_features=cropped_msa_features,
            template_features=cropped_template_features,
            full_atom_array=bioassembly_dict["atom_array"],
            is_spatial_crop="spatial" in crop_method.lower(),
            max_entity_mol_id=max_entity_mol_id,
        )

        # Basic info, e.g. dimension related items
        basic_info = {
            "pdb_id": (
                bioassembly_dict["pdb_id"]
                if self.is_distillation is False
                else sample_indice["pdb_id"]
            ),
            "N_asym": torch.tensor([len(torch.unique(feat["asym_id"]))]),
            "N_token": torch.tensor([feat["token_index"].shape[0]]),
            "N_atom": torch.tensor([feat["atom_to_token_idx"].shape[0]]),
            "N_msa": torch.tensor([feat["msa"].shape[0]]),
            "bioassembly_dict_fpath": bioassembly_dict_fpath,
            "N_msa_prot_pair": torch.tensor([feat["prot_pair_num_alignments"]]),
            "N_msa_prot_unpair": torch.tensor([feat["prot_unpair_num_alignments"]]),
            "N_msa_rna_pair": torch.tensor([feat["rna_pair_num_alignments"]]),
            "N_msa_rna_unpair": torch.tensor([feat["rna_unpair_num_alignments"]]),
        }

        for mol_type in ("protein", "ligand", "rna", "dna"):
            abbr = {"protein": "prot", "ligand": "lig"}
            abbr_type = abbr.get(mol_type, mol_type)
            mol_type_mask = feat[f"is_{mol_type}"].bool()
            n_atom = int(mol_type_mask.sum(dim=-1).item())
            n_token = len(torch.unique(feat["atom_to_token_idx"][mol_type_mask]))
            basic_info[f"N_{abbr_type}_atom"] = torch.tensor([n_atom])
            basic_info[f"N_{abbr_type}_token"] = torch.tensor([n_token])

        # Add chain level chain_id
        asymn_id_to_chain_id = {
            atom.asym_id_int: atom.chain_id for atom in cropped_atom_array
        }
        chain_id_list = [
            asymn_id_to_chain_id[asymn_id_int]
            for asymn_id_int in sorted(asymn_id_to_chain_id.keys())
        ]
        basic_info["chain_id"] = chain_id_list

        data = {
            "input_feature_dict": feat,
            "label_dict": label,
            "label_full_dict": label_full,
            "basic": basic_info,
        }

        if return_atom_token_array:
            data["cropped_atom_array"] = cropped_atom_array
            data["cropped_token_array"] = cropped_token_array
        return data

    def _strip_ligands(
        self, sample_indice: pd.Series, bioassembly_dict: dict[str, Any]
    ) -> None:
        """Remove strip-code ligand residues from the bioassembly before cropping (training inputs; the label is the same
        stripped array). Runs after the allowed_mol_types filter, on what survived it. A strip-code residue covalently
        part of a kept molecule stays (_bonded_strip_keep: a cap on a peptide, 5-bromo on a nucleotide, the polyamine
        tail of an antibiotic). A whitelisted instance can stay only while every one of its partner residues (the
        residues holding the ion: tetrad guanines, zinc-finger Cys / His, riboswitch site) is in the array, so a filter
        that removed them strips it. Those instances stay in a whitelist_keep_prob share of the draws, with ONE coin per
        draw for the whole entry, so a cooperative site (a G4 channel's cation column, the Mn riboswitch two-metal
        core, the F- / 3-metal cluster) is either complete or absent, never half-filled. Tokens go through
        CropData.select_by_token_indices, as for allowed_mol_types. A broken invariant raises StripInvariantError,
        which __getitem__ never resamples."""
        atom_array = bioassembly_dict["atom_array"]
        token_array = bioassembly_dict["token_array"]
        res_name = atom_array.res_name
        strip_atom = (atom_array.mol_type == "ligand") & np.isin(
            res_name, sorted(self.strip_codes)
        )
        info = {
            "pdb_id": str(sample_indice.pdb_id),
            "stripped_atoms": 0,
            "stripped_tokens": 0,
            "whitelist": 0,
            "whitelist_kept": None,
            "whitelist_partner_lost": 0,
            "bonded_kept": 0,
        }
        if strip_atom.any():
            bonded = self._bonded_strip_keep(atom_array, strip_atom)
            info["bonded_kept"] = int(bonded.sum())
            strip_atom &= ~bonded
        wl = (
            self.ion_whitelist.get(str(sample_indice.pdb_id).lower())
            if self.ion_whitelist
            else None
        )
        if wl:
            idx = np.where(strip_atom)[0]
            key = list(
                zip(
                    atom_array.chain_id[idx].tolist(),
                    atom_array.res_id[idx].tolist(),
                    res_name[idx].tolist(),
                )
            )
            hit = np.array([k in wl for k in key], dtype=bool)
            # the pkl matched the whitelist at init, and allowed_mol_types keeps every ligand or none
            expect = (
                len(wl)
                if not self.allowed_mol_types or "ligand" in self.allowed_mol_types
                else 0
            )
            if int(hit.sum()) != expect:
                raise StripInvariantError(
                    f"[strip_ligand_codes] {sample_indice.pdb_id}: {int(hit.sum())} of {len(wl)} whitelisted instances "
                    f"are strippable ligands of the array, expected {expect} (allowed_mol_types "
                    f"{sorted(self.allowed_mol_types) or 'all'}): {sorted(set(wl) - set(key))[:5]}"
                )
            residues = set(
                zip(atom_array.chain_id.tolist(), atom_array.res_id.tolist())
            )
            ok = np.array([k in wl and wl[k] <= residues for k in key], dtype=bool)
            info["whitelist"] = int(ok.sum())
            info["whitelist_partner_lost"] = int(hit.sum() - ok.sum())
            if ok.any():
                info["whitelist_kept"] = random.random() < self.whitelist_keep_prob
                if info["whitelist_kept"]:
                    strip_atom[idx[ok]] = False
        if strip_atom.any():
            centre = token_array.get_annotation("centre_atom_index")
            drop = strip_atom[centre]
            covered = np.zeros(len(atom_array), dtype=bool)
            for t in np.where(drop)[0]:
                covered[token_array.tokens[t].atom_indices] = True
            if not np.array_equal(covered, strip_atom):
                raise StripInvariantError(
                    f"[strip_ligand_codes] {sample_indice.pdb_id}: stripped atoms and tokens disagree"
                )
            if drop.all():
                raise StripInvariantError(
                    f"[strip_ligand_codes] no tokens survive for pdb_id={sample_indice.pdb_id}"
                )
            bioassembly_dict["token_array"], bioassembly_dict["atom_array"], _, _ = (
                CropData.select_by_token_indices(
                    token_array=token_array,
                    atom_array=atom_array,
                    selected_token_indices=np.where(~drop)[0],
                )
            )
            info.update(
                stripped_atoms=int(strip_atom.sum()), stripped_tokens=int(drop.sum())
            )
            left = set(np.unique(bioassembly_dict["atom_array"].chain_id))
            anchors = [sample_indice.chain_1_id] + (
                [sample_indice.chain_2_id] if sample_indice.type != "chain" else []
            )
            if not set(anchors) <= left:
                raise StripInvariantError(
                    f"[strip_ligand_codes] {sample_indice.pdb_id}: anchor chain(s) {anchors} "
                    f"stripped; the pool filter should have dropped this unit"
                )
        self.last_strip_info = info

    @staticmethod
    def _bonded_strip_keep(atom_array: AtomArray, strip_atom: np.ndarray) -> np.ndarray:
        """Atoms of strip-code residues that are covalently part of a kept molecule (they stay): a residue linked to a
        kept protein or ligand atom by a bond with a carbon on either side (ACE / NH2 caps, an antibiotic's polyamine
        tail), a lone halogen on a nucleotide carbon (5-bromo / 5-iodo pyrimidines), and strip-code residues linked to
        those the same way. Never a residue with a metal atom (hexammines: their ammine N are metal ligands) and never
        through any other link to RNA / DNA: the deposits annotate clashes there as covalent (spermidine C or N on a
        phosphate oxygen, a hexammine N on a base carbon) and no additive is bonded to a nucleic acid in these sets."""
        keep = np.zeros(len(atom_array), dtype=bool)
        if not np.isin(
            atom_array.mol_id[strip_atom], np.unique(atom_array.mol_id[~strip_atom])
        ).any():
            return keep
        el = np.char.upper(atom_array.element.astype(str))
        res = np.char.add(
            np.char.add(atom_array.chain_id.astype(str), "|"),
            atom_array.res_id.astype(str),
        )
        _, inv, cnt = np.unique(res, return_inverse=True, return_counts=True)
        metal_res = np.isin(
            res, np.unique(res[strip_atom & np.isin(el, sorted(METAL_ELEMENTS))])
        )
        lone_halogen = (
            strip_atom & np.isin(el, ["F", "CL", "BR", "I"]) & (cnt[inv] == 1)
        )
        nuc = np.isin(atom_array.mol_type, ["rna", "dna"])
        b = atom_array.bonds.as_array()[:, :2]
        b = b[(el[b[:, 0]] == "C") | (el[b[:, 1]] == "C")]
        anchored = ~strip_atom
        while True:
            hit = []
            for s_, p_ in ((b[:, 0], b[:, 1]), (b[:, 1], b[:, 0])):
                ok = (
                    anchored[p_]
                    & strip_atom[s_]
                    & ~keep[s_]
                    & ~metal_res[s_]
                    & (~nuc[p_] | lone_halogen[s_])
                )
                hit.append(s_[ok])
            hit = np.concatenate(hit)
            if not len(hit):
                return keep
            new = strip_atom & np.isin(res, np.unique(res[hit]))
            keep |= new
            anchored = anchored | new

    def crop(
        self,
        sample_indice: pd.Series,
        bioassembly_dict: dict[str, Any],
        crop_size: int,
        method_weights: list[float],
        contiguous_crop_complete_lig: bool = True,
        spatial_crop_complete_lig: bool = True,
        drop_last: bool = True,
        remove_metal: bool = True,
    ) -> tuple[str, TokenArray, AtomArray, dict[str, Any], dict[str, Any]]:
        """
        Crops the bioassembly data based on the specified configurations.

        Returns:
            A tuple containing the cropping method, cropped token array, cropped atom array,
                cropped MSA features, and cropped template features.
        """
        rna_anchor_chain_ids = None
        if getattr(self, "rna_anchored_crop", False):
            rna_anchor_chain_ids = self._rna_anchor_chain_ids(sample_indice)
        return DataPipeline.crop(
            one_sample=sample_indice,
            bioassembly_dict=bioassembly_dict,
            crop_size=crop_size,
            msa_featurizer=self.msa_featurizer,
            template_featurizer=self.template_featurizer,
            method_weights=method_weights,
            contiguous_crop_complete_lig=contiguous_crop_complete_lig,
            spatial_crop_complete_lig=spatial_crop_complete_lig,
            drop_last=drop_last,
            remove_metal=remove_metal,
            rna_anchor_chain_ids=rna_anchor_chain_ids,
        )

    def _get_sample_indice(self, idx: int) -> pd.Series:
        """
        Retrieves the sample indice for a given index. If the dataset is grouped by PDB ID, it returns the first row of the PDB-idx.
        Otherwise, it returns the row at the specified index.

        Args:
            idx: The index of the data sample to retrieve.

        Returns:
            A pandas Series containing the sample indice.
        """
        if self.group_by_pdb_id:
            # Row-0 of PDB-idx
            sample_indice = self.indices_list[idx].iloc[0]
        else:
            sample_indice = self.indices_list.iloc[idx]
        return sample_indice

    def _get_pdb_indice(self, idx: int) -> pd.core.series.Series:
        if self.group_by_pdb_id:
            pdb_indice = self.indices_list[idx].copy()
        else:
            pdb_indice = self.indices_list.iloc[idx : idx + 1].copy()
        return pdb_indice

    def _get_eval_chain_interface_mask(
        self, idx: int, atom_array_chain_id: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
        """
        Retrieves the evaluation chain/interface mask for a given index.

        Args:
            idx: The index of the data sample.
            atom_array_chain_id: An array containing the chain IDs of the atom array.

        Returns:
            A tuple containing the evaluation type, cluster ID, chain 1 mask, and chain 2 mask.
        """
        if self.group_by_pdb_id:
            df = self.indices_list[idx]
        else:
            df = self.indices_list.iloc[idx : idx + 1]

        # Only consider chain/interfaces defined in EvaluationChainInterface
        df = df[df["eval_type"].apply(lambda x: x in EvaluationChainInterface)].copy()
        if len(df) < 1:
            raise ValueError("Cannot find a chain/interface for evaluation in the PDB.")

        def get_atom_mask(row):
            chain_1_mask = atom_array_chain_id == row["chain_1_id"]
            if row["type"] == "chain":
                chain_2_mask = chain_1_mask
            else:
                chain_2_mask = atom_array_chain_id == row["chain_2_id"]
            chain_1_mask = torch.tensor(chain_1_mask).bool()
            chain_2_mask = torch.tensor(chain_2_mask).bool()
            if chain_1_mask.sum() == 0 or chain_2_mask.sum() == 0:
                return None, None
            return chain_1_mask, chain_2_mask

        df["chain_1_mask"], df["chain_2_mask"] = zip(*df.apply(get_atom_mask, axis=1))
        df = df[df["chain_1_mask"].notna()]  # drop NaN

        if len(df) < 1:
            raise ValueError(
                "Cannot find a chain/interface for evaluation in the atom_array."
            )

        eval_type = np.array(df["eval_type"].tolist())
        cluster_id = np.array(df["cluster_id"].tolist())
        # [N_eval, N_atom]
        chain_1_mask = torch.stack(df["chain_1_mask"].tolist())
        # [N_eval, N_atom]
        chain_2_mask = torch.stack(df["chain_2_mask"].tolist())

        return eval_type, cluster_id, chain_1_mask, chain_2_mask

    def get_feature_and_label(
        self,
        idx: int,
        token_array: TokenArray,
        atom_array: AtomArray,
        msa_features: dict[str, Any],
        template_features: dict[str, Any],
        full_atom_array: AtomArray,
        is_spatial_crop: bool = True,
        max_entity_mol_id: int = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """
        Get feature and label information for a given data point.
        It uses a Featurizer object to obtain input features and labels, and applies several
        steps to add other features and labels. Finally, it returns the feature dictionary, label
        dictionary, and a full label dictionary.

        Args:
            idx: Index of the data point.
            token_array: Token array representing the amino acid sequence.
            atom_array: Atom array containing atomic information.
            msa_features: Dictionary of MSA features.
            template_features: Dictionary of template features.
            full_atom_array: Full atom array containing all atoms.
            is_spatial_crop: Flag indicating whether spatial cropping is applied, by default True.
            max_entity_mol_id: Maximum entity mol ID in the full atom array.
        Returns:
            A tuple containing the feature dictionary and the label dictionary.

        Raises:
            ValueError: If the ligand cannot be found in the data point.
        """
        features_dict = {}

        # Get feature and labels from Featurizer
        feat = Featurizer(
            cropped_token_array=token_array,
            cropped_atom_array=atom_array,
            ref_pos_augment=self.ref_pos_augment,
            lig_atom_rename=self.lig_atom_rename,
        )
        features_dict.update(feat.get_all_input_features())
        labels_dict = feat.get_labels()

        # Permutation list for atom permutation
        features_dict["atom_perm_list"] = feat.get_atom_permutation_list()

        # Labels for multi-chain permutation
        # Note: the returned full_atom_array may contain fewer atoms than the input
        label_full_dict, full_atom_array = Featurizer.get_gt_full_complex_features(
            atom_array=full_atom_array,
            cropped_atom_array=atom_array,
            get_cropped_asym_only=is_spatial_crop,
        )

        # Masks for Pocket Metrics
        if self.find_pocket:
            # Get entity_id of the interested ligand
            sample_indice = self._get_sample_indice(idx=idx)
            if sample_indice.mol_1_type == "ligand":
                lig_entity_id = str(sample_indice.entity_1_id)
                lig_chain_id = str(sample_indice.chain_1_id)
            elif sample_indice.mol_2_type == "ligand":
                lig_entity_id = str(sample_indice.entity_2_id)
                lig_chain_id = str(sample_indice.chain_2_id)
            else:
                raise ValueError("Cannot find ligand from this data point.")
            # Make sure the cropped array contains interested ligand
            assert lig_entity_id in set(atom_array.label_entity_id)
            assert lig_chain_id in set(atom_array.chain_id)

            # Get asym ID of the specific ligand in the `main` pocket
            lig_asym_id = atom_array.label_asym_id[atom_array.chain_id == lig_chain_id]
            assert len(np.unique(lig_asym_id)) == 1
            lig_asym_id = lig_asym_id[0]
            ligands = [lig_asym_id]

            if self.find_all_pockets:
                # Get asym ID of other ligands with the same entity_id
                all_lig_asym_ids = set(
                    full_atom_array[
                        full_atom_array.label_entity_id == lig_entity_id
                    ].label_asym_id
                )
                ligands.extend(list(all_lig_asym_ids - set([lig_asym_id])))

            # Note: the `main` pocket is the 0-indexed one.
            # [N_pocket, N_atom], [N_pocket, N_atom].
            # If not find_all_pockets, then N_pocket = 1.
            interested_ligand_mask, pocket_mask = feat.get_lig_pocket_mask(
                atom_array=full_atom_array, lig_label_asym_id=ligands
            )

            label_full_dict["pocket_mask"] = pocket_mask
            label_full_dict["interested_ligand_mask"] = interested_ligand_mask

        # Masks for Chain/Interface Metrics
        if self.find_eval_chain_interface:
            (
                eval_type,
                cluster_id,
                chain_1_mask,
                chain_2_mask,
            ) = self._get_eval_chain_interface_mask(
                idx=idx, atom_array_chain_id=full_atom_array.chain_id
            )
            labels_dict["eval_type"] = eval_type  # [N_eval]
            labels_dict["cluster_id"] = cluster_id  # [N_eval]
            labels_dict["chain_1_mask"] = chain_1_mask  # [N_eval, N_atom]
            labels_dict["chain_2_mask"] = chain_2_mask  # [N_eval, N_atom]

        # Make dummy features for not implemented features
        dummy_feats = []
        if len(msa_features) == 0:
            dummy_feats.append("msa")
        else:
            msa_features = dict_to_tensor(msa_features)
            features_dict.update(msa_features)
        if len(template_features) > 0:
            template_features = dict_to_tensor(template_features)
            features_dict.update(template_features)

        features_dict = make_dummy_feature(
            features_dict=features_dict, dummy_feats=dummy_feats
        )
        # Transform to right data type
        features_dict = data_type_transform(feat_or_label_dict=features_dict)
        labels_dict = data_type_transform(feat_or_label_dict=labels_dict)

        # Is_distillation
        features_dict["is_distillation"] = torch.tensor([self.is_distillation])
        if self.is_distillation is True:
            features_dict["resolution"] = torch.tensor([-1.0])
        return features_dict, labels_dict, label_full_dict


def get_msa_featurizer(configs, dataset_name: str, stage: str) -> Optional[Callable]:
    """
    Creates and returns an MSAFeaturizer object based on the provided configurations.

    Args:
        configs: A dictionary containing the configurations for the MSAFeaturizer.
        dataset_name: The name of the dataset.
        stage: The stage of the dataset (e.g., 'train', 'test').

    Returns:
        An MSAFeaturizer object if MSA is enabled in the configurations, otherwise None.
    """
    msa_info = configs["data"]["msa"]
    # Early return if MSA is disabled in both prot and rna paths. Honors the
    # docstring ("returns None if MSA is disabled").
    if not msa_info.get("enable", True) and not msa_info.get("enable_rna_msa", True):
        return None

    # Per-test-set override: if the test set's base_info declares
    # enable_msa=False, return None regardless of the global flags. This is
    # the per-test-set conditioning hook used by isolated-channel eval
    # variants (e.g. *_seqonly, *_atomtemplonly) that want MSA off without
    # affecting the rest of the run's evals.
    dataset_config = configs["data"].get(dataset_name, {})
    base_info = (
        dataset_config.get("base_info", {}) if "base_info" in dataset_config else {}
    )
    if (
        isinstance(base_info, (dict, ConfigDict))
        and base_info.get("enable_msa", True) is False
    ):
        return None

    # Dataset-specific MSA overrides (if any): check before schema shape decision.
    dataset_msa_overrides = (
        dataset_config.get("msa", {}) if "msa" in dataset_config else {}
    )
    # Protein MSA depth cap when the crop holds RNA (MSAFeaturizer); base_info wins, None = no cap.
    prot_depth_cap = (
        base_info.get("prot_msa_depth_cap_with_rna", None)
        if isinstance(base_info, (dict, ConfigDict))
        else None
    )
    if prot_depth_cap is None:
        prot_depth_cap = msa_info.get("prot_msa_depth_cap_with_rna", None)
    # Schema adapter: our configs_data.py uses the NESTED schema (msa.prot.*,
    # msa.rna.*), but v1's MSAFeaturizer constructor wants FLAT sequence-valued
    # keys (prot_seq_or_filename_to_msadir_jsons, prot_msadir_raw_paths, etc.).
    # Detect which schema the msa_info is in and translate if needed.
    if "prot" in msa_info and isinstance(msa_info["prot"], (dict, ConfigDict)):
        # Nested schema: translate to flat.
        prot = dict(msa_info.get("prot", {}))
        rna = dict(msa_info.get("rna", {}))
        # Dataset overrides are also nested: merge them into prot/rna.
        for k, v in dataset_msa_overrides.items():
            if k == "prot" and isinstance(v, (dict, ConfigDict)):
                prot.update(dict(v))
            elif k == "rna" and isinstance(v, (dict, ConfigDict)):
                rna.update(dict(v))

        # A path the DATASET's own msa block declares must exist (for an enabled
        # MSA type): a typo or an unbuilt store would otherwise train seq-only
        # behind a single warning. Inherited global defaults keep the fallback below.
        _enabled = {
            "prot": msa_info.get("enable", True),
            "rna": msa_info.get("enable_rna_msa", True),
        }
        for kind, blk in dataset_msa_overrides.items():
            if (
                kind not in _enabled
                or not _enabled[kind]
                or not isinstance(blk, (dict, ConfigDict))
            ):
                continue
            for key, is_file in (
                ("seq_to_pdb_idx_path", True),
                ("rna_msa_dir", False),
                ("pdb_mmseqs_dir", False),
            ):
                p = blk.get(key, "")
                if p and not (os.path.isfile(p) if is_file else os.path.isdir(p)):
                    raise FileNotFoundError(
                        f"[get_msa_featurizer] {dataset_name}: declared msa.{kind}.{key} does not exist: {p}"
                    )

        # MSAFeaturizer loads each seq_to_pdb JSON at init (before checking
        # enable_*), so a missing file would crash the whole data pipeline even
        # when that entity's MSA is disabled. A JSON path that does not exist
        # becomes "": load_json_cached (nucleo/utils/file_io.py) maps
        # str(Path("")) = "." to an empty dict.
        def _existing_json_or_empty(p: str, label: str) -> str:
            if p and os.path.isfile(p):
                return p
            if p:
                logger.warning(
                    f"[get_msa_featurizer] {label} JSON not found at {p}; "
                    f"substituting empty path (index will be {{}})."
                )
            return ""

        prot_json = _existing_json_or_empty(
            prot.get("seq_to_pdb_idx_path", ""), "prot seq_to_pdb"
        )
        rna_json = _existing_json_or_empty(
            rna.get("seq_to_pdb_idx_path", ""), "rna seq_to_pdb"
        )

        return MSAFeaturizer(
            dataset_name=dataset_name,
            prot_seq_or_filename_to_msadir_jsons=[prot_json],
            prot_msadir_raw_paths=[prot.get("pdb_mmseqs_dir", "")],
            rna_seq_or_filename_to_msadir_jsons=[rna_json],
            rna_msadir_raw_paths=[rna.get("rna_msa_dir", "")],
            prot_pairing_dbs=[prot.get("pairing_db", "uniref100")],
            prot_non_pairing_dbs=[prot.get("non_pairing_db", "mmseqs_other")],
            prot_indexing_methods=[prot.get("indexing_method", "sequence")],
            rna_indexing_methods=[rna.get("indexing_method", "sequence")],
            enable_prot_msa=msa_info.get("enable", True),
            enable_rna_msa=msa_info.get("enable_rna_msa", True),
            explicit_dropout=float(msa_info.get("explicit_dropout", 0.0)),
            inference_mode=(stage != "train"),
            prot_depth_cap_with_rna=prot_depth_cap,
            merge_single_protein_paired_msa=merge_single_protein_paired_msa_enabled(
                configs
            ),
        )

    # Flat schema: pass through directly (legacy / v1-native configs).
    msa_args = deepcopy(msa_info)
    msa_args["dataset_name"] = dataset_name
    for k, v in dataset_msa_overrides.items():
        msa_args[k] = v
    return MSAFeaturizer(
        dataset_name=msa_args.dataset_name,
        prot_seq_or_filename_to_msadir_jsons=msa_args.prot_seq_or_filename_to_msadir_jsons,
        prot_msadir_raw_paths=msa_args.prot_msadir_raw_paths,
        rna_seq_or_filename_to_msadir_jsons=msa_args.rna_seq_or_filename_to_msadir_jsons,
        rna_msadir_raw_paths=msa_args.rna_msadir_raw_paths,
        prot_pairing_dbs=msa_args.prot_pairing_dbs,
        prot_non_pairing_dbs=msa_args.prot_non_pairing_dbs,
        prot_indexing_methods=msa_args.prot_indexing_methods,
        rna_indexing_methods=msa_args.rna_indexing_methods,
        enable_prot_msa=msa_args.enable_prot_msa,
        enable_rna_msa=msa_args.enable_rna_msa,
        explicit_dropout=float(msa_args.get("explicit_dropout", 0.0)),
        inference_mode=(stage != "train"),
        prot_depth_cap_with_rna=prot_depth_cap,
        merge_single_protein_paired_msa=merge_single_protein_paired_msa_enabled(
            configs
        ),
    )


class WeightedMultiDataset(Dataset):
    """
    A weighted dataset composed of multiple datasets with weights.

    Args:
        datasets: A list of Dataset objects.
        dataset_names: A list of dataset names corresponding to the datasets.
        datapoint_weights: A list of lists containing sampling weights for each datapoint in the datasets.
        dataset_sample_weights: A list of torch tensors containing sampling weights for each dataset.
    """

    def __init__(
        self,
        datasets: list[Dataset],
        dataset_names: list[str],
        datapoint_weights: list[list[float]],
        dataset_sample_weights: list[torch.tensor],
    ):
        self.datasets = datasets
        self.dataset_names = dataset_names
        self.datapoint_weights = datapoint_weights
        self.dataset_sample_weights = torch.Tensor(dataset_sample_weights)
        self.iteration = 0
        self.offset = 0
        self.init_datasets()

    def init_datasets(self):
        """Calculate global weights of each datapoint in datasets for future sampling."""
        self.merged_datapoint_weights = []
        self.weight = 0.0
        self.dataset_indices = []
        self.within_dataset_indices = []

        for dataset_index, (
            dataset,
            datapoint_weight_list,
            dataset_weight,
        ) in enumerate(
            zip(self.datasets, self.datapoint_weights, self.dataset_sample_weights)
        ):
            # normalize each dataset weights
            weight_sum = sum(datapoint_weight_list)
            datapoint_weight_list = [
                dataset_weight * w / weight_sum for w in datapoint_weight_list
            ]
            self.merged_datapoint_weights.extend(datapoint_weight_list)
            self.weight += dataset_weight
            self.dataset_indices.extend([dataset_index] * len(datapoint_weight_list))
            self.within_dataset_indices.extend(list(range(len(datapoint_weight_list))))
        self.merged_datapoint_weights = torch.tensor(
            self.merged_datapoint_weights, dtype=torch.float64
        )

    def __len__(self) -> int:
        return len(self.merged_datapoint_weights)

    def __getitem__(self, index: int) -> dict[str, dict]:
        ds_idx = self.dataset_indices[index]
        data = self.datasets[ds_idx][self.within_dataset_indices[index]]
        # Tag the sample with its source dataset name so the training loop can
        # bucket per-source telemetry (grad-norm, loss firing, mask coverage).
        # Survives collate_fn_first (batch_size==1 passthrough).
        if isinstance(data, dict):
            data["dataset_name"] = self.dataset_names[ds_idx]
        return data
