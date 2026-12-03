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

"""
RNA dataset for structure prediction.

RNADataset loads RNA-only training and evaluation items from two sources:

- atlas_distillation: model-predicted structures used as distillation labels, read from
  manifest TSVs or a packed atlas store, with optional chemical mapping labels.
- motif_csv: a sequences CSV plus an all-atom coordinates CSV, with an optional
  ligand row for ligand supervision.

Pipeline: load -> crop -> featurize (MSA, templates, conditioning) -> coordinates and
masks -> model-ready dictionary.
"""

import os
import random
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np
import pandas as pd
import torch
from Bio import BiopythonWarning
from Bio.PDB.PDBExceptions import PDBConstructionWarning

warnings.simplefilter("ignore", BiopythonWarning)
warnings.simplefilter("ignore", PDBConstructionWarning)

from biotite.structure.atoms import AtomArray
from torch.utils.data import Dataset

from nucleo.data.conditioning.build import build_conditioning
from nucleo.data.conditioning.spec import ConditioningSpec
from nucleo.data.conditioning.tokens import QueryTokens
from nucleo.data.inference.json_to_feature import SampleDictToFeatures
from nucleo.data.tokenizer import TokenArray
from nucleo.data.utils import (
    data_type_transform,
    make_dummy_feature,
)

# RNA MSA depth limit (rows kept = min of the two + 1).
MSA_MAX_SIZE = 16384
SEQ_LIMITS_NUCLEOTIDE = 10000
from nucleo.utils.logger import get_logger
from nucleo.utils.torch_utils import dict_to_tensor

logger = get_logger(__name__)


# ==================== RNA Atom and Nucleotide Constants ====================
# Standard RNA atoms (27 total) in canonical order
ATOM_NAMES = [
    "P",
    "OP1",
    "OP2",
    "O5'",
    "O3'",
    "C1'",
    "C2'",
    "O2'",
    "C3'",
    "C4'",
    "O4'",
    "C5'",
    "N1",
    "C2",
    "O2",
    "N3",
    "C4",
    "N4",
    "C5",
    "C6",
    "O4",
    "N9",
    "N7",
    "C8",
    "N6",
    "N2",
    "O6",
]

INVALID_SEQUENCE_CHARS = {"-", "X"}

# ==================== Default Values and Limits ====================
DEFAULT_CROP_SIZE = 256
INVALID_COORDINATE_VALUE = -1e8
TOKEN_COUNT_DEFAULT = 1
ZERO_COORDINATE = np.array([0.0, 0.0, 0.0])

# A chemmap store holds its items under the name of the cell it was built for (items/<name>); STORE_CELL maps a
# distillation cell to that name.
STORE_CELL = {
    "distill_zwd": "rna_distill_natural_v1",
    "distill_rfam": "rna_distill_natural_rfam",
    "distill_openknot_r9": "rna_distill_openknot9",
    "distill_openknotbench": "rna_distill_openknotbench",
    "distill_ribonanza2": "rna_distill_ribo2",
}


def store_cell(store_fpath, name):
    """The store group of cell `name`: items/<name> when the store has it, else the name it was built under."""
    import h5py

    with h5py.File(store_fpath, "r") as f:
        return name if f"items/{name}" in f else STORE_CELL.get(name, name)


# The keys of a conditioning block that inference-time training applies. It refuses a block with any other key:
# a field that prediction applies and training leaves out would give the two different inputs.
_ITT_KEYS = frozenset(
    {
        "contact_pairs",
        "custom_distogram_npz",
        "template_cif",
        "template_chain_mapping",
        "template_residue_offset",
        "template_residue_map",
        "template_unified_slot",
        "template_slot_groups",
        "atom_template_cif",
        "atom_template_mappings",
    }
)


def _describe_conditioning(cond: dict) -> str:
    """What a conditioning block gave the model, for the log: pairs, slots and atoms."""
    parts = []
    if "contact_map_mask" in cond:
        parts.append(f"contacts={int((cond['contact_map_mask'] > 0).sum()) // 2} pairs")
    if "rna_pred_distogram_mask" in cond:
        n_asserted = int(cond["rna_pred_distogram_mask"].sum())
        n_binned = int((cond["rna_pred_distogram"].sum(-1) > 0).sum())
        parts.append(f"distogram={n_asserted // 2} pairs ({n_binned // 2} in the bin range)")
    if "template_coords_mask" in cond:
        parts.append(f"template slots(mapped tokens)={[int(n) for n in cond['template_coords_mask'].sum(axis=1)]}")
    if "atom_template_mask" in cond:
        parts.append(f"atom_template atoms={int(cond['atom_template_mask'].sum())}")
    return ", ".join(parts)


class _Ribonanza2LazyDataList:
    """Sequence-like lazy view over the Ribonanza2 lazy-index DataFrame.

    Honors the data_list contract used downstream (`__len__`, `__getitem__`,
    `__iter__`) but constructs each schema-fixed nested dict on demand
    rather than building every dict up front, which is slow and memory-heavy
    for a store of millions of labels. The
    constants in the constructed dict (`count=1`, empty `msa`) are baked in
    here; `sequence` and `name` come from the index.
    """

    __slots__ = ("_seqs", "_names", "_n")

    def __init__(self, index_df):
        # `.values` on object-dtype columns gives a numpy array of Python
        # strings: O(1) indexing without materializing intermediate copies.
        self._seqs = index_df["sequence"].values
        self._names = index_df["sequence_id"].values
        self._n = len(index_df)

    def __len__(self):
        return self._n

    def __getitem__(self, i: int) -> dict:
        return {
            "sequences": [
                {
                    "rnaSequence": {
                        "sequence": self._seqs[i],
                        "count": 1,
                        "msa": {"precomputed_msa_dir": "", "pairing_db": ""},
                    },
                }
            ],
            "name": self._names[i],
        }

    def __iter__(self):
        for i in range(self._n):
            yield self[i]


class RNADataset(Dataset):
    """
    PyTorch Dataset of RNA-only structures with optional MSA, explicit conditioning and
    chemical mapping features.

    Sources (`source`):
        atlas_distillation: distillation labels from manifest TSVs (one `.relaxed.pdb.gz`
            per row, B-factor = per-atom pLDDT) or from a packed atlas store, with 1D / 2D
            chemical mapping labels from a per-item chemmap store.
        motif_csv: a sequences CSV (`target_id`, `sequence`, optional `ligand_ccd`)
            and an all-atom coordinates CSV (`ID` = `<target_id>_<resid>`, `resname`,
            `<atom>_{x,y,z}_1` for the 27 standard RNA atoms).

    MSAs are read from `{target_id}.MSA.fasta` in `rna_msa_dir` (A, C, G, U, N and gaps).

    Each item is a feature dict (training).
    """

    def __init__(
        self,
        sequences_csv_fpath: Union[str, Path] = None,
        coords_csv_fpath: Union[str, Path] = None,
        max_n_token: int = -1,
        cropping_configs: dict[str, Any] = {"crop_size": DEFAULT_CROP_SIZE},
        # Path to a conditioning JSON in the shape runner/predict_rna.py accepts: explicit
        # templates / contacts for cells (like itt_motif), which get no template featurizer, so
        # the leak-based template knobs have no effect. "" = off.
        conditioning_json: str = "",
        # The atom-template slots of the model (max_atom_templates), for an atom template in conditioning_json.
        max_atom_templates: int = 3,
        name: Optional[str] = None,
        enable_chemical_mapping_1D: bool = False,
        enable_chemical_mapping_2D: bool = False,
        c_out_1D: int = 10,  # Number of 1D chemical mapping experiments
        c_out_2D: int = 7,  # Number of 2D chemical mapping experiments
        enable_msa: bool = False,
        rna_msa_dir: Optional[Union[str, Path]] = None,
        msa_explicit_dropout: float = 0.0,
        source: str = "atlas_distillation",
        # Atlas-distillation source kwargs (only used when source="atlas_distillation").
        # manifest_tsv_fpath: single TSV path, or list of TSVs (concatenated).
        # distillation_plddt_threshold: per-atom mask cutoff (B-factor / pLDDT < threshold → masked).
        # 0 disables per-atom masking (still uses the upstream confident-set filter).
        manifest_tsv_fpath: Optional[Union[str, Path, list]] = None,
        distillation_plddt_threshold: float = 0.0,
        # Per-item chemmap store (nucleo/data/chemmap_store.py), items/<name>.
        chemmap_store_fpath: Optional[str] = None,
        # Packed atlas store (nucleo/data/atlas_packed.py) read lazily per item, in place of manifest_tsv_fpath's
        # per-item PDBs; its per-item weights become the within-cell draw weights (self.item_weights).
        packed_store_fpath: Optional[str] = None,
        # Packed-store draw-weight knob (base_info designed_chem_lift; atlas_packed.apply_draw_knobs).
        designed_chem_lift: str = "none",
        # True for the atlas_distillation cells: _assemble_final_data then writes
        # `feat_dict["is_distillation"] = tensor(1)` and `resolution = tensor(-1.0)` (the
        # BaseSingleDataset convention), which the loss uses to keep confidence losses off
        # teacher coordinates.
        is_distillation: bool = False,
    ) -> None:
        """
        Initialize the RNA Dataset with validation and configuration.

        Args:
            sequences_csv_fpath: Path to sequences CSV.
            coords_csv_fpath: Path to all-atom coordinates CSV.
            max_n_token: Max residues per sequence (-1 for unlimited).
            cropping_configs: Dict with 'crop_size' key (default: 256).
            name: Dataset name for logging.
            enable_chemical_mapping_1D / enable_chemical_mapping_2D: Attach 1D / 2D chemical
                mapping profiles and masks.
            c_out_1D: Number of 1D chemical mapping experiments. Defaults to 10.
            c_out_2D: Number of 2D chemical mapping experiments. Defaults to 7.
            enable_msa: Generate MSA features from FASTA files.
            rna_msa_dir: Directory with {target_id}.MSA.fasta files.
            msa_explicit_dropout: Per-sample probability of using the query row alone.
            source: "atlas_distillation" or "motif_csv".
            is_distillation: Mark the items as distillation labels (see above).
        """
        super(RNADataset, self).__init__()

        # Validate max_n_token
        if max_n_token <= 0 and max_n_token != -1:
            raise ValueError(
                f"max_n_token must be positive or -1 (no limit), got: {max_n_token}"
            )

        # Validate MSA directory if provided
        if enable_msa and rna_msa_dir and not Path(rna_msa_dir).exists():
            raise FileNotFoundError(f"RNA MSA directory not found: {rna_msa_dir}")

        # Store configuration parameters
        self.sequences_csv_fpath = (
            Path(sequences_csv_fpath) if sequences_csv_fpath else None
        )
        self.coords_csv_fpath = Path(coords_csv_fpath) if coords_csv_fpath else None
        self.cropping_configs = cropping_configs
        self.crop_size = cropping_configs.get("crop_size", DEFAULT_CROP_SIZE)
        self.max_n_token = max_n_token
        self.name = name or "RNADataset"
        self.enable_chemical_mapping_1D = enable_chemical_mapping_1D
        self.enable_chemical_mapping_2D = enable_chemical_mapping_2D
        self.conditioning_json = str(conditioning_json or "")
        self.max_atom_templates = int(max_atom_templates)
        self.enable_msa = enable_msa
        self.rna_msa_dir = Path(rna_msa_dir) if rna_msa_dir else None
        self.msa_explicit_dropout = float(msa_explicit_dropout)
        self.rna_msa_seq_limit = min(MSA_MAX_SIZE, SEQ_LIMITS_NUCLEOTIDE) + 1

        self.source = source
        assert self.source in {
            "atlas_distillation",
            "motif_csv",
        }, f"Unknown dataset source: {self.source}"

        # Atlas-distillation config
        self.manifest_tsv_fpath = manifest_tsv_fpath
        self.distillation_plddt_threshold = float(distillation_plddt_threshold)
        self.chemmap_store_fpath = chemmap_store_fpath
        self.packed_store_fpath = packed_store_fpath
        self.designed_chem_lift = designed_chem_lift
        if designed_chem_lift != "none" and not packed_store_fpath:
            raise ValueError(f"{name}: designed_chem_lift needs a packed store")
        self.item_weights = None
        self.is_distillation = bool(is_distillation)

        # Store chemical mapping dimensions (from config or defaults)
        self.c_out_1D = c_out_1D
        self.c_out_2D = c_out_2D

        if self.source == "motif_csv":
            # Minimal de-novo loader: sequences CSV + all-atom coords CSV only (no HDF5,
            # chemmap, templates or MSA). Used for cryo-EM structures of synthetic OpenKnot
            # designs and similar sets, where the model predicts the fold from sequence.
            if not Path(sequences_csv_fpath).exists():
                raise FileNotFoundError(
                    f"Sequences CSV file not found: {sequences_csv_fpath}"
                )
            if not Path(coords_csv_fpath).exists():
                raise FileNotFoundError(
                    f"Coordinates CSV file not found: {coords_csv_fpath}"
                )
            self.data_list, self.coords_dict = self.read_pdb_only_dataset(
                sequences_csv_fpath=self.sequences_csv_fpath,
                coords_csv_fpath=self.coords_csv_fpath,
            )
            assert not self.enable_msa, "MSA not supported for motif_csv"

        elif self.source == "atlas_distillation" and self.packed_store_fpath:
            import h5py
            from nucleo.data.atlas_packed import (
                PackedAtlasCoords,
                apply_draw_knobs,
                read_index,
            )

            # enable_2D needs nothing here: a store holds no item with 2D flags, so the eager loader attaches none either
            with h5py.File(self.packed_store_fpath, "r") as _h:
                packed_chem = _h.attrs["chemmap_store"]
            want_1d = bool(self.chemmap_store_fpath) and self.enable_chemical_mapping_1D
            # The 1D profiles are read from the packed store itself and the chemmap_store file is never opened, so it is
            # only an identity guard, compared by file name so a copy at another path passes; the store's integrity
            # comes from the release SHA256SUMS.
            if want_1d and os.path.basename(
                str(self.chemmap_store_fpath)
            ) != os.path.basename(packed_chem):
                raise ValueError(
                    f"{self.name}: chemmap_store {self.chemmap_store_fpath} is not the one packed into "
                    f"{self.packed_store_fpath} ({packed_chem or 'none'}; compared by file name)"
                )
            names, seqs, rows, self.item_weights = read_index(
                self.packed_store_fpath, self.max_n_token
            )
            if self.designed_chem_lift != "none":
                self.item_weights = apply_draw_knobs(
                    self.packed_store_fpath,
                    rows,
                    self.item_weights,
                    self.designed_chem_lift,
                )
                logger.info(
                    f"[atlas_distillation] {self.name}: designed lift {self.designed_chem_lift}: "
                    f"{int((self.item_weights == 0).sum())} of {len(rows)} items never drawn"
                )
            w = self.item_weights
            if not len(w) or not (
                np.isfinite(w).all() and (w >= 0).all() and w.sum() > 0
            ):
                raise ValueError(
                    f"{self.name}: packed store item weights must be finite, >= 0, with a positive sum"
                )
            self.data_list = _Ribonanza2LazyDataList(
                pd.DataFrame({"sequence_id": names, "sequence": seqs})
            )
            self.coords_dict = PackedAtlasCoords(
                self.packed_store_fpath,
                names,
                seqs,
                rows,
                ATOM_NAMES,
                want_1d=want_1d,
                c_out_1D=self.c_out_1D,
            )
            logger.info(
                f"[atlas_distillation] {self.name}: packed store {self.packed_store_fpath}, {len(names)} items "
                f"(lazy; 1D chemmap {'from the store' if want_1d else 'off'})"
            )

        elif self.source == "atlas_distillation":
            # Atlas-distillation: model-predicted structures used as teacher labels.
            # Reads one or more manifest TSVs (each row: seq_id, design_sequence,
            # pdb_off_relaxed, ...) and loads coordinates + per-atom pLDDT (from the
            # PDB B-factor column) into coords_dict.
            if manifest_tsv_fpath is None:
                raise ValueError(
                    "source='atlas_distillation' requires manifest_tsv_fpath"
                )
            manifest_paths = (
                [manifest_tsv_fpath]
                if isinstance(manifest_tsv_fpath, (str, Path))
                else list(manifest_tsv_fpath)
            )
            for mp in manifest_paths:
                if not Path(mp).exists():
                    raise FileNotFoundError(f"Distillation manifest not found: {mp}")
            self.data_list, self.coords_dict = self.read_atlas_distillation_dataset(
                manifest_tsv_fpaths=manifest_paths
            )

        # Log dataset loading info
        if self.source == "atlas_distillation" and self.packed_store_fpath:
            data_source_str = str(self.packed_store_fpath)
        elif self.source == "atlas_distillation":
            data_source_str = (
                str(self.manifest_tsv_fpath)
                if isinstance(self.manifest_tsv_fpath, (str, Path))
                else f"{len(self.manifest_tsv_fpath)} manifest TSVs"
            )
        else:
            data_source_str = str(self.sequences_csv_fpath)
        logger.info(
            f"{self.name}: Loaded {len(self.data_list)} samples from {data_source_str}"
        )
        if self.enable_msa and self.rna_msa_dir:
            # Check how many samples have corresponding MSA files
            msa_files = {
                f.name[: -len(".MSA.fasta")]
                for f in self.rna_msa_dir.glob("*.MSA.fasta")
            }
            n_with_msa = sum(1 for item in self.data_list if item["name"] in msa_files)
            logger.info(
                f"RNA MSA directory: {self.rna_msa_dir}, {n_with_msa}/{len(self.data_list)} samples have MSA files"
            )

    def read_atlas_distillation_dataset(
        self,
        manifest_tsv_fpaths: list[Union[str, Path]],
    ) -> tuple[list[dict], dict[str, dict]]:
        """Read atlas-distillation manifest TSV(s) and load coords + per-atom
        pLDDT from each row's `.relaxed.pdb.gz`.

        Each manifest row has at minimum:
          - seq_id
          - design_sequence
          - pdb_off_relaxed  (absolute path to a .relaxed.pdb.gz with B-factor =
                              per-atom pLDDT, restored after OpenMM relax)

        Builds:
          data_list: [{"name": seq_id, "sequences":[{"rnaSequence":{"sequence": ...}}]}]
          coords_dict[seq_id] = {
              "seq": design_sequence,
              "xyz": [{atom_name: np.array([x,y,z], float32)} per residue],
              "plddt": [{atom_name: float} per residue, parallel to xyz],
              "subgroup": optional manifest tag (for telemetry on concatenated sources)
          }

        Atoms that the PDB doesn't contain for a given residue are filled with
        INVALID_COORDINATE_VALUE. Rows whose PDB fails to parse are dropped with a warning.
        """
        import csv
        from nucleo.data.atlas_pdb_parser import parse_atlas_pdb_gz

        data_list: list[dict] = []
        coords_dict: dict[str, dict] = {}
        n_total = 0
        n_loaded = 0
        n_pdb_missing = 0
        n_seq_mismatch = 0
        n_dup_seq_id = 0

        for manifest_path in manifest_tsv_fpaths:
            subgroup = Path(manifest_path).stem  # e.g. "rfam_pdb130_manifest"
            with open(manifest_path, newline="") as f:
                reader = csv.DictReader(f, delimiter="\t")
                for row in reader:
                    n_total += 1
                    seq_id = row.get("seq_id", "").strip()
                    design_sequence = row.get("design_sequence", "").strip()
                    pdb_path = row.get("pdb_off_relaxed", "").strip()
                    if not seq_id or not design_sequence or not pdb_path:
                        continue
                    if seq_id in coords_dict:
                        n_dup_seq_id += 1
                        continue
                    if self.max_n_token > 0 and len(design_sequence) > self.max_n_token:
                        continue

                    parsed = parse_atlas_pdb_gz(pdb_path)
                    if parsed is None:
                        n_pdb_missing += 1
                        continue
                    # Reconcile design_sequence length and PDB residue count.
                    # rfp130 PDBs have 162 residues for a 160-nt design_seq
                    # (PDB padded by +2). rfp240 PDBs have 242 residues for a
                    # 260-nt design_seq (manifest over-padded by 18). In both
                    # cases the leading min(design_len, pdb_len) residues are
                    # the real RNA: take the shorter and trim the other.
                    n_pdb_res = len(parsed)
                    effective_len = min(len(design_sequence), n_pdb_res)
                    if effective_len == 0:
                        n_seq_mismatch += 1
                        continue
                    if effective_len < len(design_sequence):
                        design_sequence = design_sequence[:effective_len]
                    parsed = parsed[:effective_len]

                    xyz_list: list[dict] = []
                    plddt_list: list[dict] = []
                    for entry in parsed:
                        atoms = entry["atoms"]
                        xyz_d: dict = {}
                        plddt_d: dict = {}
                        for atom_name in ATOM_NAMES:
                            if atom_name in atoms:
                                x, y, z, b = atoms[atom_name]
                                xyz_d[atom_name] = np.array([x, y, z], dtype=np.float32)
                                plddt_d[atom_name] = float(b)
                            else:
                                xyz_d[atom_name] = np.array(
                                    [INVALID_COORDINATE_VALUE] * 3, dtype=np.float32
                                )
                                plddt_d[atom_name] = 0.0
                        xyz_list.append(xyz_d)
                        plddt_list.append(plddt_d)

                    data_list.append(
                        {
                            "sequences": [
                                {
                                    "rnaSequence": {
                                        "sequence": design_sequence,
                                        "count": 1,
                                        "msa": {
                                            "precomputed_msa_dir": "",
                                            "pairing_db": "",
                                        },
                                    },
                                }
                            ],
                            "name": seq_id,
                        }
                    )
                    coords_dict[seq_id] = {
                        "seq": design_sequence,
                        "xyz": xyz_list,
                        "plddt": plddt_list,
                        "subgroup": subgroup,
                        # Preserve cluster columns from the manifest so the
                        # dataloader-side cluster_based_sample_reweighting can
                        # read them without re-opening the manifest. Falls back
                        # to None if the manifest lacks the column (older atlas
                        # builds didn't include cluster cols).
                        "seq_cluster_id": row.get("seq_cluster_id"),
                        "seq_cluster_size": row.get("seq_cluster_size"),
                        "struct_cluster_id": row.get("struct_cluster_id"),
                        "struct_cluster_size": row.get("struct_cluster_size"),
                    }
                    n_loaded += 1

        logger.info(
            f"[atlas_distillation] loaded {n_loaded}/{n_total} entries  "
            f"(pdb_missing={n_pdb_missing}, seq_mismatch={n_seq_mismatch}, "
            f"dup_seq_id={n_dup_seq_id})"
        )

        if self.chemmap_store_fpath and (
            self.enable_chemical_mapping_1D or self.enable_chemical_mapping_2D
        ):
            from nucleo.data.chemmap_store import ChemmapStore

            store = ChemmapStore(
                self.chemmap_store_fpath,
                store_cell(self.chemmap_store_fpath, self.name),
            )
            n_hit = n_tok = 0
            for sid, entry in coords_dict.items():
                seq = entry["seq"]
                r = store.profiles(
                    sid,
                    np.arange(len(seq)),
                    letters=list(seq),
                    c_out_1D=self.c_out_1D,
                    c_out_2D=self.c_out_2D,
                    want_2d=self.enable_chemical_mapping_2D,
                )
                if r is None:
                    continue
                p1d, m1d, p2d, m2d, nf = r
                if self.enable_chemical_mapping_1D:
                    entry["profile_1D"], entry["profile_1D_mask"] = p1d, m1d
                if self.enable_chemical_mapping_2D and p2d is not None:
                    entry["profile_2D"], entry["profile_2D_mask"] = p2d, m2d
                n_hit += 1
                n_tok += nf
            logger.info(
                f"[atlas_distillation] {self.name}: chemmap_store annotated {n_hit}/{len(coords_dict)} items "
                f"({n_tok} residues), store {self.chemmap_store_fpath}"
            )

        return data_list, coords_dict

    def read_pdb_only_dataset(
        self,
        sequences_csv_fpath: Union[str, Path],
        coords_csv_fpath: Union[str, Path],
    ) -> tuple[list[dict], dict[str, dict]]:
        """Minimal loader for de-novo test sets with only sequences+coords CSVs.

        Format:
          sequences_csv: at minimum columns `target_id`, `sequence`. Any extra
                         columns are tolerated and ignored.
          coords_csv:    one row per residue with ID column = "<target_id>_<resid>",
                         a `resname` column, and per-atom `<atom>_{x,y,z}_1`
                         triplets. Empty triplets → atom absent in this residue.

        Returns:
          data_list:   [{"name": target_id, "sequences": [...rnaSequence...]}, ...]
          coords_dict: {target_id: {"seq": str, "xyz": [{atom_name: np.array[3]} per residue]}}

        Used for source="motif_csv": no templates, MSA files, signal-to-noise
        filter, chemmap labels or padding strip.
        """
        df_seq = pd.read_csv(sequences_csv_fpath)
        df_coords = pd.read_csv(coords_csv_fpath, low_memory=False)
        df_coords["target_id"] = df_coords["ID"].str.rsplit("_", n=1).str[0]
        df_coords["resid"] = pd.to_numeric(
            df_coords["ID"].str.rsplit("_", n=1).str[1], errors="coerce"
        ).astype("Int64")

        # Detect atom column triplets from header.
        atom_names = []
        for c in df_coords.columns:
            if (
                c.endswith("_x_1")
                and f"{c[:-4]}_y_1" in df_coords.columns
                and f"{c[:-4]}_z_1" in df_coords.columns
            ):
                atom_names.append(c[:-4])

        has_chain_col = "chain" in df_coords.columns

        def _residue_xyz(grp_indexed, resid_1based):
            """Build {atom_name: xyz} for one residue from a resid-indexed coords
            group; missing atoms -> INVALID_COORDINATE_VALUE (mask 0 downstream)."""
            xyzs = {}
            if resid_1based in grp_indexed.index:
                r = grp_indexed.loc[resid_1based]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                for atom in ATOM_NAMES:
                    x = r.get(f"{atom}_x_1")
                    y = r.get(f"{atom}_y_1")
                    z = r.get(f"{atom}_z_1")
                    if pd.notna(x) and pd.notna(y) and pd.notna(z) and str(x) != "":
                        try:
                            xyzs[atom] = np.array(
                                [float(x), float(y), float(z)], dtype=np.float32
                            )
                        except (ValueError, TypeError):
                            xyzs[atom] = np.array(
                                [INVALID_COORDINATE_VALUE] * 3, dtype=np.float32
                            )
                    else:
                        xyzs[atom] = np.array(
                            [INVALID_COORDINATE_VALUE] * 3, dtype=np.float32
                        )
            else:
                for atom in ATOM_NAMES:
                    xyzs[atom] = np.array(
                        [INVALID_COORDINATE_VALUE] * 3, dtype=np.float32
                    )
            return xyzs

        data_list: list[dict] = []
        coords_dict: dict[str, dict] = {}
        n_skipped_invalid = n_skipped_length = 0
        for _, row in df_seq.iterrows():
            target_id = str(row["target_id"])
            # Multi-chain: a colon-delimited `sequence` -> one rnaSequence entity per
            # chain, chains lettered A,B,C,... in order; coords disambiguated by a
            # `chain` column in the coords CSV. No colon -> single chain (plus an
            # optional ligand).
            chain_seqs = [
                s for s in str(row["sequence"]).upper().replace("T", "U").split(":")
            ]
            joined = "".join(chain_seqs)
            n_design = len(joined)
            if any(c in joined for c in INVALID_SEQUENCE_CHARS):
                n_skipped_invalid += 1
                continue
            if self.max_n_token > 0 and n_design > self.max_n_token:
                n_skipped_length += 1
                continue

            # Optional ligand supervision: a
            # `ligand_ccd` column in the sequences CSV (e.g. "GTP") adds a ligand
            # entity to the example and supervises that ligand's atoms from a
            # coords-CSV row whose `resname` equals the CCD code (resid blank).
            # The ligand atoms get tokenized natively (1 atom/token, exactly like
            # inference) and are coordinate-supervised by name via `ligand_xyz`.
            ligand_ccd = str(row.get("ligand_ccd", "") or "").strip().upper()
            gt = df_coords[df_coords["target_id"] == target_id]
            lig_rows = (
                gt[gt["resname"].astype(str).str.upper() == ligand_ccd]
                if ligand_ccd
                else gt.iloc[0:0]
            )

            # Build per-residue xyz dicts, concatenated across chains in entity order
            # (must match SampleDictToFeatures tokenization order). Pad missing atoms.
            sequences = []
            xyz_list = []
            multi_chain = len(chain_seqs) > 1
            for ci, cseq in enumerate(chain_seqs):
                if multi_chain and has_chain_col:
                    chain_letter = chr(ord("A") + ci)
                    gci = gt[gt["chain"].astype(str) == chain_letter]
                else:
                    gci = gt
                g = gci[gci["resid"].notna()].sort_values("resid").set_index("resid")
                for i in range(len(cseq)):
                    xyz_list.append(_residue_xyz(g, i + 1))
                sequences.append(
                    {
                        "rnaSequence": {
                            "sequence": cseq,
                            "count": TOKEN_COUNT_DEFAULT,
                            "msa": {"precomputed_msa_dir": "", "pairing_db": ""},
                        },
                    }
                )

            # Ligand supervised coords (only atoms present in the ligand row, by name).
            ligand_xyz = {}
            if len(lig_rows):
                lr = lig_rows.iloc[0]
                for atom in ATOM_NAMES:
                    x = lr.get(f"{atom}_x_1")
                    y = lr.get(f"{atom}_y_1")
                    z = lr.get(f"{atom}_z_1")
                    if pd.notna(x) and pd.notna(y) and pd.notna(z) and str(x) != "":
                        try:
                            ligand_xyz[atom] = np.array(
                                [float(x), float(y), float(z)], dtype=np.float32
                            )
                        except (ValueError, TypeError):
                            pass

            if ligand_ccd:
                sequences.append(
                    {"ligand": {"ligand": f"CCD_{ligand_ccd}", "count": 1}}
                )

            data_list.append({"sequences": sequences, "name": target_id})
            coords_dict[target_id] = {"seq": joined, "xyz": xyz_list}
            if ligand_xyz:
                coords_dict[target_id]["ligand_xyz"] = ligand_xyz

            # Zero-fill chemmap profiles if the cell enables them: keeps the
            # downstream `process_one` shape-consistent across cells.
            if self.enable_chemical_mapping_1D:
                coords_dict[target_id]["profile_1D"] = np.zeros(
                    (n_design, self.c_out_1D), dtype=np.float32
                )
                coords_dict[target_id]["profile_1D_mask"] = np.zeros(
                    (n_design, self.c_out_1D), dtype=np.int32
                )
            if self.enable_chemical_mapping_2D:
                coords_dict[target_id]["profile_2D"] = np.zeros(
                    (n_design, n_design, self.c_out_2D), dtype=np.float32
                )
                coords_dict[target_id]["profile_2D_mask"] = np.zeros(
                    (n_design, n_design, self.c_out_2D), dtype=np.int32
                )

        logger.info(
            f"[pdb_only] Loaded {len(data_list)} entries from {sequences_csv_fpath} "
            f"(skipped invalid={n_skipped_invalid}, length={n_skipped_length}). "
            f"Atom column types detected in coords CSV: {len(atom_names)}"
        )
        return data_list, coords_dict

    # ==================== Validation Methods ====================

    # ==================== Cropping and Processing Helper Methods ====================

    def _apply_sequence_cropping(
        self,
        single_sample_dict: Mapping[str, Any],
        xyz_dict_list: list[dict],
        seq: str,
        plddt_dict_list: Optional[list[dict]] = None,
    ) -> tuple[
        dict,
        list[dict],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
        int,
        Optional[list[dict]],
    ]:
        """
        Apply random cropping to sequences, coordinates, 1D and 2D profiles.

        Returns:
            (cropped_dict, cropped_coords, cropped_profile_1D, cropped_profile_1D_mask,
             cropped_profile_2D, cropped_profile_2D_mask, crop_start,
             cropped_plddt_dict_list)
        `cropped_plddt_dict_list` is None unless `plddt_dict_list` was supplied
        (atlas_distillation source).
        """
        crop_start = 0  # Default for no cropping
        cropped_profile_1D, cropped_profile_1D_mask = None, None
        cropped_profile_2D, cropped_profile_2D_mask = None, None
        cropped_single_sample_dict = deepcopy(single_sample_dict)
        sample_name = single_sample_dict["name"]

        if len(seq) > self.crop_size and self.crop_size > 0:
            # Determine crop boundaries
            crop_start = np.random.randint(0, len(seq) - self.crop_size + 1)
            crop_end = crop_start + self.crop_size

            # Crop the sequence in the sample dict
            cropped_seq = seq[crop_start:crop_end]
            cropped_single_sample_dict["sequences"][0]["rnaSequence"]["sequence"] = (
                cropped_seq
            )

            # Crop xyz coordinates
            cropped_xyz_dict_list = xyz_dict_list[crop_start:crop_end]
            cropped_plddt_dict_list = (
                plddt_dict_list[crop_start:crop_end]
                if plddt_dict_list is not None
                else None
            )

            # Get and crop 1D chemical mapping profile if available
            cropped_profile_1D, cropped_profile_1D_mask = self._crop_profile_1D(
                sample_name, seq, crop_start, crop_end
            )

            # Get and crop 2D chemical mapping profile if available
            cropped_profile_2D, cropped_profile_2D_mask = self._crop_profile_2D(
                sample_name, seq, crop_start, crop_end
            )
        else:
            cropped_xyz_dict_list = xyz_dict_list
            cropped_plddt_dict_list = plddt_dict_list

            # Handle 1D chemical mapping profile for non-cropped case
            cropped_profile_1D, cropped_profile_1D_mask = self._get_profile_1D(
                sample_name
            )

            # Handle 2D chemical mapping profile for non-cropped case
            cropped_profile_2D, cropped_profile_2D_mask = self._get_profile_2D(
                sample_name
            )

        return (
            cropped_single_sample_dict,
            cropped_xyz_dict_list,
            cropped_profile_1D,
            cropped_profile_1D_mask,
            cropped_profile_2D,
            cropped_profile_2D_mask,
            crop_start,
            cropped_plddt_dict_list,
        )

    def _get_coords_entry(self, sample_name: str) -> Optional[dict]:
        """Get the coords_dict entry of a sample (None when there is no coords_dict)."""
        if self.coords_dict is not None:
            return self.coords_dict.get(sample_name)
        return None

    def _crop_profile_1D(
        self, sample_name: str, seq: str, crop_start: int, crop_end: int
    ) -> Optional[np.ndarray]:
        """Crop 1D chemical mapping profile to match sequence cropping."""
        coords_entry = self._get_coords_entry(sample_name)
        if (
            self.enable_chemical_mapping_1D
            and coords_entry is not None
            and "profile_1D" in coords_entry
        ):
            profile_1D = coords_entry["profile_1D"]
            profile_1D_mask = coords_entry.get("profile_1D_mask", None)
            if len(profile_1D) == len(seq):
                return profile_1D[crop_start:crop_end], profile_1D_mask[
                    crop_start:crop_end
                ]
            else:
                return profile_1D, profile_1D_mask
        return None, None

    def _get_profile_1D(self, sample_name: str) -> Optional[np.ndarray]:
        """Get 1D chemical mapping profile without cropping."""
        coords_entry = self._get_coords_entry(sample_name)
        if (
            self.enable_chemical_mapping_1D
            and coords_entry is not None
            and "profile_1D" in coords_entry
        ):
            profile_1D = coords_entry["profile_1D"]
            profile_1D_mask = coords_entry.get("profile_1D_mask", None)
            return profile_1D, profile_1D_mask
        return None, None

    def _crop_profile_2D(
        self, sample_name: str, seq: str, crop_start: int, crop_end: int
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Crop 2D chemical mapping profile to match sequence cropping."""
        coords_entry = self._get_coords_entry(sample_name)
        if (
            self.enable_chemical_mapping_2D
            and coords_entry is not None
            and "profile_2D" in coords_entry
        ):
            profile_2D = coords_entry["profile_2D"]
            profile_2D_mask = coords_entry.get("profile_2D_mask", None)
            if len(profile_2D) == len(seq):
                # Crop both dimensions for 2D profile: [N_res, N_res, N_conditions_2d]
                cropped_profile_2D = profile_2D[
                    crop_start:crop_end, crop_start:crop_end, :
                ]
                cropped_profile_2D_mask = (
                    profile_2D_mask[crop_start:crop_end, crop_start:crop_end, :]
                    if profile_2D_mask is not None
                    else None
                )
                return cropped_profile_2D, cropped_profile_2D_mask
            else:
                return profile_2D, profile_2D_mask
        return None, None

    def _get_profile_2D(
        self, sample_name: str
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Get 2D chemical mapping profile without cropping."""
        coords_entry = self._get_coords_entry(sample_name)
        if (
            self.enable_chemical_mapping_2D
            and coords_entry is not None
            and "profile_2D" in coords_entry
        ):
            profile_2D = coords_entry["profile_2D"]
            profile_2D_mask = coords_entry.get("profile_2D_mask", None)
            return profile_2D, profile_2D_mask
        return None, None

    def _read_msa_file(self, target_id: str) -> Optional[list[str]]:
        """
        Read MSA sequences from {target_id}.MSA.fasta file.

        Args:
            target_id: Target identifier for filename construction.

        Returns:
            List of RNA sequences (with gaps '-') or None if unavailable.

        Format:
            Standard FASTA with RNA nucleotides (A,C,G,U,N) and gaps (-).
        """
        if not self.enable_msa or not self.rna_msa_dir:
            return None

        msa_file_path = self.rna_msa_dir / f"{target_id}.MSA.fasta"
        if not msa_file_path.exists():
            logger.debug(f"MSA file not found for target {target_id}: {msa_file_path}")
            return None

        try:
            sequences = []
            with open(msa_file_path, "r") as f:
                current_seq = ""
                for line in f:
                    line = line.strip()
                    if line.startswith(">"):
                        if current_seq:
                            sequences.append(current_seq)
                            current_seq = ""
                    else:
                        current_seq += line

                # Add the last sequence
                if current_seq:
                    sequences.append(current_seq)

            return sequences if sequences else None

        except (IOError, OSError) as e:
            logger.warning(f"Error reading MSA file for target {target_id}: {e}")
            return None

    # ==================== Coordinate Building Methods ====================

    def _build_coordinates_and_masks(
        self,
        token_array: TokenArray,
        atom_array: AtomArray,
        cropped_xyz_dict_list: list[dict],
        cropped_plddt_dict_list: Optional[list[dict]] = None,
    ) -> tuple[list[np.ndarray], list[int], Optional[list[float]]]:
        """
        Extract atomic coordinates and validity masks from coordinate dictionaries.

        For atlas-distillation training, also extracts a parallel per-atom pLDDT
        list. When `self.distillation_plddt_threshold > 0`, additionally zeros out
        `coordinate_mask_list[i]` for atoms whose pLDDT < threshold: repurposes
        the existing structure-loss masking to skip low-confidence atoms in
        teacher-student training. Note that this also disables the
        ExperimentallyResolvedLoss head (gated in loss_rna.py on
        `feat_dict["is_distillation"]`) so the model doesn't learn to predict
        masked atoms as unresolved.

        Returns:
            (coordinate_list, coordinate_mask_list, per_atom_plddt_list)
            per_atom_plddt_list is None when `cropped_plddt_dict_list is None`.
        """
        coordinate_list = []
        coordinate_mask_list = []
        per_atom_plddt_list: Optional[list[float]] = (
            [] if cropped_plddt_dict_list is not None else None
        )

        for token_idx, token in enumerate(token_array):
            for atom_idx in token.atom_indices:
                atom = atom_array[atom_idx]
                if atom.atom_name in cropped_xyz_dict_list[token_idx]:
                    coord = cropped_xyz_dict_list[token_idx][atom.atom_name]
                    # Check for invalid coordinates (missing atoms marked with large negative values)
                    if coord[0] <= INVALID_COORDINATE_VALUE:
                        coordinate_list.append(ZERO_COORDINATE.copy())
                        coordinate_mask_list.append(0)
                    else:
                        coordinate_list.append(coord)
                        coordinate_mask_list.append(1)
                else:
                    # Missing atom - add zero coordinates and mask as invalid
                    coordinate_list.append(ZERO_COORDINATE.copy())
                    coordinate_mask_list.append(0)

                if per_atom_plddt_list is not None:
                    per_atom_plddt_list.append(
                        float(
                            cropped_plddt_dict_list[token_idx].get(atom.atom_name, 0.0)
                        )
                    )

        # Distillation per-atom pLDDT gate. Zero out coordinate_mask entries
        # where pLDDT < threshold. SmoothLDDT / MSE / Bond / Distogram / PDE /
        # PAE / PLDDT loss heads all respect coordinate_mask; the
        # ExperimentallyResolvedLoss head is separately gated on
        # is_distillation in loss_rna.py (would otherwise be miseducated to
        # predict masked atoms as physically unresolved).
        if per_atom_plddt_list is not None and self.distillation_plddt_threshold > 0.0:
            thresh = self.distillation_plddt_threshold
            for idx, p in enumerate(per_atom_plddt_list):
                if p < thresh:
                    coordinate_mask_list[idx] = 0

        return coordinate_list, coordinate_mask_list, per_atom_plddt_list

    # ==================== MSA Feature Methods ====================

    def _create_msa_features(
        self,
        single_sample_dict: Mapping[str, Any],
        atom_array: AtomArray,
        token_array: TokenArray,
        crop_start: int = 0,
        crop_end: Optional[int] = None,
    ) -> dict:
        """
        Generate MSA features from FASTA files with cropping alignment.

        Nucleotide Encoding:
            Local indices: A=0, G=1, C=2, U=3, N=4, gap=5
            Unified indices: A=21, G=22, C=23, U=24, N=25, gap=31

        Args:
            single_sample_dict: Sample dict with cropped target sequence.
            atom_array: AtomArray (unused).
            token_array: TokenArray (unused).
            crop_start: MSA crop start position.
            crop_end: MSA crop end position (None if no cropping).

        Returns:
            Dict with keys: msa, has_deletion, deletion_value, deletion_mean,
            profile, rna_unpair_num_alignments. Empty dict if no MSA available.

        Note:
            MSA sequences cropped to match target sequence length.
            Profile is 32D covering proteins (0-20), RNA (21-25), DNA (26-30), gap (31).
        """
        sample_name = single_sample_dict["name"]
        if self.msa_explicit_dropout > 0 and random.random() < self.msa_explicit_dropout:
            return {}  # query-only dummy MSA, as the PDB cells' explicit_dropout

        # Read MSA sequences for this target
        msa_sequences = self._read_msa_file(sample_name)
        if not msa_sequences:
            # Return empty MSA features if no data available
            logger.debug(f"No MSA data available for {sample_name}")
            return {}
        if len(msa_sequences) > self.rna_msa_seq_limit:
            msa_sequences = msa_sequences[: self.rna_msa_seq_limit]

        try:
            from nucleo.data.constants import RNA_NT_TO_ID

            # The sequence in single_sample_dict is already cropped, so use it as-is
            sequence = single_sample_dict["sequences"][0]["rnaSequence"]["sequence"]
            seq_len = len(sequence)

            num_msa_seq = len(msa_sequences)

            # Use official RNA mapping that includes gap character at index 5
            rna_mapping_with_gap = RNA_NT_TO_ID

            # Create MSA feature arrays for cropped sequence length using unified residue indices
            # MSA embedder expects integer indices in unified residue space (converts to one-hot internally)
            from nucleo.data.constants import RNA_STD_RESIDUES, STD_RESIDUES_WITH_GAP

            # Mapping from local RNA_NT_TO_ID indices to unified system indices
            rna_local_to_unified = {
                0: RNA_STD_RESIDUES["A"],  # A: 0 -> 21
                1: RNA_STD_RESIDUES["G"],  # G: 1 -> 22
                2: RNA_STD_RESIDUES["C"],  # C: 2 -> 23
                3: RNA_STD_RESIDUES["U"],  # U: 3 -> 24
                4: RNA_STD_RESIDUES["N"],  # N: 4 -> 25
                5: STD_RESIDUES_WITH_GAP["-"],  # Gap: 5 -> 31
            }

            # Create MSA array with integer indices in unified 32D space
            # MSA embedder expects int64 indices, not one-hot encoding
            msa_array = np.full(
                (num_msa_seq, seq_len), 25, dtype=np.int64
            )  # Default to 'N' (index 25)

            for seq_idx, msa_seq in enumerate(msa_sequences):
                # Apply cropping to MSA sequences to match target sequence cropping
                if crop_end is not None:
                    # Crop MSA sequence to match target sequence cropping
                    msa_seq_cropped = (
                        msa_seq[crop_start:crop_end]
                        if len(msa_seq) > crop_start
                        else msa_seq
                    )
                else:
                    msa_seq_cropped = msa_seq

                for pos_idx, nucleotide in enumerate(msa_seq_cropped):
                    if pos_idx < seq_len:  # Ensure we don't exceed sequence length
                        # Map nucleotide to local index first, then to unified index
                        local_idx = rna_mapping_with_gap.get(nucleotide.upper(), 4)
                        unified_idx = rna_local_to_unified[local_idx]
                        # Store unified index directly
                        msa_array[seq_idx, pos_idx] = unified_idx

            # Create deletion features based on gap characters (index 31 in unified space)
            gap_idx = STD_RESIDUES_WITH_GAP["-"]  # Index 31
            has_deletion = (msa_array == gap_idx).astype(
                np.bool_
            )  # True where gaps are present

            # Apply arctan transformation to deletion counts for consistency with standard pipeline
            # Since we have binary gap presence (0 or 1), this maps: 0 -> 0, 1 -> ~0.187
            deletion_counts = has_deletion.astype(
                np.float32
            )  # Treat gap presence as count=1
            deletion_value = (2 / np.pi) * np.arctan(
                deletion_counts / 3
            )  # Standard arctan transform

            # Calculate deletion_mean (mean deletion probability across MSA sequences)
            deletion_mean = np.mean(deletion_value, axis=0).astype(
                np.float32
            )  # Shape: (seq_len,)

            # Create unified 32-dimensional profile by averaging MSA (including gaps)
            # Profile covers all residue types: proteins (0-20) + RNA (21-25) + DNA (26-30) + gap (31)
            # This matches the standard _make_msa_profile implementation used in InferenceMSAFeaturizer
            all_res_types = np.arange(32)
            res_type_hits = msa_array[..., None] == all_res_types[None, ...]
            res_type_counts = res_type_hits.sum(axis=0)
            profile = (res_type_counts / num_msa_seq).astype(np.float32)

            # Create MSA feature dictionary
            msa_features = {
                "msa": msa_array,
                "has_deletion": has_deletion,
                "deletion_value": deletion_value,
                "deletion_mean": deletion_mean,
                "profile": profile,
                "rna_unpair_num_alignments": np.array([num_msa_seq], dtype=np.int32),
            }

            logger.debug(
                f"Created MSA features for {sample_name} with {num_msa_seq} sequences"
            )
            return msa_features

        except Exception as e:
            logger.warning(f"Error generating MSA features for {sample_name}: {e}")
            return {}

    # ==================== Main Processing Pipeline ====================

    def process_one(
        self,
        single_sample_dict: Mapping[str, Any],
        sample_idx: Optional[int] = None,
    ) -> tuple[dict, AtomArray, dict]:
        """
        Transform raw RNA sample into model-ready features.

        Pipeline: cropping → feature extraction → MSA/template generation →
                 coordinate building → assembly

        Args:
            single_sample_dict: Sample dict with name and sequences.
            sample_idx: Sample index (required for lazy loading mode).

        Returns:
            (data_dict, atom_array, entity_poly_type) where data_dict contains:
                input_feature_dict, coordinate, coordinate_mask, N_* counters,
                sample_name, profile_1D (if enabled).
        """
        # Extract basic sequence and coordinate information
        try:
            sample_name = single_sample_dict["name"]
            seq = single_sample_dict["sequences"][0]["rnaSequence"]["sequence"]

            xyz_dict_list = self.coords_dict[sample_name]["xyz"]

        except KeyError as e:
            raise KeyError(f"Missing required data for sample processing: {e}") from e
        except IndexError as e:
            raise ValueError(f"Invalid sample data structure: {e}") from e

        # Pull per-atom pLDDT for atlas-distillation. None for every other source.
        plddt_dict_list: Optional[list[dict]] = None
        if self.source == "atlas_distillation" and self.coords_dict is not None:
            plddt_dict_list = self.coords_dict[sample_name].get("plddt")

        # Apply sequence cropping if needed
        (
            cropped_single_sample_dict,
            cropped_xyz_dict_list,
            cropped_profile_1D,
            cropped_profile_1D_mask,
            cropped_profile_2D,
            cropped_profile_2D_mask,
            crop_start,
            cropped_plddt_dict_list,
        ) = self._apply_sequence_cropping(
            single_sample_dict, xyz_dict_list, seq, plddt_dict_list=plddt_dict_list
        )

        # Generate molecular features from cropped data
        sample2feat = SampleDictToFeatures(cropped_single_sample_dict)
        features_dict, atom_array, token_array = sample2feat.get_feature_dict()

        # Add specialized mask features for different model components
        features_dict["distogram_rep_atom_mask"] = torch.tensor(
            atom_array.distogram_rep_atom_mask, dtype=torch.long
        )
        entity_poly_type = sample2feat.entity_poly_type

        # ITT ligand-supervision (read_pdb_only_dataset + ligand_ccd): the RNA
        # residues fill xyz token-slots 0..n_rna-1; ligand atom-tokens follow.
        # Pad the per-token xyz list to full token length with the ligand's
        # supervised coords so _build_coordinates_and_masks can match each
        # ligand atom by name (supervised base atoms → mask 1, the rest → 0).
        lig_xyz = (self.coords_dict or {}).get(sample_name, {}).get("ligand_xyz")
        if lig_xyz is not None:
            while len(cropped_xyz_dict_list) < len(token_array):
                cropped_xyz_dict_list.append(lig_xyz)

        # Build coordinate arrays and validity masks (the pLDDT gate of distillation labels is applied to the mask)
        coordinate_list, coordinate_mask_list, _ = (
            self._build_coordinates_and_masks(
                token_array,
                atom_array,
                cropped_xyz_dict_list,
                cropped_plddt_dict_list=cropped_plddt_dict_list,
            )
        )

        # Generate MSA features with cropping alignment
        # Calculate crop_end if cropping was applied (indicated by sequence length difference)
        original_seq_len = len(
            single_sample_dict["sequences"][0]["rnaSequence"]["sequence"]
        )
        cropped_seq_len = len(
            cropped_single_sample_dict["sequences"][0]["rnaSequence"]["sequence"]
        )
        crop_end = (
            crop_start + cropped_seq_len if cropped_seq_len < original_seq_len else None
        )
        msa_features = self._create_msa_features(
            cropped_single_sample_dict, atom_array, token_array, crop_start, crop_end
        )

        # The MSA of a sample without one is its own sequence.
        if len(msa_features) == 0:
            features_dict = make_dummy_feature(features_dict=features_dict, dummy_feats=["msa"])
        else:
            features_dict.update(dict_to_tensor(msa_features))

        # Explicit conditioning from a JSON (specific restraints, not GT leaks), merged before
        # data_type_transform so it is converted like every other feature. __init__ always
        # sets the attribute, so it is read directly: an AttributeError here is a real bug.
        if self.conditioning_json:
            features_dict.update(
                self._build_explicit_conditioning(
                    features_dict, atom_array, sample_name
                )
            )

        # Transform features to appropriate data types
        feat = data_type_transform(feat_or_label_dict=features_dict)

        # Assemble final data dictionary with all required components
        data = self._assemble_final_data(
            feat,
            coordinate_list,
            coordinate_mask_list,
            entity_poly_type,
            token_array,
            cropped_profile_1D,
            cropped_profile_1D_mask,
            cropped_profile_2D,
            cropped_profile_2D_mask,
        )
        return data, atom_array, entity_poly_type

    # ==================== Data Assembly Helper Methods ====================

    def _compute_molecular_statistics(self, feat: dict) -> dict:
        """Compute atom and token counts for each molecular type (ligand, protein, dna, rna)."""
        stats = {}
        for mol_type in ["ligand", "protein", "dna", "rna"]:
            mol_type_mask = feat[f"is_{mol_type}"].bool()
            stats[f"{mol_type}/atom"] = int(mol_type_mask.sum(dim=-1).item())
            stats[f"{mol_type}/token"] = len(
                torch.unique(feat["atom_to_token_idx"][mol_type_mask])
            )
        return stats

    def _format_statistics_key(self, key: str) -> str:
        """Convert 'molecule_type/unit' to 'N_abbreviated_type_unit' format."""
        type_, unit = key.split("/")
        if type_ == "protein":
            type_ = "prot"
        elif type_ == "ligand":
            type_ = "lig"
        # dna and rna remain unchanged
        return f"N_{type_}_{unit}"

    def _build_explicit_conditioning(
        self,
        features_dict: dict,
        atom_array,
        sample_name: str,
    ) -> dict:
        """The conditioning of one sample of inference-time training, from a file in the shape of a prediction
        input's `conditioning` block (one block, or one per sample name).

        `itt_motif` gets no template featurizer (dataloader_rna.py): its conditioning is what the file asks for, built
        by the function prediction uses, so training and prediction see the same features for the same block.
        Stricter than prediction: a key this path does not apply (_ITT_KEYS), a contact pair, a template or a
        distance map that reaches no token of the query, or a file that gives no feature at all, is a ValueError
        where prediction logs and goes on, so a run never trains toward other restraints than the ones asked for.

        Returns torch tensors to merge into `features_dict` before data_type_transform. Integer features keep the
        builders' int32.
        """
        spec = ConditioningSpec.from_file(self.conditioning_json, sample_name)
        not_applied = sorted(spec.keys - _ITT_KEYS)
        if not_applied:
            raise ValueError(
                f"{self.conditioning_json}: inference-time training does not apply the conditioning keys "
                f"{not_applied}. It applies {sorted(_ITT_KEYS)}. Remove the others: training without a field that "
                f"prediction then applies gives the two different inputs."
            )
        tokens = QueryTokens.from_features(features_dict, atom_array)
        try:
            cond = build_conditioning(
                spec,
                tokens,
                atom_array,
                max_atom_templates=self.max_atom_templates,
                unmapped="raise",
            )
        except ValueError as e:
            raise ValueError(f"{self.conditioning_json}: {e}") from e
        if not cond:
            raise ValueError(
                f"{self.conditioning_json}: no recognised conditioning keys for {sample_name!r}. "
                f"Expected any of contact_pairs / template_cif / atom_template_cif / custom_distogram_npz."
            )
        logger.info(f"[Nucleo ITT conditioning] {sample_name}: n_tokens={len(tokens)}, {_describe_conditioning(cond)}")
        return {key: torch.as_tensor(np.asarray(value)) for key, value in cond.items()}

    def _assemble_final_data(
        self,
        feat: dict,
        coordinate_list: list[np.ndarray],
        coordinate_mask_list: list[int],
        entity_poly_type: dict,
        token_array: TokenArray,
        cropped_profile_1D: Optional[np.ndarray],
        cropped_profile_1D_mask: Optional[np.ndarray],
        cropped_profile_2D: Optional[np.ndarray],
        cropped_profile_2D_mask: Optional[np.ndarray],
    ) -> dict:
        """
        Assemble complete data dictionary with features, coordinates, and statistics.

        Returns:
            Dict with input_feature_dict, coordinates, N_* counters, and chemical profiles (1D and 2D).
        """
        data = {"input_feature_dict": feat}

        # Add identity atom permutation list (RNA has no symmetric atoms)
        # Indices are residue-relative: each atom maps to its position within its residue
        N_atom = feat["atom_to_token_idx"].shape[0]
        ref_space_uid = feat["ref_space_uid"]
        atom_perm_list = []
        residue_counter = 0
        prev_uid = None
        for i in range(N_atom):
            uid = ref_space_uid[i].item()
            if uid != prev_uid:
                residue_counter = 0
                prev_uid = uid
            atom_perm_list.append([residue_counter])
            residue_counter += 1
        feat["atom_perm_list"] = atom_perm_list

        # Calculate basic dimensions
        N_token = feat["token_index"].shape[0]
        N_msa = feat["msa"].shape[0]
        N_asym = len(torch.unique(feat["asym_id"]))

        # Add basic dimension counters
        data.update(
            {
                "N_asym": torch.tensor([N_asym]),
                "N_token": torch.tensor([N_token]),
                "N_atom": torch.tensor([N_atom]),
                "N_msa": torch.tensor([N_msa]),
            }
        )

        # Add molecular type statistics
        stats = self._compute_molecular_statistics(feat)
        stat_keys = [
            "protein/atom",
            "ligand/atom",
            "dna/atom",
            "rna/atom",
            "protein/token",
            "ligand/token",
            "dna/token",
            "rna/token",
        ]
        data.update(
            {
                self._format_statistics_key(k): torch.tensor([stats[k]])
                for k in stat_keys
            }
        )

        # Add entity type information
        data["entity_poly_type"] = entity_poly_type

        # Add coordinate data
        data["coordinate"] = torch.from_numpy(np.array(coordinate_list)).float()
        data["coordinate_mask"] = torch.from_numpy(
            np.array(coordinate_mask_list)
        ).long()

        # Atlas-distillation flag: loss_rna.py skips the four confidence-head losses
        # (plddt / pde / pae / resolved) on distillation batches, since those heads are
        # calibrated against experimental structures, not teacher predictions. The -1
        # resolution sentinel also drops the confidence pathway through the loss's
        # resolution range filter.
        if self.is_distillation:
            feat["is_distillation"] = torch.tensor([1], dtype=torch.long)
            feat["resolution"] = torch.tensor([-1.0], dtype=torch.float32)
        else:
            feat["is_distillation"] = torch.tensor([0], dtype=torch.long)

        # Add chemical mapping profile if enabled
        if self.enable_chemical_mapping_1D:
            if cropped_profile_1D is not None:
                data["profile_1D"] = torch.from_numpy(cropped_profile_1D).float()
            else:
                # Create dummy profile with zeros for missing data
                data["profile_1D"] = torch.zeros(
                    N_token, self.c_out_1D, dtype=torch.float32
                )

        if self.enable_chemical_mapping_1D:
            if cropped_profile_1D_mask is not None:
                data["profile_1D_mask"] = torch.from_numpy(
                    cropped_profile_1D_mask
                ).long()
            else:
                # Create dummy mask with zeros for missing data
                data["profile_1D_mask"] = torch.zeros(
                    N_token, self.c_out_1D, dtype=torch.long
                )

        # Add 2D chemical mapping profile if enabled
        if self.enable_chemical_mapping_2D:
            if cropped_profile_2D is not None:
                data["profile_2D"] = torch.from_numpy(cropped_profile_2D).float()
            else:
                # Create dummy profile with zeros for missing data
                data["profile_2D"] = torch.zeros(
                    N_token, N_token, self.c_out_2D, dtype=torch.float32
                )

        if self.enable_chemical_mapping_2D:
            if cropped_profile_2D_mask is not None:
                data["profile_2D_mask"] = torch.from_numpy(
                    cropped_profile_2D_mask
                ).long()
            else:
                # Create dummy mask with zeros for missing data
                data["profile_2D_mask"] = torch.zeros(
                    N_token, N_token, self.c_out_2D, dtype=torch.long
                )

        return data

    # ==================== Dataset Interface Methods ====================

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, idx: int) -> dict:
        """
        Retrieve and process RNA sample for model input.

        Args:
            idx: Sample index (0-based).

        Returns:
            dict with input_feature_dict, coordinate, coordinate_mask, N_* counters,
            sample_name, sample_index, profile_1D, profile_1D_mask (if enabled).
        """
        try:
            single_sample_dict = self.data_list[idx].copy()
        except IndexError:
            raise IndexError(
                f"Sample index {idx} out of range (dataset size: {len(self.data_list)})"
            )

        try:
            data, atom_array, entity_poly_type = self.process_one(
                single_sample_dict, sample_idx=idx
            )
            data["sample_name"] = single_sample_dict["name"]
            data["sample_index"] = idx
        except Exception as e:
            logger.error(
                f"Failed to process sample {idx} ({single_sample_dict.get('name', 'unknown')}): {e}"
            )
            raise

        return data
