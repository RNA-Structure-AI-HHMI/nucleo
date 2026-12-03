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

"""The template featurizer of the training and evaluation loader.

BaseSingleDataset calls a PerChainTemplateFeaturizer once per entry, on the whole structure, and crops afterwards.
It builds the conditioning features that come from the entry itself: searched templates, read from the per-chain CSV
files of the set's template folder, and in training the inputs cut from the true structure (its contact map, an atom
template, the structure as its own template). The sources are the modules of nucleo/data/conditioning/.

Slots and chains. A template slot covers one chain: the templates of chain A and of chain B come from unrelated
structures, so a slot holding both would show a meaningless distance between them. The chains take turns (A's first
template, B's first, A's second, ...) until `max_templates` slots are planned. A chain here is a label chain: the
copies A and A.1 of an assembly get slots of their own, drawn from the one file of their author chain.
"""

from __future__ import annotations

import random
import zlib
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from nucleo.data.conditioning.atom_template import AtomTemplateSlotSettings, atom_template_from_structure
from nucleo.data.conditioning.contact_regimes import CONTACT_REGIMES, ContactThresholds, contact_map_from_structure
from nucleo.data.conditioning.slots import interleave
from nucleo.data.conditioning.template_csv import (
    GT_MANIFEST_NAME,
    TEMPLATE_SETTINGS,
    TemplateGate,
    TemplateGTColumnsError,
    check_gt_floor_pool,
    csv_template_slots,
    read_template_csv,
    select_templates,
    template_slots_from_csv_files,
)
from nucleo.data.conditioning.template_gt import ground_truth_template_slots
from nucleo.data.conditioning.tokens import QueryTokens
from nucleo.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = ["GT_MANIFEST_NAME", "PerChainTemplateFeaturizer", "TemplateGTColumnsError", "build_template_featurizer"]

_NO_ATOMS = np.zeros(0, dtype=int)


@contextmanager
def _numpy_seeded_by(key: str, *, enabled: bool):
    """Inside the block `numpy.random` is seeded by `key`; afterwards its state is what it was. Off unless `enabled`."""
    if not enabled:
        yield
        return
    state = np.random.get_state()
    np.random.seed(zlib.crc32(key.encode()))
    try:
        yield
    finally:
        np.random.set_state(state)


class PerChainTemplateFeaturizer:
    """The conditioning features of one entry of a training or evaluation set.

    Training (`inference_mode` False): every chain gets a random number of its templates in random order, residue
    dropout thins them, and the `leak_*` probabilities add inputs cut from the true structure. Evaluation
    (`inference_mode` True): the first `max_templates` templates of each chain, in file order, and no draw from the
    global random states.

    A call returns numpy arrays over all tokens of the entry:
      template_coords       [max_templates, N_token, 3] float32
      template_coords_mask  [max_templates, N_token] int32
      n_templates           the slots with a position
    and, when the true structure is shown, contact_map and contact_map_mask [N_token, N_token] int32,
    atom_template_coords [T, N_atom, 3] float32, atom_template_mask [T, N_atom] int32 and n_atom_templates.
    """

    def __init__(
        self,
        templates_dir: "str | None" = None,
        max_templates: int = 4,
        mol_types: set[str] | None = None,
        inference_mode: bool = False,
        template_residue_dropout_3D: float = 0.0,
        template_explicit_dropout_3D: float = 0.0,
        leak_gt_probability: float = 0.0,
        leak_gt_noise_std: float = 0.5,
        leak_gt_dropout: float = 0.15,
        leak_contact_probability: float = 0.0,
        contact_dropout: float = 0.15,
        contact_nuc_threshold: float = 12.0,
        contact_ligand_threshold: float = 10.0,
        contact_protein_threshold: float = 12.0,
        contact_intraligand_threshold: float = 4.0,
        contact_no_interaction_threshold: float = 60.0,
        leak_atom_template_probability: float = 0.0,
        atom_template_noise_std: float = 0.0,
        atom_template_pocket_threshold: float = 6.0,
        atom_template_interface_threshold: float = 6.0,
        max_atom_templates: int = 3,
        atom_template_min_slot_atoms: int = 30,
        atom_template_max_slot_atoms: int = 300,
        contact_regimes: Optional[dict] = None,
        contact_ss_dir: Optional[str] = None,
        min_similarity: float = 0.0,
        template_gate_feature: str = "similarity",
        max_template_pool: "int | None" = None,
        template_min_aligned: int = 0,
        template_min_aligned_frac: "float | None" = None,
        template_gt_floor: "dict | None" = None,
        template_dedup_identical: bool = False,
        template_homolog_fallback: "dict | None" = None,
        template_dedup_skip_missing: bool = False,
        gate: Optional[TemplateGate] = None,
    ):
        """
        templates_dir, max_templates, mol_types: the folder of per-chain CSV files, the number of slots, and the
            molecule types whose chains get templates (default RNA). Without a folder no template is searched and
            the featurizer serves the `leak_*` inputs only.
        template_residue_dropout_3D, template_explicit_dropout_3D: training; the share of tokens dropped from each
            slot, and the probability that a sample gets no searched template.
        max_template_pool: training; draw from the first N templates the gate passes (None: all).
        gate: which templates of a file are fed (conditioning.template_csv.TemplateGate). Without it the gate is
            built from its fields given one by one: min_similarity, template_gate_feature, template_min_aligned,
            template_min_aligned_frac, template_gt_floor, template_dedup_identical, template_homolog_fallback,
            template_dedup_skip_missing.
        leak_gt_probability, leak_gt_noise_std, leak_gt_dropout: the true structure as the template
            (conditioning.template_gt).
        leak_contact_probability, contact_dropout, contact_*_threshold, contact_regimes, contact_ss_dir: the
            contact map of the true structure (conditioning.contact_regimes); `contact_ss_dir` holds the base-pair
            records of the "ss" regime.
        leak_atom_template_probability, atom_template_*, max_atom_templates: an atom template from the true
            structure (conditioning.atom_template).
        """
        self.templates_dir = Path(templates_dir) if templates_dir else None
        self.max_templates = max_templates if templates_dir else 0
        self.mol_types = mol_types if mol_types is not None else {"rna"}
        self.inference_mode = inference_mode
        self.template_residue_dropout_3D = float(template_residue_dropout_3D)
        self.template_explicit_dropout_3D = float(template_explicit_dropout_3D)
        self.max_template_pool = int(max_template_pool) if max_template_pool else None
        self.gate = gate if gate is not None else TemplateGate(
            feature=template_gate_feature,
            min_score=min_similarity,
            min_aligned=template_min_aligned,
            min_aligned_frac=template_min_aligned_frac,
            homolog_fallback=template_homolog_fallback,
            gt_floor=template_gt_floor,
            dedup_identical=template_dedup_identical,
            dedup_skip_missing=template_dedup_skip_missing,
        )

        self.leak_gt_probability = leak_gt_probability
        self.leak_gt_noise_std = leak_gt_noise_std
        self.leak_gt_dropout = leak_gt_dropout

        self.leak_contact_probability = leak_contact_probability
        self.contact_dropout = contact_dropout
        self.contact_nuc_threshold = contact_nuc_threshold
        self.contact_ligand_threshold = contact_ligand_threshold
        self.contact_protein_threshold = contact_protein_threshold
        self.contact_intraligand_threshold = contact_intraligand_threshold
        self.contact_no_interaction_threshold = float(contact_no_interaction_threshold)
        self.contact_regimes = {k: float(v) for k, v in dict(contact_regimes or {}).items() if float(v) > 0}
        bad = set(self.contact_regimes) - set(CONTACT_REGIMES)
        if bad:
            raise ValueError(f"contact_regimes: unknown regimes {sorted(bad)}")
        self.contact_ss_dir = contact_ss_dir

        self.leak_atom_template_probability = leak_atom_template_probability
        self.atom_template_noise_std = atom_template_noise_std
        self.atom_template_pocket_threshold = atom_template_pocket_threshold
        self.atom_template_interface_threshold = atom_template_interface_threshold
        self.max_atom_templates = int(max_atom_templates)
        self.atom_template_min_slot_atoms = int(atom_template_min_slot_atoms)
        self.atom_template_max_slot_atoms = int(atom_template_max_slot_atoms)

        self._warned_missing_gate_cols: set = set()
        # Lookups of per-chain template files and the misses, by the molecule type of the author chain. Counted per
        # process: DataLoader workers restart every epoch, so in training these are per worker and epoch. Only RNA
        # misses are logged (a gap in the template folder); DNA chains have no file in the RNA-only sets.
        self.file_lookups: Counter = Counter()
        self.files_missing: Counter = Counter()
        self.missing_files: set = set()

    # The fields of the gate under the names the keyword arguments gave them.
    min_similarity = property(lambda self: self.gate.min_score)
    gate_feature = property(lambda self: self.gate.feature)
    min_aligned = property(lambda self: self.gate.min_aligned)
    min_aligned_frac = property(lambda self: self.gate.min_aligned_frac)
    gt_floor = property(lambda self: self.gate.gt_floor)
    dedup_identical = property(lambda self: self.gate.dedup_identical)
    dedup_skip_missing = property(lambda self: self.gate.dedup_skip_missing)
    homolog_fallback = property(lambda self: self.gate.homolog_fallback)

    @property
    def contact_thresholds(self) -> ContactThresholds:
        """The distance thresholds (angstrom) of the training contact map, from the current attributes."""
        return ContactThresholds(
            nucleotide=self.contact_nuc_threshold,
            ligand=self.contact_ligand_threshold,
            protein=self.contact_protein_threshold,
            intra_ligand=self.contact_intraligand_threshold,
            far_apart=self.contact_no_interaction_threshold,
        )

    @property
    def atom_template_slots(self) -> AtomTemplateSlotSettings:
        """The slot settings of the training atom template, from the current attributes."""
        return AtomTemplateSlotSettings(
            max_slots=self.max_atom_templates,
            min_slot_atoms=self.atom_template_min_slot_atoms,
            max_slot_atoms=self.atom_template_max_slot_atoms,
            pocket_threshold=self.atom_template_pocket_threshold,
            interface_threshold=self.atom_template_interface_threshold,
        )

    # ------------------------------------------------------------------
    # One entry of a set
    # ------------------------------------------------------------------

    def __call__(
        self,
        bioassembly_dict: dict,
        selected_indices: Optional[np.ndarray],
        entity_to_asym_id_int: dict,
    ) -> dict:
        """The conditioning features of one entry, over all its tokens (the crop comes after).

        `selected_indices` are the token indices of the crop, None for the whole entry: in training only a chain with
        a token in the crop gets slots. Returns {} for an entry without conditioning.

        The numbered steps are the order of the random draws on the training path. Reordering them changes every
        training batch; tests/test_conditioning_draw_order.py pins the sequence.
        """
        entry = bioassembly_dict["pdb_id"].upper()
        atom_array = bioassembly_dict["atom_array"]
        tokens = QueryTokens.from_token_array(bioassembly_dict["token_array"], atom_array)
        training = not self.inference_mode
        extras: dict = {}

        # 1. The contact map of the true structure.
        if self._coin(self.leak_contact_probability):
            extras.update(
                contact_map_from_structure(
                    tokens,
                    atom_array,
                    self.contact_thresholds,
                    regimes=self.contact_regimes if training else None,
                    dropout=self.contact_dropout,
                    dssr_dir=self.contact_ss_dir,
                    entry=entry,
                )
            )

        # 2. An atom template from the true structure. In inference mode (a direct caller only: the loader gives
        #    evaluation sets no ground-truth inputs) the choice of atoms is seeded by the entry.
        if self._coin(self.leak_atom_template_probability):
            with _numpy_seeded_by(entry, enabled=self.inference_mode):
                extras.update(
                    atom_template_from_structure(
                        tokens, atom_array, self.atom_template_slots, noise_std=self.atom_template_noise_std
                    )
                )

        # 3. The true structure as the template: it replaces the searched templates.
        if self._coin(self.leak_gt_probability):
            slots = ground_truth_template_slots(
                tokens,
                atom_array,
                self.mol_types,
                self.max_templates,
                noise_std=self.leak_gt_noise_std,
                dropout=self.leak_gt_dropout,
            )
            return {**slots.as_features(), **extras}  # the slots are not compacted

        # 4. Training: a sample without any searched template.
        if training and self._coin(self.template_explicit_dropout_3D):
            return extras

        # 5. Searched templates: one file per author chain, one draw per label chain in sorted order.
        author_chain = self._templated_chains(tokens)
        if not author_chain:
            return extras
        per_chain = self._templates_per_chain(entry, tokens, author_chain)

        # 6. Which chains get slots first. Training: the chains of the crop, shuffled.
        order = self._chain_order(tokens, author_chain, selected_indices)
        plan = interleave(order, per_chain, self.max_templates)
        slots = csv_template_slots(plan, tokens, self.max_templates)

        # 7. Training: residue dropout, one draw over all tokens for each planned slot.
        if training and self.template_residue_dropout_3D > 0:
            for slot in range(len(plan)):
                slots.clear(slot, np.random.random(len(tokens)) < self.template_residue_dropout_3D)
        return {**slots.as_features(), **extras}  # the slots are not compacted

    @staticmethod
    def _coin(probability: float) -> bool:
        """One `random.random()` draw, and none at probability 0."""
        return probability > 0 and random.random() < probability

    def _templated_chains(self, tokens: QueryTokens) -> dict:
        """{label chain: its author chain} of the chains whose molecule type gets templates."""
        author_chain: dict = {}
        for chain, auth, mol_type in zip(tokens.chain, tokens.auth_chain, tokens.mol_type):
            if mol_type in self.mol_types:
                author_chain.setdefault(chain, auth)
        return author_chain

    def _templates_per_chain(self, entry: str, tokens: QueryTokens, author_chain: dict) -> dict:
        """{label chain: the templates it takes part with}. The file of an author chain is read once; each of its
        copies draws its own templates from it, in sorted chain order (`select_templates` draws in training)."""
        # A file is looked up as RNA when its chain holds an RNA token: a missing RNA file is reported.
        file_mol_type: dict = {}
        for auth, mol_type in zip(tokens.auth_chain, tokens.mol_type):
            if mol_type in self.mol_types and file_mol_type.get(auth) != "rna":
                file_mol_type[auth] = mol_type
        files = {
            auth: self._read_chain_file(entry, auth, file_mol_type[auth]) for auth in set(author_chain.values())
        }
        return {chain: self._select_templates(list(files[author_chain[chain]])) for chain in sorted(author_chain)}

    def _chain_order(self, tokens: QueryTokens, author_chain: dict, selected_indices) -> list:
        """The chains in the order they take slots, which matters once `max_templates` is reached.

        Evaluation: sorted by (author chain, label chain). Training: the chains with a token in the crop (a slot of
        a chain outside it would be empty after cropping), shuffled with one `random.shuffle`.
        """
        if self.inference_mode:
            return sorted(author_chain, key=lambda chain: (author_chain[chain], chain))
        if selected_indices is None:
            in_crop = set(author_chain)
        else:
            in_crop = {tokens.chain[int(i)] for i in np.asarray(selected_indices).reshape(-1)}
        order = [chain for chain in sorted(author_chain) if chain in in_crop]
        random.shuffle(order)
        return order

    # ------------------------------------------------------------------
    # Per-chain CSV files
    # ------------------------------------------------------------------

    def _load_templates_from_path(self, fpath: Path) -> list[dict]:
        """The templates of one per-chain CSV that the gate feeds (conditioning.template_csv.read_template_csv)."""
        return read_template_csv(
            fpath, self.gate, inference=self.inference_mode, warned=self._warned_missing_gate_cols
        )

    def _select_templates(self, templates: list[dict]) -> list[dict]:
        """The templates of one chain that take part in a sample (conditioning.template_csv.select_templates)."""
        return select_templates(
            templates, inference=self.inference_mode, max_templates=self.max_templates, pool=self.max_template_pool
        )

    def _load_chain_templates(self, pdb_id_upper: str, auth_chain_id: str) -> list[dict]:
        """The templates one chain takes part with: its file read, gated and drawn from."""
        return self._select_templates(self._read_chain_file(pdb_id_upper, auth_chain_id))

    def _read_chain_file(self, pdb_id_upper: str, auth_chain_id: str, mol_type: str = "rna") -> list[dict]:
        """The gated templates of `{ENTRY}_{author chain}.templates.csv[.gz]` in the template folder; [] when the
        file is absent. `mol_type` only sorts the lookup into the miss counters."""
        if self.templates_dir is None:
            return []
        fpath = self.templates_dir / f"{pdb_id_upper}_{auth_chain_id}.templates.csv.gz"
        if not fpath.exists():
            fpath = self.templates_dir / f"{pdb_id_upper}_{auth_chain_id}.templates.csv"
        self.file_lookups[mol_type] += 1
        if not fpath.exists():
            self.files_missing[mol_type] += 1
            if mol_type != "rna":
                return []
            name = f"{pdb_id_upper}_{auth_chain_id}"
            if name not in self.missing_files and len(self.missing_files) < 5:
                logger.warning(
                    f"[PerChainTemplateFeaturizer] no template file for RNA chain {name} in {self.templates_dir}"
                )
            self.missing_files.add(name)
            # The running count is logged at 1, 2, 4, 8, ... misses.
            n = self.files_missing["rna"]
            if n & (n - 1) == 0:
                logger.warning(
                    f"[PerChainTemplateFeaturizer] {self.templates_dir}: {n}/{self.file_lookups['rna']} RNA "
                    f"per-chain template lookups had no file ({len(self.missing_files)} distinct; DNA "
                    f"{self.files_missing['dna']}/{self.file_lookups['dna']}) since this process started "
                    f"(DataLoader workers restart every epoch)"
                )
            return []
        return self._load_templates_from_path(fpath)

    def check_gt_floor_pool(self, pool: pd.DataFrame) -> None:
        """Refuse, when a training set is built, a template folder the agreement floor cannot read
        (BaseSingleDataset passes its indices table). A no-op unless the floor is on in training."""
        if self.gt_floor is None or self.inference_mode or self.templates_dir is None:
            return
        check_gt_floor_pool(self.templates_dir, pool, self.dedup_identical)

    def featurize_from_paths(
        self,
        chain_to_csv: dict[str, str],
        token_chain_ids: list[str],
        token_res_ids: list[int],
        token_mol_types: list[str],
        n_tokens_total: int,
        slot_mask: "list[int] | None" = None,
    ) -> dict:
        """Template features from per-chain CSV files given by path.

        `chain_to_csv` is {query chain: path}; the three lists give the chain, the residue number and the molecule
        type of every token. Each chain feeds its first `max_templates` gated templates and the chains take turns.
        `slot_mask` (0 / 1 per planned slot) empties slots; the filled slots are then moved to the front. Returns
        template_coords, template_coords_mask and n_templates, or {} when no file has a template.
        """
        chain = np.array([str(c) for c in token_chain_ids[:n_tokens_total]], dtype=object)
        tokens = QueryTokens(  # the per-atom fields play no part in placing CSV templates
            chain=chain,
            auth_chain=chain,
            res_id=np.array([int(r) for r in token_res_ids[:n_tokens_total]], dtype=int),
            mol_type=np.array([str(m) for m in token_mol_types[:n_tokens_total]], dtype=object),
            centre_atom=_NO_ATOMS,
            atom_name=_NO_ATOMS,
            atom_token=_NO_ATOMS,
        )
        return template_slots_from_csv_files(
            chain_to_csv,
            tokens,
            self.gate,
            max_slots=self.max_templates,
            slot_mask=slot_mask,
            inference=self.inference_mode,
            warned=self._warned_missing_gate_cols,
        ).as_features()


# Template settings a set can leave to the shared `configs.data.template`; the others are per set only.
_SHARED_TEMPLATE_SETTINGS = (
    "template_gate_feature",
    "template_min_similarity",
    "template_min_aligned",
    "template_min_aligned_frac",
    "template_pool_size",
)
_ABSENT = object()


def build_template_featurizer(
    base_info: dict,
    template_cfg,
    mol_types: "set[str] | None" = None,
    max_templates: int = 4,
    leak_kwargs: "dict | None" = None,
    contact_kwargs: "dict | None" = None,
    inference_mode: bool = False,
):
    """The featurizer of one set, or None when the set needs none.

    `base_info` holds the set's own settings: `templates_dir_mmseqs`, the folder of its per-chain CSV files, and its
    `template_*` settings (TemplateGate.from_settings; `template_pool_size`). `template_cfg` is the shared
    `configs.data.template`: it switches 3D templates and contacts on, gives the training dropouts, and gives the
    value of a shared template setting the set leaves out. `leak_kwargs` and `contact_kwargs` are passed on to
    PerChainTemplateFeaturizer.

    A featurizer is built when 3D templates are on and the set has a folder, or when contacts or the training atom
    template (`leak_kwargs["leak_atom_template_probability"]` above 0) are on; without a folder it serves those
    inputs only.
    """
    leak_kwargs = leak_kwargs or {}
    contact_kwargs = contact_kwargs or {}
    # The agreement floor reads the query's own structure: a training set only.
    if base_info.get("template_gt_floor", None) is not None and inference_mode:
        raise ValueError(
            "template_gt_floor is set on an eval / inference set; it is a training-only key (it reads "
            "each slot's agreement with the query's own deposited structure)"
        )

    enable_3D = bool(template_cfg.enable_3D)
    enable_contact = bool(template_cfg.get("enable_contact", False))
    enable_atom_template = float(leak_kwargs.get("leak_atom_template_probability", 0.0) or 0.0) > 0
    if not (enable_3D or enable_contact or enable_atom_template):
        return None

    templates_dir = base_info.get("templates_dir_mmseqs")
    # A declared but absent folder would otherwise train without templates and without a word.
    if templates_dir and enable_3D and not Path(templates_dir).is_dir():
        raise FileNotFoundError(
            f"[build_template_featurizer] declared template dir does not exist: {templates_dir}"
        )
    if not templates_dir and not (enable_atom_template or enable_contact):
        return None

    settings = {key: base_info[key] for key in TEMPLATE_SETTINGS if key in base_info}
    for key in _SHARED_TEMPLATE_SETTINGS:
        if key not in settings and template_cfg.get(key, _ABSENT) is not _ABSENT:
            settings[key] = template_cfg.get(key)
    return PerChainTemplateFeaturizer(
        templates_dir=templates_dir if templates_dir else None,
        max_templates=max_templates if enable_3D else 0,
        mol_types=mol_types,
        inference_mode=inference_mode,
        template_residue_dropout_3D=0.0 if inference_mode else float(template_cfg.get("residue_dropout_3D", 0.0)),
        template_explicit_dropout_3D=0.0 if inference_mode else float(template_cfg.get("explicit_dropout_3D", 0.0)),
        max_template_pool=settings.get("template_pool_size"),
        gate=TemplateGate.from_settings(settings),
        **leak_kwargs,
        **contact_kwargs,
    )
