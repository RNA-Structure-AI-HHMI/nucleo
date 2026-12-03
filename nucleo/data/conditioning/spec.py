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

"""The `conditioning` block of an input, parsed (docs/input_json.md, sections 6-10)."""

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, NamedTuple, Optional

logger = logging.getLogger(__name__)

# The keys of a block (docs/input_json.md, section 6).
KNOWN_KEYS = frozenset(
    {
        "template_csv_files",
        "template_max_slots",
        "template_gate",
        "template_slot_mask",
        "template_residue_dropout_3D",
        "template_cif",
        "template_chain_mapping",
        "template_residue_offset",
        "template_residue_map",
        "template_unified_slot",
        "template_slot_groups",
        "template_dropout",
        "template_include_residues",
        "template_exclude_residues",
        "template_block_diagonal",
        "custom_distogram_npz",
        "contact_pairs",
        "secondary_structure",
        "contact_dropout",
        "atom_template_cif",
        "atom_template_mappings",
    }
)

# A file of inference-time training holds one block when it carries one of these keys at the top level, else one
# block per sample name.
_BLOCK_KEYS = ("contact_pairs", "template_cif", "atom_template_cif", "custom_distogram_npz")


class ContactPair(NamedTuple):
    """Two residues, or two atoms, and what is known about their distance.

    An atom name addresses one atom of a residue that is one token per atom (a ligand). Without it the pair is
    between residues.
    """

    chain_i: str
    res_i: int
    atom_i: Optional[str]
    chain_j: str
    res_j: int
    atom_j: Optional[str]
    weight: float  # > 0 in contact, < 0 far apart, 0 known to be neither


class AtomTemplateSource(NamedTuple):
    """One structure file of atom-level templates and the residues it gives: one atom-template slot."""

    cif: str
    mappings: tuple  # of {template_chain, template_res, query_chain, query_res}


@dataclass(frozen=True)
class ConditioningSpec:
    """One input's `conditioning` block.

    Field names are the JSON keys, except `atom_templates`, which joins `atom_template_cif` and
    `atom_template_mappings`. Shorthands are expanded here and nowhere else: a number as `template_residue_offset`
    becomes one entry per mapped chain, a bare `secondary_structure` string is chain A, a `[i, j]` contact pair is
    chain A at weight 1, a bare residue number in a residue filter is chain A, and `atom_template_cif` as a path is
    one source with `atom_template_mappings`.
    """

    # Token-level templates from per-chain CSV files.
    template_csv_files: Optional[Mapping[str, str]] = None  # {query chain: path}
    template_max_slots: int = 4
    template_gate: str = "none"  # "none" or "eval"; checked where the CSVs are read
    template_slot_mask: Optional[tuple] = None  # 0 / 1 per slot; a shorter list keeps the trailing slots
    template_residue_dropout_3D: float = 0.0  # read and without effect on this path (docs/input_json.md)
    # Token-level templates from one structure file.
    template_cif: Optional[str] = None
    template_chain_mapping: Mapping[str, str] = field(default_factory=dict)  # {query chain or ligand key: file chain}
    template_residue_offset: Mapping[str, int] = field(default_factory=dict)  # file residue = query residue - offset
    template_residue_map: Optional[Mapping[str, Mapping[int, int]]] = None  # {chain: {query residue: file residue}}
    template_unified_slot: bool = False
    template_slot_groups: Optional[tuple] = None  # checked when the file is read
    template_dropout: float = 0.0
    template_include_residues: Optional[frozenset] = None  # of (chain, residue)
    template_exclude_residues: Optional[frozenset] = None  # of (chain, residue)
    # Distance maps.
    template_block_diagonal: bool = False
    custom_distogram_npz: Optional[str] = None
    # Contacts.
    contact_pairs: tuple = ()  # of ContactPair
    secondary_structure: Optional[Mapping[str, str]] = None  # {chain: dot-bracket}
    contact_dropout: float = 0.0
    # Atom-level templates. None: the block has no atom_template_cif.
    atom_templates: Optional[tuple] = None  # of AtomTemplateSource
    keys: frozenset = frozenset()  # the keys the block held, known or not

    @property
    def unknown_keys(self) -> frozenset:
        """The keys of the block that are no conditioning field: a misspelling, or a key of another version."""
        return self.keys - KNOWN_KEYS

    @classmethod
    def from_json(cls, block: Mapping[str, Any], *, strict: bool = False) -> "ConditioningSpec":
        """Parse one block.

        A contact pair that is neither a `[i, j]` list nor a dict is logged and skipped, or raises ValueError when
        `strict` (inference-time training).
        """
        chain_mapping = dict(block.get("template_chain_mapping") or {})
        offset = block.get("template_residue_offset") or {}
        if isinstance(offset, (int, float)):
            offset = {chain: int(offset) for chain in chain_mapping}
        residue_map = block.get("template_residue_map")
        slot_mask = block.get("template_slot_mask")
        slot_groups = block.get("template_slot_groups")
        return cls(
            template_csv_files=dict(block["template_csv_files"]) if block.get("template_csv_files") else None,
            template_max_slots=int(block.get("template_max_slots", 4)),
            template_gate=str(block.get("template_gate", "none") or "none"),
            template_slot_mask=None if slot_mask is None else tuple(slot_mask),
            template_residue_dropout_3D=float(block.get("template_residue_dropout_3D", 0.0)),
            template_cif=block.get("template_cif"),
            template_chain_mapping=chain_mapping,
            template_residue_offset=dict(offset),
            template_residue_map=None
            if residue_map is None
            else {chain: {int(q): int(t) for q, t in pairs.items()} for chain, pairs in residue_map.items()},
            template_unified_slot=bool(block.get("template_unified_slot", False)),
            template_slot_groups=None if slot_groups is None else tuple(slot_groups),
            template_dropout=float(block.get("template_dropout", 0.0)),
            template_include_residues=_residue_set(block.get("template_include_residues")),
            template_exclude_residues=_residue_set(block.get("template_exclude_residues")),
            template_block_diagonal=bool(block.get("template_block_diagonal", False)),
            custom_distogram_npz=block.get("custom_distogram_npz"),
            contact_pairs=_contact_pairs(block.get("contact_pairs") or (), strict),
            secondary_structure=_secondary_structure(block.get("secondary_structure")),
            contact_dropout=float(block.get("contact_dropout", 0.0)),
            atom_templates=_atom_templates(block),
            keys=frozenset(block),
        )

    @classmethod
    def from_file(cls, path: str, sample_name: str) -> "ConditioningSpec":
        """The block of one sample of inference-time training.

        The file holds one block, or {sample name: block}. A file of the second kind must name the sample: KeyError
        otherwise, so that a mistyped name cannot mean "no conditioning".
        """
        with open(path) as fh:
            content = json.load(fh)
        if any(key in content for key in _BLOCK_KEYS):
            return cls.from_json(content, strict=True)
        if sample_name not in content:
            raise KeyError(
                f"{path}: no conditioning for sample {sample_name!r}; "
                f"have {sorted(content)}. A per-sample file must name every sample it conditions, "
                f"otherwise a typo means 'no conditioning' silently."
            )
        return cls.from_json(content[sample_name], strict=True)


def _residue_set(items) -> Optional[frozenset]:
    """A residue filter as (chain, residue) pairs: each item is {"chain": .., "res": ..} or a residue of chain A."""
    if items is None:
        return None
    return frozenset(
        (item.get("chain", "A"), int(item["res"])) if isinstance(item, dict) else ("A", int(item)) for item in items
    )


def _contact_pairs(items, strict: bool) -> tuple:
    pairs = []
    for item in items:
        if isinstance(item, (list, tuple)):
            pairs.append(ContactPair("A", int(item[0]), None, "A", int(item[1]), None, 1.0))
        elif isinstance(item, dict):
            pairs.append(
                ContactPair(
                    item["chain_i"],
                    int(item["res_i"]),
                    item.get("atom_i"),
                    item["chain_j"],
                    int(item["res_j"]),
                    item.get("atom_j"),
                    float(item["weight"]) if "weight" in item else 1.0,
                )
            )
        elif strict:
            raise ValueError(f"contact_pairs: unknown contact pair format: {item!r}")
        else:
            logger.warning(f"Unknown contact pair format: {item}")
    return tuple(pairs)


def _secondary_structure(value) -> Optional[dict]:
    if not value:
        return None
    return {"A": value} if isinstance(value, str) else dict(value)


def _atom_templates(block: Mapping[str, Any]) -> Optional[tuple]:
    """`atom_template_cif` is a path (with `atom_template_mappings`) or a list of {"cif": .., "mappings": [..]}."""
    given = block.get("atom_template_cif")
    if given is None:
        return None
    if isinstance(given, (list, tuple)):
        return tuple(AtomTemplateSource(entry["cif"], tuple(entry.get("mappings", []))) for entry in given)
    return (AtomTemplateSource(given, tuple(block.get("atom_template_mappings", []))),)
