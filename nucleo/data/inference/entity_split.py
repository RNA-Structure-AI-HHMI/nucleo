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

"""Identical polymer chains as separate entities at inference: every protein / RNA / DNA chain its own entity (sym_id
0); ligands and ions keep their grouping. A per-checkpoint setting, data.split_identical_entities, set in each
checkpoint's config (docs/checkpoints.md): true (the repo default) for Nucleo post-CASP, false for the Nucleo CASP
fleet and the specialists. Only entity_id / sym_id / entity_mol_id differ between the two forms.
Inference entry points only, both gated by split_identical_entities_enabled(configs): runner/predict_rna.py through
NucleoInferenceDataset.process_one (expand_polymer_counts on the JSON, then one_entity_per_polymer_chain on the
features) and runner/inference_rna.py (one_entity_per_polymer_chain on each eval batch). Off, predict_rna keeps the
JSON's entity grouping (an entry of count N is one entity of N copies; identical sequences listed as separate entries
stay separate entities), and inference_rna keeps the grouping of its pkls (one entity per identical set, as in
training)."""

import copy
from typing import Any

import torch

POLYMER_ENTRIES = ("proteinChain", "rnaSequence", "dnaSequence")
CONFIG_KEY = "data.split_identical_entities"


def split_identical_entities_enabled(configs) -> bool:
    """configs.data.split_identical_entities (a ConfigDict or any object with a .data attribute); the repo default
    (True, configs/configs_data.py) when the config carries no such key, e.g. a config saved before the key existed."""
    data = getattr(configs, "data", None)
    value = (
        getattr(data, "split_identical_entities", None) if data is not None else None
    )
    return True if value is None else bool(value)


def _side_keys(bond: dict, side: int) -> tuple[str, str]:
    """(entity key, copy key) of one side of a covalent bond, in whichever naming the bond uses."""
    named = ("left", "right")[side]
    if f"{named}_entity" in bond:
        return f"{named}_entity", f"{named}_copy"
    return f"entity{side + 1}", f"copy{side + 1}"


def expand_polymer_counts(sample: dict[str, Any]) -> dict[str, Any]:
    """The JSON sample with each polymer entry of count N > 1 written as N entries of count 1, in place of it (chain
    order, chain letters and every per-chain conditioning unchanged; each copy keeps the entry's MSA and other fields).
    Entity / copy numbers in covalent_bonds and the constraint block are renumbered to the new entries; a bond given
    without copies (one bond per copy pair) becomes one bond per copy. The input is returned as is when no polymer
    entry has count > 1."""
    seqs = sample["sequences"]
    counts = [int(next(iter(e.values())).get("count", 1)) for e in seqs]
    split = [next(iter(e)) in POLYMER_ENTRIES and n > 1 for e, n in zip(seqs, counts)]
    if not any(split):
        return sample
    new_seqs, first = (
        [],
        [],
    )  # first[i]: the new 1-based entity number of old entry i (its copy 1)
    for e, n, s in zip(seqs, counts, split):
        first.append(len(new_seqs) + 1)
        if s:
            ((kind, body),) = e.items()
            for _ in range(n):
                new_seqs.append({kind: {**copy.deepcopy(body), "count": 1}})
        else:
            new_seqs.append(copy.deepcopy(e))

    def where(entity: int, copy_: Any) -> list[tuple[int, Any]]:
        """New (entity, copy) of every chain an old (entity, copy) names, in chain order."""
        i = int(entity) - 1
        if copy_ is not None:
            return (
                [(first[i] + int(copy_) - 1, None)]
                if split[i]
                else [(first[i], int(copy_))]
            )
        if split[i]:
            return [(first[i] + k, None) for k in range(counts[i])]
        return [(first[i], None)]

    out = {k: copy.deepcopy(v) for k, v in sample.items() if k != "sequences"}
    out["sequences"] = new_seqs
    bonds = []
    for bond in sample.get("covalent_bonds") or []:
        (e0, c0), (e1, c1) = _side_keys(bond, 0), _side_keys(bond, 1)
        l0, l1 = where(bond[e0], bond.get(c0)), where(bond[e1], bond.get(c1))
        if len(l0) != len(l1):
            # a side split into N chains facing an unsplit one of N copies, no copies given: pair copy k with copy k,
            # as the per-copy-pair rule did
            if (
                bond.get(c0) is None
                and bond.get(c1) is None
                and len(l0) == 1
                and counts[int(bond[e0]) - 1] == len(l1)
            ):
                l0 = [(l0[0][0], k + 1) for k in range(len(l1))]
            elif (
                bond.get(c0) is None
                and bond.get(c1) is None
                and len(l1) == 1
                and counts[int(bond[e1]) - 1] == len(l0)
            ):
                l1 = [(l1[0][0], k + 1) for k in range(len(l0))]
            else:
                raise ValueError(
                    f"covalent bond {bond}: the two entities' copy counts differ"
                )
        for (n0, k0), (n1, k1) in zip(l0, l1):
            b = {k: v for k, v in bond.items() if k not in (c0, c1)}
            b[e0], b[e1] = n0, n1
            if (
                k0 is not None or k1 is not None
            ):  # copies are given on both sides or on neither (docs)
                b[c0], b[c1] = k0 if k0 is not None else 1, k1 if k1 is not None else 1
            bonds.append(b)
    if "covalent_bonds" in sample:
        out["covalent_bonds"] = bonds

    def renumber(d: dict, e: str, c: str) -> None:
        """An (entity, copy) pair of the constraint block, which names one chain (copy required there)."""
        ((n, k),) = where(d[e], d.get(c, 1))
        d[e], d[c] = n, (1 if k is None else k)

    con = out.get("constraint") or {}
    for pair in con.get("contact", []):
        renumber(pair, "entity1", "copy1")
        renumber(pair, "entity2", "copy2")
    pocket = con.get("pocket") or {}
    if pocket.get("binder_chain"):
        renumber(pocket["binder_chain"], "entity", "copy")
    for res in pocket.get("contact_residues", []):
        renumber(res, "entity", "copy")
    return out


def one_entity_per_polymer_chain(feat: dict[str, torch.Tensor]) -> None:
    """Set feat's entity_id / sym_id (in place, new tensors): each polymer chain (any protein / RNA / DNA atom) its own
    entity with sym_id 0; other chains keep their entity grouping and sym_id. Entity ids are numbered in order of first
    appearance, so the evals path (one entity per identical set in its pkls) and the deployed path give identical
    values. The model reads entity_id / sym_id only through equality and sym_id differences (relative position
    encoding), so the renumbering alone changes nothing. entity_mol_id is left alone: the evals path's chain
    permutation (in-run metrics) matches copies by it."""
    if "entity_id" not in feat:
        return
    asym, ent, sym = feat["asym_id"], feat["entity_id"], feat["sym_id"]
    poly_atom = (
        feat["is_protein"].bool() | feat["is_rna"].bool() | feat["is_dna"].bool()
    )
    poly_chains = set(asym[feat["atom_to_token_idx"].long()[poly_atom]].tolist())
    new_ent, new_sym = torch.empty_like(ent), sym.clone()
    keys: dict[tuple, int] = {}
    for a in dict.fromkeys(asym.tolist()):
        m = asym == a
        key = ("chain", a) if a in poly_chains else ("entity", int(ent[m][0]))
        new_ent[m] = keys.setdefault(key, len(keys))
        if a in poly_chains:
            new_sym[m] = 0
    feat["entity_id"], feat["sym_id"] = new_ent, new_sym
