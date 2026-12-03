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

"""Training: the contact map of the query's own structure, shown whole or in part (Supplementary Algorithm 4)."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
from biotite.structure import AtomArray
from scipy.spatial.distance import cdist

from nucleo.data.conditioning.template_csv import INVALID_COORDINATE
from nucleo.data.conditioning.tokens import QueryTokens

CONTACT_REGIMES = ("dense", "sparse", "region", "ss")


@dataclass(frozen=True)
class ContactThresholds:
    """Centre-atom distances, in angstrom, below which two tokens are in contact, by the kind of pair, and the one
    distance above which any pair is far apart."""

    nucleotide: float  # two nucleotides
    ligand: float  # a nucleotide and a ligand atom
    protein: float  # any pair with an amino acid
    intra_ligand: float  # two ligand atoms
    far_apart: float


def contact_map_from_structure(
    tokens: QueryTokens,
    atom_array: AtomArray,
    thresholds: ContactThresholds,
    *,
    regimes: Optional[Mapping[str, float]],
    dropout: float,
    dssr_dir: Optional[str],
    entry: str,
) -> dict:
    """The contact map of the true structure and what of it the model is shown.

    Returns contact_map [N_token, N_token] int32 (+1 in contact, -1 far apart, 0 in between) and contact_map_mask
    [N_token, N_token] int32 (1 where the map says something). Never defined: the diagonal, a pair with an unresolved
    token, and two nucleotides or amino acids of one chain at most two residues apart.

    With `regimes` ({regime: weight}) one regime is drawn per sample and marks what it does not show as unknown
    (mask 0), the way contacts arrive at inference; see `apply_contact_regime`. Without regimes the whole map is
    shown, and `dropout` sets entries to 0 while they stay defined.

    Random draws from `numpy.random`: those of `apply_contact_regime`; without regimes, `random` over the contact and
    far-apart pairs (when dropout > 0 and there is one).
    """
    n = len(tokens)
    positions = atom_array.coord[tokens.centre_atom]  # [N_token, 3]
    resolved = np.all(positions > INVALID_COORDINATE + 1.0, axis=-1)
    distance = cdist(positions, positions).astype(np.float32)

    mol_type, res_id = np.asarray(tokens.mol_type), np.asarray(tokens.res_id)
    nucleotide = (mol_type == "rna") | (mol_type == "dna")
    protein = mol_type == "protein"
    ligand = mol_type == "ligand"
    _, chain = np.unique(np.asarray(tokens.chain).astype(str), return_inverse=True)

    # Pairs (i, j) with i < j. The earlier token decides whether a near neighbour in sequence is left undefined.
    near_in_sequence = (
        (chain[:, None] == chain[None, :])
        & (np.abs(res_id[:, None] - res_id[None, :]) <= 2)
        & (nucleotide | protein)[:, None]
    )
    defined = np.triu(resolved[:, None] & resolved[None, :], k=1) & ~near_in_sequence

    # The contact threshold of each pair, by the kind of pair; a later line overrides an earlier one.
    threshold = np.full((n, n), thresholds.nucleotide, dtype=np.float64)
    threshold[protein[:, None] | protein[None, :]] = thresholds.protein
    threshold[(nucleotide[:, None] & ligand[None, :]) | (ligand[:, None] & nucleotide[None, :])] = thresholds.ligand
    threshold[ligand[:, None] & ligand[None, :]] = thresholds.intra_ligand

    # float32 distances against float64 thresholds: the comparison is made in float64.
    in_contact = defined & (distance < threshold)
    far_apart = defined & ~in_contact & (distance > np.array([thresholds.far_apart], dtype=np.float64))
    upper = in_contact.astype(np.int32) - far_apart.astype(np.int32)
    contact_map = upper + upper.T
    contact_map_mask = (defined | defined.T).astype(np.int32)

    if regimes:
        contact_map, contact_map_mask = apply_contact_regime(
            contact_map, contact_map_mask, regimes, dropout, tokens, dssr_dir=dssr_dir, entry=entry
        )
    elif dropout > 0:
        _drop_explicit_entries(contact_map, dropout)
    return {"contact_map": contact_map, "contact_map_mask": contact_map_mask}


def _drop_explicit_entries(contact_map: np.ndarray, dropout: float) -> None:
    """The map without regimes: each contact or far-apart pair is set to 0 with probability `dropout`, in place, and
    stays defined (mask 1), so a dropped pair reads as "in between". One `numpy.random.random` draw over the pairs."""
    rows, cols = np.where(contact_map != 0)
    if len(rows) > 0:
        upper = rows < cols
        rows, cols = rows[upper], cols[upper]
        drop = np.random.random(len(rows)) < dropout
        contact_map[rows[drop], cols[drop]] = 0
        contact_map[cols[drop], rows[drop]] = 0


def dssr_pairs(dssr_dir: Optional[str], entry: str, tokens: QueryTokens) -> Optional[list]:
    """The canonical (Watson-Crick and wobble) base pairs of an entry as token index pairs, from
    `{dssr_dir}/{entry}.dssr_pairs.json`; None when there is no such file. A per-atom residue is its first token."""
    if not dssr_dir:
        return None
    path = Path(dssr_dir) / f"{entry}.dssr_pairs.json"
    if not path.is_file():
        return None
    pairs = []
    for pair in json.loads(path.read_text()).get("pairs", []):
        if pair.get("name") not in ("WC", "Wobble"):
            continue
        a = tokens.token_of(pair["chain1"], int(pair["res1"]), pick="first")
        b = tokens.token_of(pair["chain2"], int(pair["res2"]), pick="first")
        if a is not None and b is not None and a != b:
            pairs.append((a, b))
    return pairs


def apply_contact_regime(
    contact_map: np.ndarray,
    contact_map_mask: np.ndarray,
    regimes: Mapping[str, float],
    dropout: float,
    tokens: QueryTokens,
    *,
    dssr_dir: Optional[str],
    entry: str,
) -> tuple:
    """One training contact regime, drawn by weight: the part of the full map the model is shown. Whatever a regime
    does not show is unknown (mask 0). Returns the shown map and its mask.

      dense   the full map, each contact or far-apart pair hidden with probability `dropout`;
      sparse  k contacts, k log-uniform in [1, number of contacts], and half the time up to k far-apart pairs;
      region  every defined pair that touches one ligand, the interface of one pair of chains, or a window of 8 to 40
              tokens of one chain;
      ss      the canonical base pairs of the entry (all, or half the time a random 30 to 100% of them); an entry
              without a base-pair record takes the sparse regime.

    Random draws from `numpy.random`, in order: `choice` (the regime), then
      dense   `random` over the contact and far-apart pairs;
      sparse  `uniform` (k; when there is a contact), `random` (far pairs or not; when k > 0), `uniform` (their number;
              when there is a far-apart pair), `choice` (the contacts), `choice` (the far pairs);
      region  `random` (a ligand; when there is one), else `random` (an interface; when there are two chains), then
              `choice` (the ligand's chain), or `choice` (the two chains), or `choice`, `randint`, `randint` (the
              chain, the window length and its start);
      ss      `random` (thin or not), then `uniform` and `choice` when thinning.
    """
    names = sorted(regimes)
    weights = np.array([regimes[name] for name in names], dtype=np.float64)
    regime = names[int(np.random.choice(len(names), p=weights / weights.sum()))]
    cm, mk = contact_map, contact_map_mask
    n = cm.shape[0]
    if regime == "ss":
        pairs = dssr_pairs(dssr_dir, entry, tokens)
        if pairs:
            if np.random.random() < 0.5:
                keep = max(1, int(round(len(pairs) * np.random.uniform(0.3, 1.0))))
                pairs = [pairs[i] for i in np.random.choice(len(pairs), size=keep, replace=False)]
            shown, shown_mask = np.zeros_like(cm), np.zeros_like(mk)
            for a, b in pairs:
                shown[a, b] = shown[b, a] = 1
                shown_mask[a, b] = shown_mask[b, a] = 1
            return shown, shown_mask
        regime = "sparse"
    if regime == "dense":
        rows, cols = np.where(np.triu(mk > 0, k=1) & (cm != 0))
        drop = np.random.random(len(rows)) < dropout
        for a, b in ((rows[drop], cols[drop]), (cols[drop], rows[drop])):
            cm[a, b] = 0
            mk[a, b] = 0
        return cm, mk
    if regime == "sparse":
        shown, shown_mask = np.zeros_like(cm), np.zeros_like(mk)
        contact_i, contact_j = np.where(np.triu(cm == 1, k=1))
        k = int(np.ceil(np.exp(np.random.uniform(0.0, np.log(max(1, len(contact_i))))))) if len(contact_i) else 0
        chosen = [(contact_i, contact_j, k, 1)]
        if k and np.random.random() < 0.5:
            far_i, far_j = np.where(np.triu(cm == -1, k=1))
            if len(far_i):
                m = int(np.ceil(np.exp(np.random.uniform(0.0, np.log(max(1, min(k, len(far_i))))))))
                chosen.append((far_i, far_j, m, -1))
        for rows, cols, count, value in chosen:
            pick = np.random.choice(len(rows), size=min(count, len(rows)), replace=False)
            for a, b in ((rows[pick], cols[pick]), (cols[pick], rows[pick])):
                shown[a, b] = value
                shown_mask[a, b] = 1
        return shown, shown_mask
    # region
    chains = tokens.chain
    ligand = np.where(tokens.is_ligand)[0]
    unique_chains = sorted(set(chains))
    if len(ligand) and np.random.random() < 0.5:
        chain = str(np.random.choice(sorted(set(chains[ligand]))))
        region = (chains == chain) & tokens.is_ligand
        touch = region[:, None] | region[None, :]
    elif len(unique_chains) > 1 and np.random.random() < 0.5:
        a, b = np.random.choice(len(unique_chains), size=2, replace=False)
        in_a, in_b = chains == unique_chains[a], chains == unique_chains[b]
        touch = (in_a[:, None] & in_b[None, :]) | (in_b[:, None] & in_a[None, :])
    else:
        chain = str(np.random.choice(unique_chains))
        members = np.where(chains == chain)[0]
        length = int(np.random.randint(8, 41))
        start = int(np.random.randint(0, max(1, len(members) - length + 1)))
        region = np.zeros(n, dtype=bool)
        region[members[start : start + length]] = True
        touch = region[:, None] | region[None, :]
    shown_mask = (mk > 0) & touch
    return (cm * shown_mask).astype(cm.dtype), shown_mask.astype(mk.dtype)
