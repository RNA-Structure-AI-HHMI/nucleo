# Copied from benchmark/scoring/align.py by evals/lib/vendor/sync.py. Do not edit here: re-copy. Never run its main().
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

"""Establish which model residue corresponds to which reference residue.

Three shortcuts give a wrong correspondence:

  * residue NUMBERS do not correspond. Many references are renumbered 1..N over
    resolved residues while predictions number the full construct, and the two
    numberings agree only by coincidence.
  * `difflib.SequenceMatcher` returns longest-matching-blocks, not a global
    alignment, and inflates the TM-score of a fragmented reference.
  * letting USalign choose the pairing gives a sequence-INDEPENDENT alignment,
    which pairs chemically different residues (Seq_ID 0.115 on 9G4Q). A
    prediction and its own reference are the same molecule, so a correct
    correspondence must give Seq_ID = 1.000.

This module runs a global alignment per chain pair and solves the chain
assignment as an assignment problem rather than greedily.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
from Bio import Align
from scipy.optimize import linear_sum_assignment

from .contract import Status
from .prep import Chain, PrepError, Structure

AMBIGUITY_EPS = 0.02
MIN_CHAIN_IDENTITY = 0.60
ALIGNER_DESC = "Bio.Align.PairwiseAligner global m:+2 x:-1 open:-10 extend:-0.5 endfree"


# Identical-chain ties are resolved on geometry for ANY chain count, so the file's chain labels never decide the map.
# Up to this many chains every assignment is tried (8! = 40,320 joint Kabsch fits); above it, _seeded_assignments.
MAX_CHAINS_FOR_GEOMETRIC_TIEBREAK = 8
MAX_SEEDED_ITER = 20


def _kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.sqrt(((Pc @ R.T - Qc) ** 2).sum() / len(P)))


def _pair_c1(cache, R) -> dict:
    """{(i, j): (P, Q)}: the matched C1' coordinates (model, reference) of every candidate chain pair, in the cache's
    residue order, so an assignment's coordinates are a concatenation instead of a residue walk per candidate."""
    ridx = {(j, r.seqid.num): r for j, rc in enumerate(R) for r in rc.residues}
    out = {}
    for (i, j), (pairs, _) in cache.items():
        P, Q = [], []
        for rnum, mres in pairs:
            rres = ridx.get((j, rnum))
            if rres is None:
                continue
            a, b = mres.find_atom("C1'", "*"), rres.find_atom("C1'", "*")
            if a and b:
                P.append([a.pos.x, a.pos.y, a.pos.z])
                Q.append([b.pos.x, b.pos.y, b.pos.z])
        out[(i, j)] = (np.asarray(P, float).reshape(-1, 3), np.asarray(Q, float).reshape(-1, 3))
    return out


def _assignment_rmsd(chosen, c1) -> float:
    """C1' RMSD of one whole-assembly assignment, superposed jointly.

    Jointly, not per chain: swapping the two chains of a homodimer leaves every
    per-chain superposition unchanged and only moves the relative placement, so
    a per-chain score cannot see the difference at all.
    """
    P = np.concatenate([c1[(i, j)][0] for i, j in chosen])
    Q = np.concatenate([c1[(i, j)][1] for i, j in chosen])
    if len(P) < 4:
        return float("inf")
    return _kabsch_rmsd(P, Q)


def _superpose(P: np.ndarray, Q: np.ndarray):
    """(R, p0, q0) with (X - p0) @ R.T + q0 the Kabsch fit of P onto Q."""
    p0, q0 = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - p0).T @ (Q - q0))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T, p0, q0


def _admissible(score, best_total):
    """(nM, nR) bool: the chain pairs some whole assignment within AMBIGUITY_EPS of the best sequence total contains.

    Judged on the whole assignment, not per row: with nine identical model chains against eight full copies and one
    copy missing residues, every row's best is a full copy and the short copy falls outside a per-row tolerance, yet
    every assignment must use it. Pair (i, j) is admissible when its score plus the best assignment of the remaining
    chains is within the tolerance of the best total.
    """
    nM, nR = score.shape
    ok = np.zeros((nM, nR), bool)
    for i in range(nM):
        for j in range(nR):
            rest, total = np.delete(np.delete(score, i, 0), j, 1), score[i, j]
            if min(rest.shape):
                r, c = linear_sum_assignment(-rest)
                total += rest[r, c].sum()
            ok[i, j] = best_total - total <= AMBIGUITY_EPS
    return ok


def _seeded_assignments(score, best_total, c1, nM, nR):
    """Candidate assignments for more chains than the exhaustive cap, generated without reference to chain order.

    Every admissible chain pair (_admissible: used by some assignment within AMBIGUITY_EPS of the best sequence total)
    seeds a search: superpose on that pair alone, then alternate a Hungarian solve on the per-pair C1' squared deviation
    under the current superposition (inadmissible pairs barred) with a joint re-superposition on the solved assignment,
    until an assignment repeats. Every seed is tried, so the candidate set does not depend on the file's chain labels;
    the caller keeps the one with the lowest joint RMSD among those sequence still accepts.
    """
    allowed = _admissible(score, best_total)
    seen: set = set()
    for si, sj in zip(*np.nonzero(allowed)):
        P, Q = c1[(si, sj)]
        if len(P) < 3:
            continue
        rot = _superpose(P, Q)
        for _ in range(MAX_SEEDED_ITER):
            R_, p0, q0 = rot
            cost = np.full((nM, nR), 1e12)
            for i, j in zip(*np.nonzero(allowed)):
                Pij, Qij = c1[(i, j)]
                cost[i, j] = (((Pij - p0) @ R_.T + q0 - Qij) ** 2).sum() if len(Pij) else 0.0
            rows, cols = linear_sum_assignment(cost)
            cand = tuple(sorted(zip(rows.tolist(), cols.tolist())))
            if cand in seen or not all(allowed[i, j] for i, j in cand):
                break
            seen.add(cand)
            if best_total - score[tuple(zip(*cand))].sum() <= AMBIGUITY_EPS:
                yield list(cand)
            PQ = [c1[ij] for ij in cand]
            Pa, Qa = np.concatenate([x[0] for x in PQ]), np.concatenate([x[1] for x in PQ])
            if len(Pa) < 3:
                break
            rot = _superpose(Pa, Qa)


def _aligner() -> Align.PairwiseAligner:
    a = Align.PairwiseAligner()
    a.mode = "global"
    a.match_score = 2.0
    a.mismatch_score = -1.0
    a.open_gap_score = -10.0
    a.extend_gap_score = -0.5
    # End gaps free: the model is the full construct, the reference is the
    # resolved subset, so overhang at both ends is expected and must not be paid for.
    a.target_end_gap_score = 0.0
    a.query_end_gap_score = 0.0
    return a


@dataclasses.dataclass
class ChainPairing:
    """One model chain paired with one reference chain: the matched residues and their sequence identity."""
    model_cid: str
    ref_cid: str
    pairs: list[tuple[int, object]]  # (reference seqid, model gemmi.Residue)
    n_ref: int
    identity: float

    @property
    def coverage(self) -> float:
        return len(self.pairs) / self.n_ref if self.n_ref else 0.0


@dataclasses.dataclass
class Correspondence:
    """The chain pairings of one (model, reference) pair; coverage and identity are residue-weighted over
    all pairings."""
    pairings: list[ChainPairing]
    flags: list[str]
    chain_map_source: str = "hungarian-nw"

    @property
    def n_matched(self) -> int:
        return sum(len(p.pairs) for p in self.pairings)

    @property
    def n_ref(self) -> int:
        return sum(p.n_ref for p in self.pairings)

    @property
    def coverage(self) -> float:
        return self.n_matched / self.n_ref if self.n_ref else 0.0

    @property
    def identity(self) -> float:
        tot = sum(len(p.pairs) for p in self.pairings)
        if not tot:
            return 0.0
        return sum(p.identity * len(p.pairs) for p in self.pairings) / tot

    def chain_map(self) -> list[tuple[str, str]]:
        return [(p.model_cid, p.ref_cid) for p in self.pairings]


def _align_pair(mc: Chain, rc: Chain) -> tuple[list[tuple[int, object]], float, int]:
    """Global-align two chains; keep only aligned pairs whose bases are identical."""
    aln = _aligner().align(mc.seq, rc.seq)
    if len(aln) == 0:
        return [], 0.0, 0
    best = aln[0]
    pairs, n_ident, n_aligned = [], 0, 0
    for (ms, me), (rs, re) in zip(best.aligned[0], best.aligned[1]):
        for k in range(me - ms):
            mi, ri = ms + k, rs + k
            n_aligned += 1
            if mc.seq[mi] == rc.seq[ri] and mc.seq[mi] != "N":
                n_ident += 1
                pairs.append((rc.seqids[ri], mc.residues[mi]))
    ident = n_ident / n_aligned if n_aligned else 0.0
    return pairs, ident, n_aligned


def correspond(model: Structure, ref: Structure) -> Correspondence:
    """Assign model chains to reference chains, then align residues within each pair."""
    flags: list[str] = []
    M, R = model.chains, ref.chains
    if len(M) > len(R):
        flags.append("SURPLUS_MODEL_CHAIN")
    if len(M) != len(R):
        flags.append("STOICHIOMETRY_DIFFERS")

    # Score every candidate chain pairing, then solve the assignment globally.
    # A greedy identity count fails on a long chain plus a short one: with an
    # identity matrix [[496, 5], [5, 5]] the tie goes to array order and hands
    # the short reference chain to the long model chain. Hungarian on a
    # length-normalised score gets it right.
    score = np.zeros((len(M), len(R)))
    cache: dict[tuple[int, int], tuple] = {}
    for i, mc in enumerate(M):
        for j, rc in enumerate(R):
            pairs, ident, _ = _align_pair(mc, rc)
            cache[(i, j)] = (pairs, ident)
            score[i, j] = 2.0 * len(pairs) / (len(mc) + len(rc))

    rows, cols = linear_sum_assignment(-score)
    chosen = list(zip(rows, cols))
    best_total = score[rows, cols].sum()

    # Ambiguity: is a different assignment essentially as good (for example two
    # interchangeable 5-mers and two interchangeable 10-mers)?
    source = "hungarian-nw"
    if len(M) > 1 and len(R) > 1:
        masked = score.copy()
        for i, j in chosen:
            masked[i, j] = -np.inf
        r2, c2 = linear_sum_assignment(-np.nan_to_num(masked, neginf=-1e9))
        # A swap of two chosen pairs that costs under AMBIGUITY_EPS: identical copies inside a heteromer (A2B), which
        # the global mask above misses (every alternative avoiding ALL chosen pairs moves B onto an A slot).
        swap = any(
            (score[i, j] + score[k, l]) - (score[i, l] + score[k, j]) < AMBIGUITY_EPS
            for (i, j), (k, l) in itertools.combinations(chosen, 2)
        )
        if swap or abs(np.nan_to_num(masked, neginf=-1e9)[r2, c2].sum() - best_total) < AMBIGUITY_EPS:
            flags.append("CHAIN_MAP_AMBIGUOUS")
            # For a homo-oligomer every assignment has identical sequence
            # identity, so sequence cannot choose and the Hungarian solve returns
            # whichever the solver reached first. Resolve it on GEOMETRY, as
            # OpenStructure does (it maximises QS-score; we minimise whole-
            # assembly C1' RMSD, which is the quantity our Kabsch metrics report).
            c1 = _pair_c1(cache, R)
            best, best_rmsd = chosen, _assignment_rmsd(chosen, c1)
            if max(len(M), len(R)) <= MAX_CHAINS_FOR_GEOMETRIC_TIEBREAK:
                # each assignment once: fix the smaller side's order, permute the larger side (k! candidates, not k!^2)
                if len(M) <= len(R):
                    cands = (list(zip(range(len(M)), rj)) for rj in itertools.permutations(range(len(R)), len(M)))
                else:
                    cands = (list(zip(mi, range(len(R)))) for mi in itertools.permutations(range(len(M)), len(R)))
                source = "hungarian-nw+geometry"
            else:
                cands = _seeded_assignments(score, best_total, c1, len(M), len(R))
                source = "hungarian-nw+geometry-seeded"
            for cand in cands:
                if set(cand) == set(map(tuple, chosen)):
                    continue
                if best_total - score[tuple(zip(*cand))].sum() > AMBIGUITY_EPS:
                    continue  # sequence says this one is worse
                rms = _assignment_rmsd(cand, c1)
                if rms < best_rmsd - 1e-9:
                    best, best_rmsd = cand, rms
            if best != chosen:
                chosen = best
                flags.append("CHAIN_MAP_RESOLVED_BY_GEOMETRY")

    pairings: list[ChainPairing] = []
    for i, j in chosen:
        pairs, ident = cache[(i, j)]
        if ident < MIN_CHAIN_IDENTITY or not pairs:
            continue
        pairings.append(ChainPairing(M[i].cid, R[j].cid, pairs, len(R[j]), ident))

    if not pairings:
        raise PrepError(Status.ALIGNMENT_FAILED, "no chain pairing above the identity floor")

    # Reference chains nobody matched still count against coverage: their residues
    # are part of the answer the model failed to produce.
    matched_ref = {p.ref_cid for p in pairings}
    for rc in R:
        if rc.cid not in matched_ref:
            pairings.append(ChainPairing("", rc.cid, [], len(rc), 0.0))

    if model.has_modified or ref.has_modified:
        flags.append("MOD_RESIDUES_PRESENT")
    return Correspondence(pairings, flags, source)


def renumber_map(ref: Structure) -> dict[tuple[str, int], int]:
    """(chain, residue) -> a globally unique residue number, counted from 1.

    The references number every chain from 1, so chain A residue 7
    and chain B residue 7 share an ID. `-TMscore 6` derives its OWN chain mapping
    from geometry and then pairs equal residue IDs, so on a target whose chains
    are near-identical in length it can pair across the swap (Seq_ID well
    below 1.000).

    Numbering runs consecutively across chains rather than offsetting each by a
    large stride: at a stride of 100000 USalign stops pairing by ID.
    """
    out, n = {}, 0
    for c in ref.chains:
        for r in c.residues:
            n += 1
            out[(c.cid, r.seqid.num)] = n
    return out


def apply_renumber(chains, rmap: dict[tuple[str, int], int]):
    """Renumber, and emit in REFERENCE chain order.

    gemmi assigns label_asym_id sequentially as chains are added, so emitting the
    model's chains in their own order can give the model's chain B label A
    while the reference's chain A carries label A. `-TMscore 2` pairs on chain id
    plus residue id and then matches the wrong chains.
    """
    out = []
    for cid, prs in chains:
        keep = [(rmap[(cid, n)], res) for n, res in prs if (cid, n) in rmap]
        if keep:
            out.append((cid, keep))
    return sorted(out, key=lambda kv: kv[1][0][0])


def onregister_chains(corr: Correspondence):
    """Model residues renumbered onto reference numbering, unmatched ones dropped.

    Dropping rather than keeping matters: under residue-ID pairing a kept-but-
    unmatched model residue can collide with a reference residue number and get
    mis-paired. An unmatched model residue contributes to neither the numerator
    nor the denominator of a reference-normalised score.
    """
    out = []
    for p in corr.pairings:
        if p.pairs:
            out.append((p.ref_cid, sorted(p.pairs, key=lambda t: t[0])))
    return out


def reference_chains(ref: Structure):
    return [(c.cid, [(r.seqid.num, r) for r in c.residues]) for c in ref.chains]
