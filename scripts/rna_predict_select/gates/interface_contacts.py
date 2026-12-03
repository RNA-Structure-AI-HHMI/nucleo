#!/usr/bin/env python3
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

"""interface_contacts: inter-chain contact gate for multimers (GATE-04).

A confident multimer can place its chains apart: every chain folds and nothing touches, and the assembly
gate in selection (each chain within 5 A of another) passes a single grazing contact. A real interface makes
many heavy-atom contacts. Per structure, over every pair of the given chains (polymer residues only):

  n_contacts       inter-chain heavy-atom pairs closer than --cutoff (default 4.0 A)
  n_close          inter-chain heavy-atom pairs closer than --clash (default 2.0 A; a real interface has none)
  min_heavy        closest inter-chain heavy-atom approach (A)
  n_bp_inter       inter-chain DSSR base pairs
  weakest_pair     chain pair with the fewest contacts, and its count (a 3-chain model can pass on one interface)
  per_pair         contacts per chain pair
  centroid_dist    for two chains: distance between their C1' (nucleotide) or CA (protein) centroids, else NA
  c2_residual      for two chains of identical sequence: C1' RMSD of the assembly onto its chain-swapped self
                   (0 = exact two-fold), else NA

Usage:
  python interface_contacts.py model_*.pdb [--chains A,B] [--out interface.tsv]
  python interface_contacts.py --pool pool.tsv --out interface.tsv --workers 1
"""

from __future__ import annotations
import argparse, itertools, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _structure as S


def measure(path, chains=None, cutoff=4.0, clash=2.0):
    """The inter-chain contact columns of one structure: contacts within `cutoff` A, close pairs under `clash` A,
    the closest approach, inter-chain base pairs and the weakest chain pair.
    """
    res = S.read(path)
    ids = chains or S.chain_ids(res)
    if len(ids) < 2:
        raise ValueError(f"needs two or more chains, found {ids}")
    per = {c: S.chain_residues(res, c, ("nuc", "protein")) for c in ids}
    for c, rr in per.items():
        if not rr:
            raise ValueError(f"chain {c} has no polymer residues")
    X = {c: S.coords(rr) for c, rr in per.items()}
    n_tot = n_close = 0
    dmin = np.inf
    pairs = {}
    for a, b in itertools.combinations(ids, 2):
        # strict "<": n_pairs_within counts pairs at distance <= r
        n = S.n_pairs_within(X[a], X[b], np.nextafter(cutoff, 0))
        pairs[f"{a}-{b}"] = n
        n_tot += n
        n_close += S.n_pairs_within(X[a], X[b], np.nextafter(clash, 0))
        dmin = min(dmin, S.min_dist(X[a], X[b])[0])
    weakest = min(pairs, key=pairs.get)
    bp = sum(1 for (ca, _), (cb, _) in S.dssr_pairs(S.run_dssr(path)) if ca != cb and ca in ids and cb in ids)
    c2 = cdist = float("nan")
    if len(ids) == 2:
        A, B = per[ids[0]], per[ids[1]]
        cdist = float(np.linalg.norm(S.coords(A, ("C1'", "CA")).mean(0) - S.coords(B, ("C1'", "CA")).mean(0)))
        if [r.name for r in A] == [r.name for r in B]:
            ca = {r.num: r.atoms["C1'"] for r in A if "C1'" in r.atoms}
            cb = {r.num: r.atoms["C1'"] for r in B if "C1'" in r.atoms}
            if len(ca) == len(A) and len(cb) == len(B) and len(ca) >= 3:
                P = np.concatenate([np.array(list(ca.values())), np.array(list(cb.values()))])
                Q = np.concatenate([np.array(list(cb.values())), np.array(list(ca.values()))])
                c2 = S.kabsch(P, Q)[2]
    return {
        "chains": ",".join(ids),
        "n_contacts": n_tot,
        "n_close": n_close,
        "min_heavy": float(dmin),
        "n_bp_inter": bp,
        "weakest_pair": f"{weakest}:{pairs[weakest]}",
        "per_pair": ";".join(f"{k}:{v}" for k, v in pairs.items()),
        "centroid_dist": cdist,
        "c2_residual": c2,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_io_args(ap)
    ap.add_argument("--chains", help="comma-separated chain ids (default: every polymer chain)")
    ap.add_argument("--cutoff", type=float, default=4.0)
    ap.add_argument("--clash", type=float, default=2.0)
    a = ap.parse_args()
    chains = a.chains.split(",") if a.chains else None
    rows = S.run_all(measure, S.inputs(a), a.workers, chains=chains, cutoff=a.cutoff, clash=a.clash)
    S.write_tsv(rows, a.out)


if __name__ == "__main__":
    main()
