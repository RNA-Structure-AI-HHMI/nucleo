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

"""unpaired_engagement: are the unpaired nucleotides outside terminal loops engaged? (SCO-03)

"Unpaired" in a secondary-structure diagram means "not in a canonical helix", not "exposed". Outside a hairpin
(terminal) loop, an unpaired nucleotide of a folded RNA, above all an aptamer or a SELEX product, usually makes
a tertiary contact. A model that leaves internal-loop, bulge or junction nucleotides splayed into solvent is
building an open, non-functional pocket.

Checked positions: every unpaired position of --ss that is not in a hairpin loop and not in a 5' or 3' tail,
plus any --extra positions (an essential loop base, a tail). Positions are 1-based along the chain, the
numbering of the dot-bracket (equal to the residue numbers of a Nucleo prediction). --ss applies to every
chain in --chains (default: every nucleotide chain of the same length), so a homodimer is checked per chain.

Per checked residue, from DSSR and biotite:
  tertiary pair   any DSSR base pair to a partner other than i-1 / i+1 of the same chain
  tertiary stack  shares a DSSR stack column with a residue other than i-1 / i+1 of the same chain;
                  stacking on a sequence neighbour is what every loop base does
  rel_sasa        base-atom SASA in the model / SASA of the base atoms alone (0 buried, 1 exposed): supporting
                  evidence only, it does not separate right from wrong folds by itself
Per structure:
  n_checked           residues checked
  n_dangling          checked residues with no tertiary pair and no tertiary stack
  n_dangling_exposed  of those, the ones also above --sasa-max (default 0.30): the SCO-03 score (lower is better)
  dangling            their labels; detail: label:pair/stack/rel_sasa for every checked residue

Usage:
  python unpaired_engagement.py model.pdb --ss '((((...(((.....)))...))))'
  python unpaired_engagement.py --pool pool.tsv --ss "$(cat ss.txt)" --extra 15 --out engagement.tsv
"""

from __future__ import annotations
import argparse, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gates"))
import _structure as S

OPEN, CLOSE = "([{<", ")]}>"
BACKBONE = {"P", "OP1", "OP2", "OP3", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"}


def must_engage(ss, extra=()):
    """1-based unpaired positions outside hairpin loops and terminal tails, plus extra."""
    partner, stacks = {}, {c: [] for c in OPEN}
    for i, c in enumerate(ss, 1):
        if c in OPEN:
            stacks[c].append(i)
        elif c in CLOSE:
            o = OPEN[CLOSE.index(c)]
            if not stacks[o]:
                raise ValueError(f"unbalanced {c} at {i}")
            j = stacks[o].pop()
            partner[i], partner[j] = j, i
        elif c not in ".-,:_":
            raise ValueError(f"unknown dot-bracket character {c!r}")
    if any(stacks.values()):
        raise ValueError("unbalanced dot-bracket")
    if not partner:
        raise ValueError("dot-bracket has no pairs")
    first, last = min(partner), max(partner)
    out = set()
    i = first
    while i <= last:
        if i in partner:
            i += 1
            continue
        j = i
        while j + 1 <= last and j + 1 not in partner:
            j += 1
        hairpin = partner.get(i - 1) == j + 1
        if not hairpin:
            out.update(range(i, j + 1))
        i = j + 1
    return sorted(out | set(extra))


def _atom_array(res_list):
    import biotite.structure as struc

    rec = [(r, n, x) for r in res_list for n, x in r.atoms.items()]
    arr = struc.AtomArray(len(rec))
    arr.coord = np.array([x for _, _, x in rec])
    arr.element = np.array([r.elems[n].upper() for r, n, _ in rec])
    arr.chain_id = np.array([r.chain for r, _, _ in rec])
    arr.res_id = np.array([r.num for r, _, _ in rec])
    arr.res_name = np.array([r.name for r, _, _ in rec])
    arr.atom_name = np.array([n for _, n, _ in rec])
    return arr, rec


def measure(path, ss="", chains=None, extra=(), sasa_max=0.30):
    """The engagement columns of one structure: the checked unpaired positions (outside hairpin loops and tails,
    plus `extra`) with no tertiary pair and no tertiary stack, how many of them are exposed above `sasa_max`,
    and per-residue detail.
    """
    import biotite.structure as struc

    res = S.read(path)
    L = len(ss)
    if chains:
        ids = chains
        for c in ids:
            if len(S.chain_residues(res, c)) != L:
                raise ValueError(f"chain {c} has {len(S.chain_residues(res, c))} nucleotides, --ss has {L}")
    else:
        ids = [c for c in S.chain_ids(res, ("nuc",)) if len(S.chain_residues(res, c)) == L]
        if not ids:
            raise ValueError(f"no nucleotide chain of length {L}")
    pos = must_engage(ss, extra)
    txt = S.run_dssr(path)

    def tertiary(a, b):
        return not (a[0] == b[0] and abs(a[1] - b[1]) <= 1)

    t_pair, t_stack = set(), set()
    for a, b in S.dssr_pairs(txt):
        if tertiary(a, b):
            t_pair.update((a, b))
    for col in S.dssr_stacks(txt):
        for k, x in enumerate(col):
            for y in col[k + 1 :]:
                a, b = (x[0], x[2]), (y[0], y[2])
                if tertiary(a, b):
                    t_stack.update((a, b))

    arr, rec = _atom_array(res)
    sasa = struc.sasa(arr, vdw_radii="Single", point_number=200)
    dangling, exposed, detail = [], 0, []
    for ch in ids:
        nucs = S.chain_residues(res, ch)
        for p in pos:
            r = nucs[p - 1]
            idx = [k for k, (rr, n, _) in enumerate(rec) if rr is r and n not in BACKBONE]
            alone, _ = _atom_array([r])
            keep = np.array([n not in BACKBONE for n in alone.atom_name])
            iso = float(np.nansum(struc.sasa(alone[keep], vdw_radii="Single", point_number=200)))
            rel = float(np.nansum(sasa[idx])) / iso if iso > 0 else float("nan")
            tp, ts = r.key in t_pair, r.key in t_stack
            if not (tp or ts):
                dangling.append(r.label())
                exposed += int(not rel <= sasa_max)
            detail.append(f"{r.label()}:{int(tp)}/{int(ts)}/{rel:.2f}")
    return {
        "chains": ",".join(ids),
        "n_checked": len(detail),
        "n_dangling": len(dangling),
        "n_dangling_exposed": exposed,
        "dangling": ",".join(dangling) or "-",
        "detail": ";".join(detail),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_io_args(ap)
    ap.add_argument("--ss", required=True, help="dot-bracket of one chain (brackets ()[]{}<>)")
    ap.add_argument("--chains", help="comma-separated chains the --ss applies to (default: every chain of its length)")
    ap.add_argument("--extra", default="", help="comma-separated 1-based positions to check as well")
    ap.add_argument("--sasa-max", type=float, default=0.30)
    a = ap.parse_args()
    extra = [int(x) for x in a.extra.split(",") if x.strip()]
    if any(not 1 <= p <= len(a.ss) for p in extra):
        sys.exit(f"ERROR: --extra positions must be within 1-{len(a.ss)}")
    print(f"checked positions: {must_engage(a.ss, extra)}", file=sys.stderr)
    rows = S.run_all(
        measure,
        S.inputs(a),
        a.workers,
        ss=a.ss,
        chains=a.chains.split(",") if a.chains else None,
        extra=extra,
        sasa_max=a.sasa_max,
    )
    S.write_tsv(rows, a.out)


if __name__ == "__main__":
    main()
