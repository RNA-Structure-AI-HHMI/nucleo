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

"""Build a multi-slot C1' template CSV for ONE query chain from curated homolog structures (no ground truth used).

Each homolog becomes one slot through a sequence alignment (2/-1/-2/-0.5) of its chain to the query: the C1' of
every aligned template residue lands on its query row, every other row is empty (NaN to the loader). The template
side is the chain's full deposited sequence (mmCIF entity sequence; unmodelled residues included, so a gap in the
model stays a gap), and template overhangs at either end cost nothing: a query that is one domain of a longer
template chain lands on that domain. A file without an entity sequence (PDB without SEQRES) falls back to the
modelled residues, joined. The loader
reads at most 4 slots, so with more candidates the best 4 are kept, ranked by n_identical (identical aligned bases),
then by aligned count.

Usage:
    python scripts/templates/build_multi_template.py <QUERY_SEQ> <OUT_CSV> <HOM1.cif>[:CHAIN] <HOM2.cif>[:CHAIN] ...

Output: ID q_<i> (i = 1..len(query); the loader keys rows by the integer after the last underscore), resname = the
query, resid = i, x/y/z_1..N. The query is used as given: pass it upper case with U.

Chains and residues:
  * A file with more than one chain needs `path:CHAIN`; a missing chain is an error, never a fallback.
  * A residue counts if it is in the chain's polymer and has a C1'. Modified nucleotides are named by gemmi's residue
    table (PSU -> U); one the table does not know is written 'N' (aligns as a mismatch, coordinates kept). Ligands
    outside the polymer are excluded.
  * One global alignment per template: a chimera or fusion paints cargo coordinates onto scaffold rows, and a
    circularly permuted query recovers one block or the other. Check such templates yourself.
  * Slots are not deduplicated and not capped across chains: the 4-template budget is a total over all chains.
"""

import sys, csv, os, gemmi
from Bio import Align

MAX_SLOTS = 4
STD = {"A", "C", "G", "U"}


def _base_of(res):
    """One-letter base for a polymer residue: standard as is, modified through gemmi's table, else 'N'."""
    return _base_of_name(res.name)


def _base_of_name(name):
    n = name.strip().upper()
    if n in STD:
        return n
    info = gemmi.find_tabulated_residue(n)
    if info is not None:
        code = info.one_letter_code.strip().upper()
        if code in STD:
            return code
    return "N"


def chain_residues(path, chain=None):
    """Polymer nucleotide residues (with a C1') of the requested chain, in order. chain=None only for a one-chain
    file."""
    st = gemmi.read_structure(path)
    st.setup_entities()
    names = [c.name for c in st[0]]
    if chain is None:
        if len(names) != 1:
            raise SystemExit(
                f"{os.path.basename(path)}: {len(names)} chains {names}; name one explicitly as "
                f"'{os.path.basename(path)}:<CHAIN>'."
            )
        chain = names[0]
    if chain not in names:
        raise SystemExit(f"{os.path.basename(path)}: chain {chain!r} not found; has {names}")
    # Iterate the polymer span directly: gemmi returns a fresh wrapper per iteration, so an id()-membership test
    # against the span matches nothing.
    return [r for r in st[0][chain].get_polymer() if r.find_atom("C1'", "*")]


def template_sequence(hom, chain=None):
    """(template sequence, {template index: residue with a C1'}). The full entity sequence with modelled residues
    placed by label_seq when the file has one, else the modelled residues joined (index = their order)."""
    res = chain_residues(hom, chain)
    st = gemmi.read_structure(hom)
    st.setup_entities()
    name = chain or st[0][0].name
    ent = st.get_entity_of(st[0][name].get_polymer())
    full = [gemmi.Entity.first_mon(m) for m in ent.full_sequence] if ent is not None else []
    if full and res and all(r.label_seq is not None and 1 <= r.label_seq <= len(full) for r in res):
        return "".join(_base_of_name(m) for m in full), {r.label_seq - 1: r for r in res}
    return "".join(_base_of(r) for r in res), dict(enumerate(res))


def slot(qseq, hom, chain=None):
    """Return (q2t mapping {query_idx: C1' pos}, n_identical aligned bases)."""
    tseq, idx = template_sequence(hom, chain)
    a = Align.PairwiseAligner()
    a.mode = "global"
    a.match_score = 2
    a.mismatch_score = -1
    a.open_gap_score = -2
    a.extend_gap_score = -0.5
    a.query_end_gap_score = 0  # template residues beyond either end of the query are free
    aln = a.align(tseq, qseq)[0]
    q2t, n_ident = {}, 0
    for (ts, te), (qs, qe) in zip(aln.aligned[0], aln.aligned[1]):
        for k in range(te - ts):
            r = idx.get(ts + k)
            c1 = r.find_atom("C1'", "*") if r is not None else None
            if c1:
                q2t[int(qs + k)] = c1.pos
                if tseq[ts + k] == qseq[qs + k]:
                    n_ident += 1
    return q2t, n_ident


def parse_spec(spec):
    """'file.cif:B' -> ('file.cif', 'B'); 'file.cif' -> ('file.cif', None). Split on the last colon, only when the
    tail looks like a chain id (<= 4 characters, no '/') and the head is an existing file."""
    if ":" in spec:
        head, tail = spec.rsplit(":", 1)
        if tail and len(tail) <= 4 and "/" not in tail and os.path.exists(head):
            return head, tail
    return spec, None


def build(qseq, out, specs, max_slots=MAX_SLOTS):
    """Write the multi-slot CSV for query `qseq` to `out` from the `specs` (path or path:chain), best identity
    then coverage first, at most `max_slots` slots; returns the number of slots written.
    """
    scored = []
    for s in specs:
        path, chain = parse_spec(s)
        q2t, ni = slot(qseq, path, chain)
        scored.append((path, chain, q2t, len(q2t), ni))
    scored.sort(key=lambda x: (-x[4], -x[3]))
    kept, dropped = scored[:max_slots], scored[max_slots:]
    slots = [k[2] for k in kept]
    cols = ["ID", "resname", "resid"]
    for n in range(1, len(slots) + 1):
        cols += [f"x_{n}", f"y_{n}", f"z_{n}"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, b in enumerate(qseq):
            row = {"ID": f"q_{i + 1}", "resname": b, "resid": i + 1}
            for n, sl in enumerate(slots, 1):
                p = sl.get(i)
                row[f"x_{n}"] = f"{p.x:.3f}" if p else ""
                row[f"y_{n}"] = f"{p.y:.3f}" if p else ""
                row[f"z_{n}"] = f"{p.z:.3f}" if p else ""
            w.writerow(row)
    tag = lambda k: f"{os.path.basename(k[0])}{':' + k[1] if k[1] else ''}"
    kept_str = ", ".join(f"{tag(k)}(cov{k[3]},id{k[4]})" for k in kept)
    msg = f"multi-template: kept {len(slots)}/{len(specs)} slots (cap {max_slots}) -> {out}\n  kept: {kept_str}"
    if dropped:
        msg += f"\n  dropped (lower id/cov): {', '.join(tag(d) for d in dropped)}"
    print(msg)
    return len(slots)


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 2)
    build(sys.argv[1], sys.argv[2], sys.argv[3:])
