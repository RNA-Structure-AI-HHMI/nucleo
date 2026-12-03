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

"""Write an input JSON carrying conditioning.contact_pairs and, optionally, an atom template built from a reference.

Every residue number here is the TARGET's (1-based construct numbering, chain letters as the pipeline assigns them:
physical chains in listing order, ligands and count copies included). A reference structure (ground truth, holo
homolog, any PDB / mmCIF) is mapped onto the target by sequence alignment per chain and by CCD code for ligands.

Contact sources (combine freely; duplicates are dropped, closest pairs kept first):
  --pairs TSV               explicit pairs, header chain_i res_i atom_i chain_j res_j atom_j weight
                            (atom_* and weight optional). Ligand sides need an atom name; polymer sides take none.
  --ligand-pocket CCD       every target residue with a heavy atom within --shell of the reference ligand (or of
                            its --ligand-atoms moiety) -> one atom-wise pair residue -> nearest ligand atom.
  --site SPEC --partner SPEC
                            residue pairs between two sets with a heavy-atom contact within --shell in the
                            reference (same-chain neighbours |i-j| <= 2 skipped; the model masks them).
  --max-pairs N             keep the N closest derived pairs.
Atom template (rung 2):
  --atom-template OUT.cif   reference atoms of --atom-template-res SPEC (plus the --ligand-pocket ligand) written in
                            target chain letters and numbering, with identity atom_template_mappings. A residue
                            whose base differs from the target keeps only its sugar-phosphate atoms (matching is
                            by atom name, so base-ring names of another base would land on wrong geometry).

Example (public tutorial target):
  python build_conditioned_inputs.py --input-json tutorial/examples/03_ligand_9HRO/input_msa_off_tpl_off.json \\
      --reference tutorial/examples/03_ligand_9HRO/groundtruth.cif --ligand-pocket TOY --shell 4 --max-pairs 5 \\
      --out contact_toy.json
The printed `expect:` line is the Contact map log line the run must show.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contact_satisfaction import (
    CENTRE,
    load_entry,
    load_residues,
    parse_spec,  # noqa: E402
    query_chains,
    query_view,
)

BACKBONE = {
    "P",
    "OP1",
    "OP2",
    "OP3",
    "O5'",
    "C5'",
    "C4'",
    "O4'",
    "C3'",
    "O3'",
    "C2'",
    "O2'",
    "C1'",
    "N",
    "CA",
    "C",
    "O",
    "CB",
}


def min_dist(a, b):
    A, B = np.array(list(a.values())), np.array(list(b.values()))
    return float(np.min(np.linalg.norm(A[:, None] - B[None], axis=-1)))


def read_pairs_tsv(path):
    """Contact pairs from a TSV (chain_i, res_i, chain_j, res_j, optional weight, atom_i, atom_j), as
    (None, pair) items in the form of the pairs read from a JSON.
    """
    out = []
    with open(path) as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            p = {
                "chain_i": row["chain_i"],
                "res_i": int(row["res_i"]),
                "chain_j": row["chain_j"],
                "res_j": int(row["res_j"]),
                "weight": float(row.get("weight") or 1.0),
            }
            for s in ("i", "j"):
                if (row.get(f"atom_{s}") or "").strip():
                    p[f"atom_{s}"] = row[f"atom_{s}"].strip()
            out.append((None, p))
    return out


def check_pair(p, qchains):
    """Refuse a pair the model would drop (agentic/REFERENCE.md section 6: unmapped pairs are dropped with a warning)."""
    by = {q.letter: q for q in qchains}
    for s in ("i", "j"):
        q = by.get(p[f"chain_{s}"])
        if q is None:
            sys.exit(f"pair {p}: no chain {p[f'chain_{s}']} (chains {sorted(by)})")
        n = len(q.seq) if q.seq else len(q.ccd)
        if not 1 <= p[f"res_{s}"] <= n:
            sys.exit(f"pair {p}: residue {p[f'res_{s}']} outside chain {q.letter} (1-{n})")
        atom = p.get(f"atom_{s}")
        if q.kind in ("ligand", "ion") and not atom:
            sys.exit(
                f"pair {p}: ligand side needs atom_{s}; a residue-level ligand contact lands on one arbitrary atom"
            )
        if q.kind not in ("ligand", "ion") and atom and atom != CENTRE[q.kind]:
            sys.exit(f"pair {p}: polymer side atom_{s}={atom} is not the token centre atom; the model drops it")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-json", required=True)
    ap.add_argument("--name", help="entry name when the input JSON holds several")
    ap.add_argument("--out", required=True, help="output input JSON (a one-entry list)")
    ap.add_argument("--reference", help="structure for derived contacts and the atom template")
    ap.add_argument(
        "--chain-map",
        action="append",
        default=[],
        metavar="Q=REF",
        help="force target chain Q onto reference chain REF (repeatable)",
    )
    ap.add_argument("--pairs", help="explicit pairs TSV (target numbering)")
    ap.add_argument("--ligand-pocket", metavar="CCD", help="derive atom-wise pocket contacts to this ligand")
    ap.add_argument("--ligand-atoms", help="comma-separated ligand atoms (a moiety) for --ligand-pocket")
    ap.add_argument("--site", help="residue set, e.g. A:10-14")
    ap.add_argument("--partner", help="residue set paired with --site, e.g. A:40-48 or B")
    ap.add_argument("--shell", type=float, default=4.0, help="heavy-atom cutoff for derived pairs (A)")
    ap.add_argument("--max-pairs", type=int, default=0, help="keep the N closest derived pairs (0 = all)")
    ap.add_argument("--weight", type=float, default=1.0, help="weight of derived pairs (<0 = far apart)")
    ap.add_argument("--atom-template", help="write an atom-template CIF here")
    ap.add_argument("--atom-template-res", help="target residues for the atom template, e.g. A:10-14")
    a = ap.parse_args()

    _, entry = load_entry(a.input_json, a.name)
    qchains = query_chains(entry)
    by = {q.letter: q for q in qchains}
    derived = []
    view = None
    if a.ligand_pocket or a.site or a.atom_template:
        if not a.reference:
            sys.exit("--ligand-pocket / --site / --atom-template need --reference")
        view, report = query_view(load_residues(a.reference), qchains, dict(x.split("=", 1) for x in a.chain_map))
        print("[map] " + "; ".join(report))

    lig_key = None
    if a.ligand_pocket:
        code = a.ligand_pocket.upper()
        lig_key = next((k for k, r in view.items() if by[k[0]].kind in ("ligand", "ion") and r.name == code), None)
        if lig_key is None:
            sys.exit(f"ligand {code} is not in both the input and the reference")
        lig = view[lig_key].atoms
        if a.ligand_atoms:
            names = [x.strip() for x in a.ligand_atoms.split(",")]
            missing = [n for n in names if n not in lig]
            if missing:
                sys.exit(f"--ligand-atoms not in reference {code}: {missing}")
            lig = {n: lig[n] for n in names}
        for (c, n), r in view.items():
            if by[c].kind in ("ligand", "ion"):
                continue
            d = min_dist(r.atoms, lig)
            if d > a.shell:
                continue
            near = min(lig, key=lambda x: min(np.linalg.norm(v - lig[x]) for v in r.atoms.values()))
            derived.append(
                (
                    d,
                    {
                        "chain_i": c,
                        "res_i": n,
                        "chain_j": lig_key[0],
                        "res_j": lig_key[1],
                        "atom_j": near,
                        "weight": a.weight,
                    },
                )
            )
        print(f"[pocket] {len(derived)} residues within {a.shell} A of {code}")

    if a.site or a.partner:
        if not (a.site and a.partner):
            sys.exit("--site and --partner go together")
        s1, s2 = parse_spec(a.site, qchains), parse_spec(a.partner, qchains)
        seen = set()
        for k1 in sorted(s1):
            for k2 in sorted(s2):
                if k1 == k2 or (k2, k1) in seen or k1 not in view or k2 not in view:
                    continue
                if by[k1[0]].kind in ("ligand", "ion") or by[k2[0]].kind in ("ligand", "ion"):
                    sys.exit("--site / --partner take polymer residues; use --ligand-pocket for a ligand")
                if k1[0] == k2[0] and abs(k1[1] - k2[1]) <= 2:
                    continue
                seen.add((k1, k2))
                d = min_dist(view[k1].atoms, view[k2].atoms)
                if d <= a.shell:
                    derived.append(
                        (d, {"chain_i": k1[0], "res_i": k1[1], "chain_j": k2[0], "res_j": k2[1], "weight": a.weight})
                    )

    derived.sort(key=lambda x: x[0])
    if a.max_pairs:
        derived = derived[: a.max_pairs]
    pairs = read_pairs_tsv(a.pairs) if a.pairs else []
    pairs += derived
    out_pairs, keys = [], set()
    for _, p in pairs:
        check_pair(p, qchains)
        k = tuple(sorted([(p["chain_i"], p["res_i"], p.get("atom_i")), (p["chain_j"], p["res_j"], p.get("atom_j"))]))
        if k not in keys:
            keys.add(k)
            out_pairs.append(p)
    for d, p in derived:
        print(
            f"[pair] {p['chain_i']}:{p['res_i']} - {p['chain_j']}:{p['res_j']}"
            f"{'.' + p['atom_j'] if p.get('atom_j') else ''}  {d:.2f} A"
        )

    cond = dict(entry.get("conditioning") or {})
    if out_pairs:
        cond["contact_pairs"] = out_pairs

    if a.atom_template:
        import gemmi

        keys_t = sorted(parse_spec(a.atom_template_res, qchains)) if a.atom_template_res else []
        if lig_key:
            keys_t.append(lig_key)
        if not keys_t:
            sys.exit("--atom-template needs --atom-template-res and/or --ligand-pocket")
        st = gemmi.Structure()
        st.add_model(gemmi.Model("1"))
        chains, mappings, n_atoms = {}, [], 0
        for c, n in keys_t:
            r = view.get((c, n))
            if r is None:
                print(f"[atom-template] {c}:{n} not in the reference; skipped")
                continue
            q = by[c]
            atoms = r.atoms
            if q.kind in ("rna", "dna", "protein") and r.one != q.seq[n - 1]:
                atoms = {k: v for k, v in atoms.items() if k in BACKBONE}
                print(f"[atom-template] {c}:{n} reference {r.name} vs target {q.seq[n - 1]}: sugar-phosphate only")
            res = gemmi.Residue()
            res.name = r.name
            res.seqid = gemmi.SeqId(n, " ")
            res.het_flag = "H" if q.kind in ("ligand", "ion") else "A"
            for name, xyz in atoms.items():
                at = gemmi.Atom()
                at.name = name
                at.element = gemmi.Element(r.elements[name])
                at.pos = gemmi.Position(*xyz)
                at.occ = 1.0
                res.add_atom(at)
                n_atoms += 1
            if c not in chains:
                chains[c] = gemmi.Chain(c)
            chains[c].add_residue(res)
            mappings.append({"template_chain": c, "template_res": n, "query_chain": c, "query_res": n})
        for c in sorted(chains, key=lambda x: [q.letter for q in qchains].index(x)):
            st[0].add_chain(chains[c])
        st.setup_entities()
        Path(a.atom_template).parent.mkdir(parents=True, exist_ok=True)
        st.make_mmcif_document().write_file(a.atom_template)
        cond["atom_template_cif"] = str(Path(a.atom_template).resolve())
        cond["atom_template_mappings"] = mappings
        print(
            f"[atom-template] {a.atom_template}: {len(mappings)} residues, {n_atoms} atoms "
            f"(log should show '{n_atoms} atoms matched across {len(mappings)} residue mappings' if every "
            f"atom name exists in the target)"
        )

    if not cond.get("contact_pairs") and "atom_template_cif" not in cond:
        sys.exit("nothing to write: no pairs and no atom template")
    new = dict(entry)
    new["conditioning"] = cond
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps([new], indent=1))
    n_in = sum(1 for p in out_pairs if p["weight"] > 0)
    n_far = sum(1 for p in out_pairs if p["weight"] < 0)
    print(f"[write] {a.out}: {len(out_pairs)} contact pairs")
    if out_pairs:
        print(
            f"expect: Contact map: {n_in} in-contact, {n_far} far-apart, from {len(out_pairs)} pairs "
            f"({len(out_pairs)} mapped, 0 unmapped)"
        )


if __name__ == "__main__":
    main()
