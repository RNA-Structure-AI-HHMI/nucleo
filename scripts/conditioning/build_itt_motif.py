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

"""Build the supervision files of an inference-time-training (ITT) run: seq.csv + coords_motif.csv.

coords_motif.csv holds the reference heavy atoms of the motif residues only, renumbered to the target; every other
residue is absent, so its coordinate mask is 0 and the overfit supervises the motif alone (dataset
`itt_motif`). seq.csv holds the full target sequence (chains joined by ':'); --ligand adds the `ligand_ccd`
column and a ligand row (only ligand atoms whose names are in the loader's 27 nucleotide atom names are supervised;
the rest are reported and dropped).

The reference is mapped onto the target by sequence alignment per chain; --ref-map pins a segment instead
(TCHAIN:START-END=RCHAIN:RSTART, reference numbering = label_seq for mmCIF). Every motif residue must have the
same base in target and reference, or the script stops: a register slip here trains toward the wrong geometry.

--atom-template also writes the motif as an atom-template CIF (target numbering) and conditioning.json with
atom_template_cif + identity mappings: pass it to train_rna.py as
--data.itt_motif.base_info.conditioning_json_fpath (the dataset has no template featurizer, so the
leak_atom_template_* flags cannot feed it), and put the same block in the prediction input.

Example (public tutorial target):
  python build_itt_motif.py --input-json tutorial/examples/01_monomer_9OBM/input_msa_off_tpl_off.json \\
      --reference tutorial/examples/01_monomer_9OBM/groundtruth.cif --motif A:20-30 --out itt_9obm
"""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contact_satisfaction import load_entry, load_residues, parse_spec, query_chains, query_view  # noqa: E402

# Atom columns read by the itt_motif loader (nucleo/data/dataset_rna.py ATOM_NAMES).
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


def explicit_view(residues, maps, qchains):
    """{(q_letter, q_res): Res} from TCHAIN:START-END=RCHAIN:RSTART segments."""
    by = {(r.chain, r.num): r for r in residues if r.polymer}
    view = {}
    for m in maps:
        g = re.fullmatch(r"(\w+):(\d+)-(\d+)=(\w+):(-?\d+)", m)
        if not g:
            sys.exit(f"bad --ref-map {m!r}; want TCHAIN:START-END=RCHAIN:RSTART")
        tc, t0, t1, rc, r0 = g.group(1), int(g.group(2)), int(g.group(3)), g.group(4), int(g.group(5))
        for k in range(t1 - t0 + 1):
            r = by.get((rc, r0 + k))
            if r is None:
                sys.exit(f"--ref-map {m}: reference has no residue {rc}:{r0 + k}")
            view[(tc, t0 + k)] = r
    return view


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-json", required=True, help="target input JSON (RNA chains, optionally one ligand)")
    ap.add_argument("--name", help="entry name when the input JSON holds several")
    ap.add_argument("--reference", required=True, help="structure carrying the wanted motif geometry")
    ap.add_argument("--motif", required=True, help="target residues to supervise, e.g. A:20-30,A:45-48")
    ap.add_argument("--ref-map", action="append", default=[], help="TCHAIN:START-END=RCHAIN:RSTART (repeatable)")
    ap.add_argument(
        "--chain-map",
        action="append",
        default=[],
        metavar="Q=REF",
        help="force target chain Q onto reference chain REF for the alignment (repeatable)",
    )
    ap.add_argument("--ligand", metavar="CCD", help="also supervise this ligand (must be in input and reference)")
    ap.add_argument("--target-id", help="sample id (default: the entry name)")
    ap.add_argument("--temporal-cutoff", default="2030-01-01")
    ap.add_argument(
        "--atom-template", action="store_true", help="also write motif_atom_template.cif + conditioning.json"
    )
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args()

    _, entry = load_entry(a.input_json, a.name)
    qchains = query_chains(entry)
    rna = [q for q in qchains if q.kind == "rna"]
    other = [q for q in qchains if q.kind not in ("rna", "ligand")]
    ligs = [q for q in qchains if q.kind == "ligand"]
    if other or len(ligs) > 1 or not rna or any(q.letter != chr(ord("A") + i) for i, q in enumerate(rna)):
        sys.exit("itt_motif takes RNA chains first (A, B, ...) and at most one ligand after them")
    if ligs and not a.ligand:
        print(f"[note] input ligand {ligs[0].ccd} is dropped: pass --ligand to keep and supervise it")
    tid = a.target_id or entry.get("name", "target")

    residues = load_residues(a.reference)
    if a.ref_map:
        view = explicit_view(residues, a.ref_map, qchains)
        report = [f"explicit map: {', '.join(a.ref_map)}"]
    else:
        view, report = query_view(residues, qchains, dict(x.split("=", 1) for x in a.chain_map))
    print("[map] " + "; ".join(report))

    motif = sorted(parse_spec(a.motif, qchains))
    if any(c not in [q.letter for q in rna] for c, _ in motif):
        sys.exit("--motif takes RNA residues; supervise a ligand with --ligand")
    seq = {q.letter: q.seq.replace("T", "U") for q in rna}
    rows, bad, n_atoms = [], [], 0
    for c, n in motif:
        r = view.get((c, n))
        if r is None:
            bad.append(f"{c}:{n} has no reference residue")
            continue
        rbase = r.one.replace("T", "U")
        if rbase != seq[c][n - 1]:
            bad.append(f"{c}:{n} target {seq[c][n - 1]} vs reference {r.chain}:{r.name}{r.num}")
            continue
        row = {"ID": f"{tid}_{n}", "resname": seq[c][n - 1], "resid": n}
        if len(rna) > 1:
            row["chain"] = c
        for nm in ATOM_NAMES:
            xyz = r.atoms.get(nm)
            for ax, v in zip("xyz", xyz if xyz is not None else ("", "", "")):
                row[f"{nm}_{ax}_1"] = f"{v:.3f}" if xyz is not None else ""
        n_atoms += sum(nm in r.atoms for nm in ATOM_NAMES)
        rows.append((c, n, r, row))
    if bad:
        sys.exit("base-identity check failed (fix the map before training):\n  " + "\n  ".join(bad))

    lig_row, lig_res = None, None
    if a.ligand:
        code = a.ligand.upper()
        if not ligs or code not in ligs[0].ccd:
            sys.exit(f"--ligand {code} is not the input's ligand")
        lig_res = view.get((ligs[0].letter, 1))
        if lig_res is None or lig_res.name != code:
            sys.exit(f"reference has no {code} mapped to the input ligand")
        kept = [nm for nm in ATOM_NAMES if nm in lig_res.atoms]
        dropped = sorted(set(lig_res.atoms) - set(ATOM_NAMES))
        print(f"[ligand] {code}: {len(kept)} atoms supervised {kept}; {len(dropped)} not supervisable {dropped}")
        if not kept:
            print(f"[ligand] WARNING: no {code} atom is supervisable; the ligand is in the example but unsupervised")
        else:
            lig_row = {"ID": f"{tid}_", "resname": code, "resid": ""}
            if len(rna) > 1:
                lig_row["chain"] = ""
            for nm in ATOM_NAMES:
                xyz = lig_res.atoms.get(nm)
                for ax, i in zip("xyz", range(3)):
                    lig_row[f"{nm}_{ax}_1"] = f"{xyz[i]:.3f}" if xyz is not None else ""

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seq_cols = ["target_id", "sequence", "temporal_cutoff", "description", "source", "pdb_id"]
    seq_row = {
        "target_id": tid,
        "sequence": ":".join(seq[q.letter] for q in rna),
        "temporal_cutoff": a.temporal_cutoff,
        "description": f"ITT motif {a.motif}",
        "source": "overfit",
        "pdb_id": tid,
    }
    if a.ligand:
        seq_cols.append("ligand_ccd")
        seq_row["ligand_ccd"] = a.ligand.upper()
    with open(out / "seq.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=seq_cols)
        w.writeheader()
        w.writerow(seq_row)
    cols = (
        ["ID", "resname", "resid"]
        + (["chain"] if len(rna) > 1 else [])
        + [f"{nm}_{ax}_1" for nm in ATOM_NAMES for ax in "xyz"]
    )
    with open(out / "coords_motif.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for *_, row in rows:
            w.writerow(row)
        if lig_row:
            w.writerow(lig_row)
    print(f"[write] {out}/seq.csv, {out}/coords_motif.csv: {len(rows)} residues, {n_atoms} supervised atoms")

    if a.atom_template:
        import gemmi

        st = gemmi.Structure()
        st.add_model(gemmi.Model("1"))
        chains, mappings = {}, []
        items = [(c, n, r) for c, n, r, _ in rows] + ([(ligs[0].letter, 1, lig_res)] if lig_res else [])
        for c, n, r in items:
            res = gemmi.Residue()
            res.name, res.seqid = r.name, gemmi.SeqId(n, " ")
            res.het_flag = "A" if r.polymer else "H"
            for nm, xyz in r.atoms.items():
                at = gemmi.Atom()
                at.name, at.element, at.pos, at.occ = nm, gemmi.Element(r.elements[nm]), gemmi.Position(*xyz), 1.0
                res.add_atom(at)
            chains.setdefault(c, gemmi.Chain(c)).add_residue(res)
            mappings.append({"template_chain": c, "template_res": n, "query_chain": c, "query_res": n})
        for c in chains:
            st[0].add_chain(chains[c])
        st.setup_entities()
        cif = (out / "motif_atom_template.cif").resolve()
        st.make_mmcif_document().write_file(str(cif))
        cond = {"atom_template_cif": str(cif), "atom_template_mappings": mappings}
        (out / "conditioning.json").write_text(json.dumps(cond, indent=1))
        print(f"[write] {cif} + {out}/conditioning.json: {len(mappings)} residue mappings")


if __name__ == "__main__":
    main()
