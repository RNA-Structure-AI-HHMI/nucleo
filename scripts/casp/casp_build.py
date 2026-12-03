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

"""casp_build: a five-model bundle -> one CASP TS submission file (PLAYBOOK CASP-01 to CASP-03).

Layout: PFRMAT TS, TARGET, AUTHOR, METHOD lines (wrapped to 72 characters), then per model MODEL n, PARENT N/A, the
ATOM records with one TER after each chain, ENDMDL, and a final END. Polymer ATOM records only (hydrogens and HETATM
dropped; add ligands afterwards with casp_add_ligand.py); occupancy 1.00, element column filled, protein OXT kept,
no record over 80 columns, identical atom layout across models.

Chains: `--chain-map` lists `source:label` pairs in the output (template) order; `source:-` drops a chain (the RNA-only
file of a paired R / M target). Every source chain must be listed. The labels must obey the target-type rule taken
from the first letter of `--target`: R all numeric; M / A protein alphabetic and nucleic acid numeric; T / H all
alphabetic. A map that breaks it is refused.

5'-phosphate and B-factors: with `--raw` (the unrelaxed file of each rank), every atom takes the raw pLDDT by
(chain, residue, atom name), falling back to the raw residue mean, and residue 1 of every nucleic acid chain gets
P/OP1/OP2 rebuilt from the raw phosphate onto the input's C4'-C5'-O5' frame (rebuild_5p_phosphate.rebuild_phosphate,
with element-aware clearance); the input's own P/OP1/OP2/OP3 there are replaced and OP3 is not written (optional,
CASP-02). Without `--raw` the inputs ship as they are and must already carry P/OP1/OP2 and varied B-factors.

The AUTHOR code is read from the environment variable CASP_AUTHOR, or from one line on stdin; it is never an
argument and is never printed.

Usage (`--raw` needs numpy; set the code without echoing it, e.g. `read -rs CASP_AUTHOR; export CASP_AUTHOR`):
  python scripts/casp/casp_build.py --target M0000 \
      --inputs relaxed/rank_0{1..5}.pdb --raw raw/rank_0{1..5}.pdb \
      --chain-map B:A,A:0 --method-file method.txt --output M0000TS000.pdb
Then run scripts/casp_format_check.py on the output against the official template.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import textwrap
from collections import defaultdict
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
METHOD_WRAP = 72
AA3 = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "MSE",
    "SEC",
    "PYL",
}
PHOS = ("P", "OP1", "OP2")
FRAME = ("O5'", "C5'", "C4'")
RULES = {"R": "rna-only", "M": "protein-rna", "A": "protein-rna", "T": "protein", "H": "protein"}


def fail(msg):
    sys.exit(f"[error] {msg}")


def element_of(name, elem):
    elem = elem.strip()
    return elem if elem else name.strip().lstrip("0123456789")[0]


def read_atoms(path, records=("ATOM",)):
    """-> list of atom dicts in file order (hydrogens dropped)."""
    out = []
    for ln in Path(path).read_text().splitlines():
        if not ln.startswith(records):
            continue
        name = ln[12:16].strip()
        elem = element_of(name, ln[76:78] if len(ln) >= 78 else "")
        if elem.upper() in ("H", "D"):
            continue
        out.append(
            dict(
                rec=ln[:6].strip(),
                name=name,
                resn=ln[17:20].strip(),
                chain=ln[21],
                resi=int(ln[22:26]),
                x=float(ln[30:38]),
                y=float(ln[38:46]),
                z=float(ln[46:54]),
                b=float(ln[60:66]) if ln[60:66].strip() else 0.0,
                elem=elem.upper(),
            )
        )
    if not out:
        fail(f"no {'/'.join(records)} records in {path}")
    return out


def chain_role(resnames):
    """'protein' or 'rna' (nucleic acid), the same classification as scripts/casp_format_check.py."""
    resnames = set(resnames)
    if resnames & AA3:
        return "protein"
    if resnames <= {"A", "C", "G", "U", "N"}:
        return "rna"
    return "rna" if all(len(r) <= 2 for r in resnames) else "protein"


def check_label(rule, role, label):
    """The message for a chain label that breaks the target type's rule, or None when it fits."""
    if rule == "rna-only" and not label.isdigit():
        return f"R target: chain label '{label}' must be numeric"
    if rule == "protein-rna" and role == "protein" and not label.isalpha():
        return f"M / A target: protein chain label '{label}' must be alphabetic"
    if rule == "protein-rna" and role == "rna" and not label.isdigit():
        return f"M / A target: nucleic acid chain label '{label}' must be numeric"
    if rule == "protein" and not label.isalpha():
        return f"T / H target: chain label '{label}' must be alphabetic"
    return None


def parse_chain_map(text):
    """`--chain-map` text ("A:0,B:-") as [(source chain, label)]; the label "-" drops that chain."""
    pairs = []
    for item in text.split(","):
        if item.count(":") != 1:
            fail(f"bad --chain-map entry '{item}' (want source:label)")
        src, dst = (s.strip() for s in item.split(":"))
        if len(src) != 1 or len(dst) != 1:
            fail(f"bad --chain-map entry '{item}': chain ids are one character")
        pairs.append((src, dst))
    srcs = [s for s, _ in pairs]
    dsts = [d for _, d in pairs if d != "-"]
    if len(set(srcs)) != len(srcs) or len(set(dsts)) != len(dsts):
        fail(f"--chain-map repeats a source chain or a label: {text}")
    return pairs


def split_chains(atoms, path):
    """-> {chain: [atoms]} with chains contiguous in the file."""
    chains, order = {}, []
    for a in atoms:
        if not order or order[-1] != a["chain"]:
            if a["chain"] in chains:
                fail(f"{path}: chain {a['chain']} is not contiguous")
            order.append(a["chain"])
            chains[a["chain"]] = []
        chains[a["chain"]].append(a)
    return chains


def restore_from_raw(chains, roles, raw_path):
    """B-factors from the raw file and residue 1 P/OP1/OP2 rebuilt on each nucleic acid chain."""
    sys.path.insert(0, str(SCRIPTS))
    from rebuild_5p_phosphate import rebuild_phosphate

    raw = read_atoms(raw_path)
    exact = {(a["chain"], a["resi"], a["name"]): a for a in raw}
    per_res = defaultdict(list)
    for a in raw:
        per_res[(a["chain"], a["resi"])].append(a["b"])
    n_fallback = 0
    for ch, atoms in chains.items():
        for a in atoms:
            hit = exact.get((ch, a["resi"], a["name"]))
            if hit is not None:
                a["b"] = hit["b"]
                continue
            res = per_res.get((ch, a["resi"]))
            if not res:
                fail(f"{raw_path}: no raw atoms for chain {ch} residue {a['resi']}")
            a["b"] = sum(res) / len(res)
            n_fallback += 1
    all_atoms = [a for atoms in chains.values() for a in atoms]
    for ch, atoms in chains.items():
        if roles[ch] != "rna":
            continue
        r1 = atoms[0]["resi"]
        raw_frame = {n: exact.get((ch, r1, n)) for n in FRAME}
        raw_phos = {n: exact.get((ch, r1, n)) for n in PHOS}
        missing = [n for n, a in {**raw_frame, **raw_phos}.items() if a is None]
        if missing:
            fail(f"{raw_path}: chain {ch} residue {r1} lacks {missing}; cannot rebuild the 5'-phosphate")
        rel_frame = {a["name"]: (a["x"], a["y"], a["z"]) for a in atoms if a["resi"] == r1 and a["name"] in FRAME}
        if len(rel_frame) != 3:
            fail(f"chain {ch} residue {r1} lacks one of {FRAME} in the input")
        drop = {(ch, r1, n) for n in PHOS + ("OP3",)}
        skip = drop | {(ch, r1, "O5'"), (ch, r1, "C5'")}
        others = [a for a in all_atoms if (a["chain"], a["resi"], a["name"]) not in skip]
        new = rebuild_phosphate(
            {n: (a["x"], a["y"], a["z"]) for n, a in raw_frame.items()},
            {n: (a["x"], a["y"], a["z"]) for n, a in raw_phos.items()},
            rel_frame,
            [(a["x"], a["y"], a["z"]) for a in others],
            other_elements=[a["elem"] for a in others],
        )
        resn = atoms[0]["resn"]
        inject = [
            dict(
                rec="ATOM",
                name=n,
                resn=resn,
                chain=ch,
                resi=r1,
                x=float(new[n][0]),
                y=float(new[n][1]),
                z=float(new[n][2]),
                b=raw_phos[n]["b"],
                elem=raw_phos[n]["elem"],
            )
            for n in PHOS
        ]
        chains[ch] = inject + [a for a in atoms if (ch, a["resi"], a["name"]) not in drop]
    return n_fallback


def atom_line(serial, a, chain, record="ATOM"):
    """One fixed-width PDB ATOM / HETATM line (80 columns at most) for atom dict `a`."""
    name = a["name"]
    field = name.ljust(4) if len(name) >= 4 or len(a["elem"]) == 2 else " " + name.ljust(3)
    ln = (
        f"{record:<6s}{serial:>5d} {field} {a['resn']:>3s} {chain}{a['resi']:>4d}    "
        f"{a['x']:8.3f}{a['y']:8.3f}{a['z']:8.3f}{1.0:6.2f}{a['b']:6.2f}          {a['elem']:>2s}"
    )
    assert len(ln) <= 80, ln
    return ln


def ter_line(serial, a, chain):
    return f"TER   {serial:>5d}      {a['resn']:>3s} {chain}{a['resi']:>4d}"


def read_author():
    """The CASP AUTHOR code from $CASP_AUTHOR, else the first line of stdin; stops when it is empty."""
    author = os.environ.get("CASP_AUTHOR", "").strip()
    if not author and not sys.stdin.isatty():
        author = sys.stdin.readline().strip()
    if not author:
        fail("no AUTHOR code: set CASP_AUTHOR for this command (or pipe it on stdin); it is never an argument")
    if any(c.isspace() for c in author):
        fail("the AUTHOR code contains whitespace")
    return author


def build_model(path, raw_path, pairs, rule):
    """(chains, roles, n_fallback) of one model: its chains as atom lists keyed by source chain, kept and checked
    against the target-type rule per `pairs`, B-factors and the 5'-phosphate restored from `raw_path` when given.
    """
    chains = split_chains(read_atoms(path), path)
    mapped = {s for s, _ in pairs}
    if set(chains) != mapped:
        fail(
            f"{path}: chains {sorted(chains)} but --chain-map lists {sorted(mapped)}; map every chain "
            f"(use X:- to drop one)"
        )
    roles = {ch: chain_role(a["resn"] for a in atoms) for ch, atoms in chains.items()}
    problems = [p for s, d in pairs if d != "-" for p in [check_label(rule, roles[s], d)] if p]
    if problems:
        fail("chain map breaks the target-type rule:\n  " + "\n  ".join(problems))
    chains = {s: chains[s] for s, d in pairs if d != "-"}
    roles = {s: roles[s] for s in chains}
    n_fallback = restore_from_raw(chains, roles, raw_path) if raw_path else 0
    for ch, atoms in chains.items():
        if roles[ch] == "rna":
            r1 = atoms[0]["resi"]
            have = [a["name"] for a in atoms if a["resi"] == r1]
            if not set(PHOS) <= set(have):
                fail(
                    f"{path}: chain {ch} residue {r1} lacks {sorted(set(PHOS) - set(have))} "
                    f"(pass --raw to rebuild the 5'-phosphate)"
                )
    if len({a["b"] for atoms in chains.values() for a in atoms}) <= 1:
        fail(f"{path}: uniform B-factors (pass --raw to restore pLDDT)")
    return chains, roles, n_fallback


def layout(chains, labels):
    h = hashlib.md5()
    for ch, atoms in chains.items():
        for a in atoms:
            h.update(f"{labels[ch]}|{a['resi']}|{a['resn']}|{a['name']}\n".encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="CASP target id; its first letter sets the chain rule")
    ap.add_argument("--inputs", nargs="+", required=True, type=Path, help="1-5 model PDBs in rank order")
    ap.add_argument("--raw", nargs="+", type=Path, help="the raw (unrelaxed) PDB of each rank, same order")
    ap.add_argument("--chain-map", required=True, help="source:label pairs in output order, e.g. B:A,A:0")
    ap.add_argument("--method-file", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    rule = RULES.get(args.target[:1].upper())
    if rule is None:
        fail(f"unknown target type '{args.target[:1]}' (known: {', '.join(RULES)})")
    if not 1 <= len(args.inputs) <= 5:
        fail(f"{len(args.inputs)} inputs; CASP takes 1 to 5 models")
    if args.raw and len(args.raw) != len(args.inputs):
        fail(f"{len(args.raw)} --raw files for {len(args.inputs)} inputs")
    method = [ln.rstrip() for ln in args.method_file.read_text().splitlines() if ln.strip()]
    if not method:
        fail(f"{args.method_file} is empty; CASP needs at least one METHOD line")
    pairs = parse_chain_map(args.chain_map)
    labels = dict(pairs)
    author = read_author()

    out = ["PFRMAT TS", f"TARGET {args.target}", f"AUTHOR {author}"]
    for ln in method:
        out += [f"METHOD {chunk}" for chunk in textwrap.wrap(ln, width=METHOD_WRAP)]
    fingerprints, total_fallback = [], 0
    for k, path in enumerate(args.inputs, 1):
        chains, roles, n_fallback = build_model(path, args.raw[k - 1] if args.raw else None, pairs, rule)
        total_fallback += n_fallback
        fingerprints.append(layout(chains, labels))
        out += [f"MODEL {k}", "PARENT N/A"]
        serial = 0
        for ch, atoms in chains.items():
            for a in atoms:
                serial += 1
                out.append(atom_line(serial, a, labels[ch]))
            serial += 1
            out.append(ter_line(serial, atoms[-1], labels[ch]))
        out.append("ENDMDL")
        print(
            f"[ok] model {k}: {serial - len(chains)} atoms, chains "
            + ", ".join(f"{ch}->{labels[ch]} ({roles[ch]})" for ch in chains),
            file=sys.stderr,
        )
    if len(set(fingerprints)) != 1:
        fail(
            "atom layout differs between models:\n  "
            + "\n  ".join(f"{p}: {f[:12]}" for p, f in zip(args.inputs, fingerprints))
        )
    out.append("END")
    too_long = [ln for ln in out if len(ln) > 80]
    if too_long:
        fail(f"{len(too_long)} records exceed 80 columns, e.g. {too_long[0][:40]}...")
    args.output.write_text("\n".join(out) + "\n")
    if args.raw:
        print(
            f"[ok] B-factors from --raw; {total_fallback} atoms took the residue mean; "
            f"5'-phosphate rebuilt on every nucleic acid chain",
            file=sys.stderr,
        )
    print(f"[ok] wrote {args.output} ({len(args.inputs)} models, rule {rule})", file=sys.stderr)


if __name__ == "__main__":
    main()
