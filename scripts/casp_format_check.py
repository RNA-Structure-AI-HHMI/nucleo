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

"""CASP TS submission pre-flight format validator; run it on every file before upload.

Catches the formatting errors that have bounced submissions (numeric protein chain ids on an M target ->
"all chain_id's have to be alphabetic"; a mislabelled RNA chain -> "not found in the template"). Validates a
submission against the organizer-provided template PDB and the CASP17 format rules
(https://predictioncenter.org/casp17/index.cgi?page=format).

Target-type-aware chain naming:
  R (RNA-only)      : every chain NUMERIC  0,1,2,...
  M / A (protein-RNA): protein chains ALPHABETIC A,B,...  AND  RNA strands NUMERIC 0,1,...
  T / H (protein)   : every chain ALPHABETIC A,B,...

Atom set: every prediction atom must exist in the template for its (chain-role, resnum, atomname); the standard
5'-terminal phosphate oxygen OP3 (RNA res 1) and C-terminal OXT (protein) are allowed even though the bare template
skeleton omits them (an accepted submission carried them). Pass --accepted <known_good.pdb> to instead diff the
atom set of model 1 exactly against a submission known to be accepted.

Ligands (holo files): a chain made only of HETATM records is a ligand chain. On R, M and A targets it must be
NUMERIC, its resname must be the CASP ligand id (l01, l02, ..., not the CCD code) and its atom names must be unique
and prime-free. Ligand atoms are not in the template, so they skip the atom-set checks, including --accepted. A
chain mixing ATOM and HETATM records fails: polymer residues are ATOM, ligands go on their own chain.

Usage:
  python scripts/casp_format_check.py <submission.pdb> --template <template.pdb> [--accepted <good.pdb>]
Exit 0 = PASS, 1 = FAIL (with a numbered list of problems).
"""

from __future__ import annotations
import argparse, sys, re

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
RNA1 = {"A", "C", "G", "U"}
TERMINAL_OK = {"OP3", "OXT"}  # standard terminal atoms allowed beyond the skeleton
LIGAND_ID = re.compile(r"l\d\d")  # CASP ligand id used as the ligand resname


def parse(path):
    """Return (header_lines, models) where models[i] = list of ATOM dicts; plus TER/HETATM info."""
    header = []
    models = []
    cur = None
    n_ter = 0
    n_hetatm = 0
    n_endmdl = 0
    has_end = False
    n_parent = 0
    for ln in open(path):
        rec = ln[:6].strip()
        if rec in ("PFRMAT", "TARGET", "AUTHOR", "METHOD", "REMARK", "QMODE", "STOICH", "SCORE"):
            header.append(ln.rstrip("\n"))
        elif rec == "PARENT":
            n_parent += 1
        elif rec == "MODEL":
            cur = []
            models.append(cur)
        elif rec in ("ATOM", "HETATM"):
            if rec == "HETATM":
                n_hetatm += 1
            if cur is None:
                cur = []
                models.append(cur)
            d = dict(
                serial=ln[6:11],
                name=ln[12:16].strip(),
                resn=ln[17:20].strip(),
                chain=ln[21],
                resi=ln[22:26].strip(),
                elem=ln[76:78].strip(),
                b=ln[60:66].strip(),
                length=len(ln.rstrip("\n")),
                het=(rec == "HETATM"),
            )
            cur.append(d)
        elif rec == "TER":
            n_ter += 1
        elif rec == "ENDMDL":
            n_endmdl += 1
        elif rec == "END":
            has_end = True
    return dict(
        header=header,
        models=models,
        n_ter=n_ter,
        n_hetatm=n_hetatm,
        n_endmdl=n_endmdl,
        has_end=has_end,
        n_parent=n_parent,
    )


def classify_chain(atoms_of_chain):
    resn = {a["resn"] for a in atoms_of_chain}
    if resn & AA3:
        return "protein"
    if resn <= (RNA1 | {"N"}):
        return "rna"
    return "rna" if all(len(r) <= 2 for r in resn) else "protein"


def template_spec(path):
    """role 'protein'/'rna' -> set of (resi:int, atomname); keyed by chain TYPE."""
    spec = {"protein": set(), "rna": set()}
    chains = {}
    for ln in open(path):
        if not ln.startswith("ATOM"):
            continue
        chains.setdefault(ln[21], []).append(dict(resn=ln[17:20].strip(), resi=int(ln[22:26]), name=ln[12:16].strip()))
    for ch, atoms in chains.items():
        role = classify_chain(atoms)
        for a in atoms:
            spec[role].add((a["resi"], a["name"]))
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--template", required=True)
    ap.add_argument("--accepted", default=None, help="known-accepted submission for exact atom-set diff")
    a = ap.parse_args()
    P = parse(a.submission)
    problems = []
    notes = []

    # ---- header ----
    tgt = next((l.split()[1] for l in P["header"] if l.startswith("TARGET")), None)
    if not P["header"] or not P["header"][0].startswith("PFRMAT TS"):
        problems.append("first record must be 'PFRMAT TS'")
    if not tgt:
        problems.append("missing TARGET record")
    auth = next((l for l in P["header"] if l.startswith("AUTHOR")), None)
    if not auth:
        problems.append("missing AUTHOR record")
    elif not re.search(r"\b\d{4}-\d{4}-\d{4}\b", auth):
        notes.append("AUTHOR is not a 12-digit registration code (ok only for named servers)")
    if not any(l.startswith("METHOD") for l in P["header"]):
        problems.append("missing METHOD record")
    if not P["has_end"]:
        problems.append("missing END record")
    if P["n_parent"] < len(P["models"]):
        problems.append(f"PARENT records ({P['n_parent']}) < models ({len(P['models'])}); each model needs PARENT")
    if not P["models"]:
        problems.append("no MODEL/ATOM records found")
    if len(P["models"]) > 6:
        problems.append(f"{len(P['models'])} models (CASP accepts <=5, +1 MSA model 6)")

    ttype = (tgt or "X")[0].upper()
    rule = {"R": "rna-only", "M": "protein-rna", "A": "protein-rna", "T": "protein", "H": "protein"}.get(
        ttype, "unknown"
    )
    notes.append(f"target {tgt} -> type '{ttype}' -> chain rule = {rule}")

    tmpl = template_spec(a.template)
    acc_atoms = None
    if a.accepted:
        acc_atoms = set()
        for m in parse(a.accepted)["models"][:1]:
            for at in m:
                if at["het"]:
                    continue
                acc_atoms.add((at["chain"], int(at["resi"]), at["name"]))

    # ---- per-model checks ----
    for mi, model in enumerate(P["models"], 1):
        if not model:
            continue
        chains = {}
        ligands = {}
        for at in model:
            chains.setdefault(at["chain"], []).append(at)
        for ch in list(chains):
            n_het = sum(at["het"] for at in chains[ch])
            if n_het == len(chains[ch]):
                ligands[ch] = chains.pop(ch)
            elif n_het:
                problems.append(
                    f"model {mi}: chain '{ch}' mixes ATOM and HETATM records "
                    f"(polymer residues are ATOM; a ligand goes on its own HETATM chain)"
                )
        for ch, ats in ligands.items():
            if rule != "protein" and not ch.isdigit():
                problems.append(f"model {mi}: ligand chain '{ch}' must be NUMERIC (0,1,..)")
            for resn in sorted({at["resn"] for at in ats if not LIGAND_ID.fullmatch(at["resn"])}):
                problems.append(
                    f"model {mi}: ligand chain '{ch}' resname '{resn}' is not a CASP ligand id "
                    f"(l01, l02, ..; not the CCD code)"
                )
            primed = sorted({at["name"] for at in ats if "'" in at["name"] or "*" in at["name"]})
            if primed:
                problems.append(f"model {mi}: ligand chain '{ch}' has primed atom names e.g. {primed[:4]}")
            keys = [(at["resi"], at["name"]) for at in ats]
            if len(set(keys)) != len(keys):
                problems.append(f"model {mi}: ligand chain '{ch}' has duplicate atom names within a residue")
        # chain naming by target type (ligand chains under the protein rule on T / H targets)
        for ch, ats in list(chains.items()) + (list(ligands.items()) if rule == "protein" else []):
            role = classify_chain(ats)
            if rule == "rna-only" and not ch.isdigit():
                problems.append(f"model {mi}: RNA-only target but chain '{ch}' is not numeric")
            if rule == "protein-rna":
                if role == "protein" and not ch.isalpha():
                    problems.append(f"model {mi}: protein chain '{ch}' must be ALPHABETIC (A,B,..) for an M/A target")
                if role == "rna" and not ch.isdigit():
                    problems.append(f"model {mi}: RNA chain '{ch}' must be NUMERIC (0,1,..)")
            if rule == "protein" and not ch.isalpha():
                problems.append(f"model {mi}: protein target but chain '{ch}' is not alphabetic")
        # atom-set vs template (or accepted)
        if acc_atoms is not None and mi == 1:
            sub = {(at["chain"], int(at["resi"]), at["name"]) for at in model if not at["het"]}
            ex = sub - acc_atoms
            mi_ = acc_atoms - sub
            if ex:
                problems.append(f"model 1: {len(ex)} atoms NOT in the accepted submission e.g. {sorted(ex)[:4]}")
            if mi_:
                problems.append(f"model 1: {len(mi_)} accepted-submission atoms MISSING e.g. {sorted(mi_)[:4]}")
        else:
            extra = []
            present = {"protein": set(), "rna": set()}
            for ch, ats in chains.items():
                role = classify_chain(ats)
                for at in ats:
                    key = (int(at["resi"]), at["name"])
                    present[role].add(key)
                    if key not in tmpl[role] and at["name"] not in TERMINAL_OK:
                        extra.append((ch, at["resi"], at["name"]))
            if extra:
                problems.append(
                    f"model {mi}: {len(extra)} atoms not in template (and not std terminal) e.g. {extra[:4]}"
                )
            for role in ("protein", "rna"):
                if present[role]:
                    miss = tmpl[role] - present[role]
                    # The 5'-phosphate P/OP1/OP2 of RNA res 1 is in the template; the CASP verifier
                    # rejects a model without it (OpenMM strips it). Only OP3 is optional.
                    if miss:
                        problems.append(
                            f"model {mi}: {len(miss)} template {role} atoms MISSING e.g. {sorted(miss)[:4]}"
                        )
        # element column
        blank_elem = sum(1 for at in model if not at["elem"])
        if blank_elem:
            problems.append(f"model {mi}: {blank_elem} atoms with BLANK element column (cols 77-78)")
        # B-factor variation (CASP rejects uniform B)
        if len({at["b"] for at in model}) <= 1:
            problems.append(f"model {mi}: all B-factors identical — CASP rejects uniform B; put pLDDT (0-100)")
        # record length
        toolong = sum(1 for at in model if at["length"] > 80)
        if toolong:
            problems.append(f"model {mi}: {toolong} ATOM records exceed 80 columns")

    # TER per chain per model (rough): expect >= n_distinct_chains * n_models
    exp_ter = sum(len({at["chain"] for at in m}) for m in P["models"] if m)
    if P["n_ter"] < exp_ter:
        problems.append(f"only {P['n_ter']} TER records; expected >= {exp_ter} (one per chain per model)")

    # ---- report ----
    print(f"== CASP format check: {a.submission}")
    for n in notes:
        print(f"   note: {n}")
    print(f"   models={len(P['models'])} TER={P['n_ter']} HETATM={P['n_hetatm']} END={P['has_end']}")
    if problems:
        print(f"\n   FAIL — {len(problems)} problem(s):")
        for i, p in enumerate(problems, 1):
            print(f"   {i:2d}. {p}")
        return 1
    print("\n   PASS — compliant with template + CASP17 TS format rules.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
