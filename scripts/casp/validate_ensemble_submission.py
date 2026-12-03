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

"""validate_ensemble_submission: check a CASP ensemble (A / E target) submission before upload (PLAYBOOK CASP-03).

Ensemble targets go through their own gateway: one TS file per model named `<target>TS<group>_<n>` (n = 1..K, one
group), a `confidence.txt` with one `<model name> <score>` line per model (score in [0, 1]), and a tarball
`<target>TS<group>.tgz` of the directory `./<target>/`. The model count range is on the target page (10 to 100 for
the RNA ensemble target of CASP17; `--min-models` / `--max-models`).

Per file: PFRMAT TS on line 1, TARGET, AUTHOR, MODEL n (= the file number), PARENT, TER, END; ATOM records only (a
ligand in an ensemble file is untested); chain labels by the target-type rule of scripts/casp_format_check.py
(nucleic acid numeric, protein alphabetic); residue 1 of every nucleic acid chain starts with P/OP1/OP2 (the gateway
matches atoms in file order, so the phosphate atoms must be there); element column filled, <= 80 columns, B-factors
neither mostly zero nor uniform. With `--template` (the official target PDB) every file must match it atom for
atom, in order, on chain, residue number, resname and atom name, the check the gateway itself runs.

Usage (stdlib only):
  python scripts/casp/validate_ensemble_submission.py <dir>/<target> --target A0000 \
      [--template official.pdb] [--tarball <dir>/A0000TS000.tgz] [--min-models 10 --max-models 100]
Exit 0 = valid, 1 = invalid (every problem listed).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from casp_build import chain_role  # noqa: E402


def atom_keys(lines):
    return [(ln[21], int(ln[22:26]), ln[17:20].strip(), ln[12:16].strip()) for ln in lines if ln.startswith("ATOM")]


def check_model(path, target, expect_n, template):
    """The problems found in one model file of an ensemble submission (header records, model number, chain
    labels, columns, B-factors, and the in-order atom match with `template` when given); [] when it passes.
    """
    errs = []
    lines = Path(path).read_text().splitlines()
    head = [ln for ln in lines if not ln.startswith(("ATOM", "HETATM"))]
    txt = "\n".join(head)
    if not lines or lines[0].strip() != "PFRMAT TS":
        errs.append("line 1 is not PFRMAT TS")
    if not re.search(rf"^TARGET\s+{re.escape(target)}\s*$", txt, re.M):
        errs.append(f"no TARGET {target}")
    if not re.search(r"^AUTHOR\s+\S", txt, re.M):
        errs.append("no AUTHOR")
    m = re.search(r"^MODEL\s+(\d+)", txt, re.M)
    if not m:
        errs.append("no MODEL")
    elif int(m.group(1)) != expect_n:
        errs.append(f"MODEL {m.group(1)} in file number {expect_n}")
    for rec in ("PARENT", "TER", "END"):
        if not re.search(rf"^{rec}\b", txt, re.M):
            errs.append(f"no {rec}")
    if any(ln.startswith("HETATM") for ln in lines):
        errs.append("HETATM present (a ligand in an ensemble file is untested)")
    atoms = [ln for ln in lines if ln.startswith("ATOM")]
    if not atoms:
        return errs + ["no ATOM records"]
    chains = {}
    for ln in atoms:
        chains.setdefault(ln[21], []).append(ln)
    for ch, recs in chains.items():
        role = chain_role(ln[17:20].strip() for ln in recs)
        if role == "rna" and not ch.isdigit():
            errs.append(f"nucleic acid chain '{ch}' must be numeric")
        if role == "protein" and not ch.isalpha():
            errs.append(f"protein chain '{ch}' must be alphabetic")
        if role == "rna":
            r1 = int(recs[0][22:26])
            res1 = [ln[12:16].strip() for ln in recs if int(ln[22:26]) == r1]
            if res1[:3] != ["P", "OP1", "OP2"]:
                missing = [n for n in ("P", "OP1", "OP2") if n not in res1]
                errs.append(
                    f"chain {ch} residue {r1} must start with P/OP1/OP2, got {res1[:3]}"
                    + (f" (missing {'/'.join(missing)})" if missing else " (another atom comes first)")
                )
    if any(not ln[76:78].strip() for ln in atoms):
        errs.append("blank element column")
    if any(len(ln) > 80 for ln in lines):
        errs.append("records over 80 columns")
    bvals = [ln[60:66].strip() for ln in atoms]
    if sum(1 for b in bvals if not b or float(b) == 0.0) > 0.5 * len(atoms) or len(set(bvals)) <= 1:
        errs.append("B-factors mostly zero or uniform (pLDDT not restored)")
    if template is not None:
        keys = atom_keys(lines)
        if len(keys) != len(template):
            errs.append(f"{len(keys)} atoms, template {len(template)}")
        for i, (t, k) in enumerate(zip(template, keys), 1):
            if t != k:
                errs.append(f"atom {i}: {k} != template {t}")
                break
    return errs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sub_dir", help="the ./<target>/ directory with the model files and confidence.txt")
    ap.add_argument("--target", required=True)
    ap.add_argument("--template", type=Path, help="official target PDB for the in-order atom match")
    ap.add_argument("--tarball", type=Path)
    ap.add_argument("--min-models", type=int, default=10)
    ap.add_argument("--max-models", type=int, default=100)
    args = ap.parse_args()

    problems = []
    if Path(args.sub_dir).name != args.target:
        problems.append(f"directory is {Path(args.sub_dir).name}, the gateway wants ./{args.target}/")
    pat = re.compile(rf"^{re.escape(args.target)}TS(\d+)_(\d+)$")
    files = sorted(os.listdir(args.sub_dir))
    models = sorted((f for f in files if pat.match(f)), key=lambda f: int(pat.match(f).group(2)))
    stray = [f for f in files if f != "confidence.txt" and not pat.match(f)]
    if stray:
        problems.append(f"files that are neither models nor confidence.txt: {stray[:5]}")
    if not args.min_models <= len(models) <= args.max_models:
        problems.append(f"{len(models)} models, want {args.min_models} to {args.max_models}")
    groups = {pat.match(f).group(1) for f in models}
    if len(groups) > 1:
        problems.append(f"mixed group numbers {sorted(groups)}")
    nums = [int(pat.match(f).group(2)) for f in models]
    if nums != list(range(1, len(models) + 1)):
        problems.append(f"model numbers are not 1..{len(models)}")

    template = atom_keys(args.template.read_text().splitlines()) if args.template else None
    for i, f in enumerate(models, 1):
        for e in check_model(os.path.join(args.sub_dir, f), args.target, i, template):
            problems.append(f"{f}: {e}")

    cpath = os.path.join(args.sub_dir, "confidence.txt")
    if not os.path.exists(cpath):
        problems.append("confidence.txt missing")
    else:
        conf = {}
        for ln in open(cpath):
            parts = ln.split()
            if not parts:
                continue
            if len(parts) != 2:
                problems.append(f"confidence.txt: bad line {ln.strip()!r}")
                continue
            try:
                v = float(parts[1])
            except ValueError:
                problems.append(f"confidence.txt: non-numeric score {ln.strip()!r}")
                continue
            if not 0.0 <= v <= 1.0:
                problems.append(f"confidence.txt: score outside [0, 1] {ln.strip()!r}")
            if parts[0] in conf:
                problems.append(f"confidence.txt: {parts[0]} listed twice")
            conf[parts[0]] = v
        if set(conf) != set(models):
            problems.append(
                f"confidence.txt names != model files (missing {sorted(set(models) - set(conf))[:5]}, "
                f"extra {sorted(set(conf) - set(models))[:5]})"
            )

    if args.tarball:
        if len(groups) == 1 and not args.tarball.name.startswith(f"{args.target}TS{next(iter(groups))}"):
            problems.append(f"tarball name {args.tarball.name} does not start with {args.target}TS<group>")
        with tarfile.open(args.tarball) as tf:
            have = {n[2:] if n.startswith("./") else n for n in tf.getnames() if not n.endswith("/")}
        want = {f"{args.target}/{f}" for f in models} | {f"{args.target}/confidence.txt"}
        if not want <= have:
            problems.append(f"tarball lacks {sorted(want - have)[:5]}")

    print(f"== {len(models)} model files in {args.sub_dir}")
    if problems:
        print(f"INVALID: {len(problems)} problem(s)")
        for i, p in enumerate(problems, 1):
            print(f"  {i:2d}. {p}")
        sys.exit(1)
    print("VALID")


if __name__ == "__main__":
    main()
