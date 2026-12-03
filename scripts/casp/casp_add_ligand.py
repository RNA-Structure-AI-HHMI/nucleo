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

"""casp_add_ligand: add a predicted ligand to the models of a CASP TS file built by casp_build.py (PLAYBOOK CASP-05).

Per model, the ligand residue (`--ligand-code`, the resname in the prediction, e.g. the CCD code) is read from that
model's `--sources` file and written as HETATM records after the last polymer TER and before ENDMDL, followed by its
own TER: chain `--chain` (default: the next free numeric label), residue number 1, resname = the CASP ligand id
(`--ligand-id`, from the target page, e.g. l01), prime-free atom names made of element plus a per-element counter
(C1, C2, O1, P1, ...) in source atom order, element column filled.

B-factors are the raw per-atom pLDDT: each source atom takes the B-factor of the atom with the same original name in
the matching `--raw` file (default: the source itself, for an unrelaxed source). The source and raw ligands must have
the same unique atom names, else nothing is written; when a holo relax rewrote the ligand, give its output as the
source and the raw prediction as `--raw`. Write `none` for a model that ships without the ligand (an apo model).

Usage (stdlib only):
  python scripts/casp/casp_add_ligand.py --ts R0000TS000.pdb --ligand-code TOY --ligand-id l01 \
      --sources holo/rank_0{1..5}.pdb --raw raw/rank_0{1..5}.pdb --out R0000TS000_holo.pdb
Check the holo file itself with scripts/casp_format_check.py: a chain of HETATM records only is a ligand chain (on R,
M and A targets numeric, resname the CASP ligand id, unique prime-free atom names; see its "Ligands" rule), and its
atoms skip the template atom-set checks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from casp_build import atom_line, fail, read_atoms  # noqa: E402


def ligand_atoms(path, code):
    """The atom dicts of the one copy of residue `code` in `path`; [] when absent. Stops on a second copy or a
    repeated atom name.
    """
    atoms = [a for a in read_atoms(path, records=("ATOM", "HETATM")) if a["resn"] == code]
    if not atoms:
        return []
    copies = {(a["chain"], a["resi"]) for a in atoms}
    if len(copies) != 1:
        fail(f"{path}: {len(copies)} copies of {code} {sorted(copies)}; this tool adds one copy")
    names = [a["name"] for a in atoms]
    if len(set(names)) != len(names):
        fail(f"{path}: duplicate {code} atom names")
    return atoms


def generic_names(atoms):
    """Prime-free atom names, element plus a per-element counter (C1, C2, O1, ...), in input order."""
    names, count = [], {}
    for a in atoms:
        count[a["elem"]] = count.get(a["elem"], 0) + 1
        name = f"{a['elem']}{count[a['elem']]}"
        if len(name) > 4:
            fail(f"generated atom name {name} exceeds 4 characters")
        names.append(name)
    return names


def ligand_records(src, raw, code, lig_id, chain, serial):
    """The HETATM lines (and the closing TER) of one model's ligand, with B-factors from the raw file."""
    atoms = ligand_atoms(src, code)
    if not atoms:
        fail(f"{src}: no {code} atoms (write none for an apo model)")
    raw_b = {a["name"]: a["b"] for a in ligand_atoms(raw, code)}
    src_names = [a["name"] for a in atoms]
    if set(src_names) != set(raw_b):
        fail(
            f"{code} atom names differ between {src} and {raw}: only in source "
            f"{sorted(set(src_names) - set(raw_b))}, only in raw {sorted(set(raw_b) - set(src_names))}"
        )
    lines = []
    for a, new in zip(atoms, generic_names(atoms)):
        assert "'" not in new and '"' not in new
        rec = dict(a, name=new, resn=lig_id, resi=1, b=raw_b[a["name"]])
        lines.append(atom_line(serial, rec, chain, record="HETATM"))
        serial += 1
    lines.append(f"TER   {serial:>5d}      {lig_id:>3s} {chain}{1:>4d}")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ts", required=True, type=Path, help="TS file from casp_build.py (no HETATM yet)")
    ap.add_argument("--ligand-code", required=True, help="ligand resname in the source files (e.g. the CCD code)")
    ap.add_argument("--ligand-id", required=True, help="CASP ligand id from the target page, e.g. l01")
    ap.add_argument("--sources", nargs="+", required=True, help="ligand source per MODEL in order, or none")
    ap.add_argument("--raw", nargs="+", help="raw prediction per MODEL for the pLDDT (default: --sources)")
    ap.add_argument("--chain", help="ligand chain label (default: next free numeric label)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    if len(args.ligand_id) > 3:
        fail(f"--ligand-id '{args.ligand_id}' does not fit the 3-character resname field")
    raws = args.raw or args.sources
    if len(raws) != len(args.sources):
        fail(f"{len(raws)} --raw entries for {len(args.sources)} --sources")
    lines = args.ts.read_text().splitlines()
    if any(ln.startswith("HETATM") for ln in lines):
        fail(f"{args.ts} already has HETATM records")
    n_models = sum(ln.startswith("MODEL") for ln in lines)
    if n_models != len(args.sources):
        fail(f"{args.ts} has {n_models} models but {len(args.sources)} --sources were given")
    labels = {ln[21] for ln in lines if ln.startswith("ATOM")}
    chain = args.chain
    if chain is None:
        digits = [int(c) for c in labels if c.isdigit()]
        if not digits:
            fail("no numeric chain labels in the TS file; pass --chain")
        chain = str(max(digits) + 1)
        if len(chain) != 1:
            fail("no free single-digit chain label; pass --chain")
    if len(chain) != 1 or chain in labels:
        fail(f"ligand chain '{chain}' is not a free one-character label")

    out, model, last_serial, counts = [], -1, 0, []
    for ln in lines:
        if ln.startswith("MODEL"):
            model += 1
            last_serial = 0
        elif ln.startswith(("ATOM", "TER")) and ln[6:11].strip():
            last_serial = max(last_serial, int(ln[6:11]))
        elif ln.startswith("ENDMDL"):
            src = args.sources[model]
            if src.lower() == "none":
                counts.append(0)
            else:
                recs = ligand_records(src, raws[model], args.ligand_code, args.ligand_id, chain, last_serial + 1)
                out.extend(recs)
                counts.append(len(recs) - 1)
        out.append(ln)
    args.out.write_text("\n".join(out) + "\n")
    print(
        f"[ok] wrote {args.out}: ligand {args.ligand_code} -> {args.ligand_id} chain {chain}; atoms per model "
        + " ".join(str(c) for c in counts),
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
