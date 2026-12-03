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

"""Restore B-factors (pLDDT) onto a refined PDB from an original prediction PDB.

Use case: OpenMM relaxation resets B_iso to 0/1. To preserve the per-atom pLDDT
signal in CASP submissions, copy B-factor from the original prediction keyed on
(chain, resnum, atom_name). Unlike `restore_pdb_atoms_and_bfactors.py`, this does
NOT re-inject missing atoms (e.g. the 5'-PO3 stripped by PDBFixer is left
stripped). A 5'-OH terminus is acceptable outside CASP; a CASP file needs the
5'-phosphate (rebuild it with rebuild_5p_phosphate.py, or use
restore_pdb_atoms_and_bfactors.py).

Atoms in the refined PDB without an exact (chain, resnum, atom_name) match in
the original keep their B-factor unchanged (logged).

Usage:
    python restore_bfactors_only.py \
        --refined <openmm.pdb> --original <orig.pdb> --out <fixed.pdb>
"""

from __future__ import annotations
import argparse, sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refined", type=Path, required=True)
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    orig_b: dict[tuple[str, int, str], str] = {}
    for ln in args.original.read_text().splitlines():
        if ln.startswith("ATOM"):
            key = (ln[21], int(ln[22:26]), ln[12:16].strip())
            orig_b[key] = ln[60:66]

    out_lines = []
    n_patched = 0
    n_unmatched = 0
    for ln in args.refined.read_text().splitlines():
        if ln.startswith("ATOM"):
            key = (ln[21], int(ln[22:26]), ln[12:16].strip())
            if key in orig_b:
                ln = ln[:60] + orig_b[key] + ln[66:]
                n_patched += 1
            else:
                n_unmatched += 1
        out_lines.append(ln)

    args.out.write_text("\n".join(out_lines) + "\n")
    print(
        f"[OK] {args.out.name}: B-factors patched on {n_patched} atoms ({n_unmatched} unmatched left unchanged)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
