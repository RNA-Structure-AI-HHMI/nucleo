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

"""Restore missing atoms (e.g. 5'-phosphate stripped by OpenMM) and B-factors
from an original prediction PDB onto a refined PDB.

Use case: OpenMM strips P/OP1/OP2/OP3 from each chain's first residue and
sets B_iso=1. To produce a CASP-ready file with pLDDT-as-B-factor, we keep the
original record order, take refined coordinates where the refined file has the
atom, re-inject missing atoms (ATOM and HETATM, e.g. a ligand the relax left
out) with original coordinates, and restore B-factors keyed on (chain, resnum,
icode, atom_name). Atoms only the refined file has are kept, placed after their
residue with the residue's mean original B-factor. TER, MODEL, ENDMDL, END and
CONECT (serials remapped) of the original pass through. Record counts are
checked before the file is written. --drop-5p leaves out each chain's residue-1 P / OP1 / OP2 / OP3 that the
refined file lacks (the clean 5'-OH OpenMM leaves); outside CASP, whose format needs the phosphate, this is the
default in the Agentic Folding (the raw phosphate does not fit the relaxed sugar).

Usage:
    python restore_pdb_atoms_and_bfactors.py \
        --refined <openmm.pdb> --original <orig.pdb> --out <fixed.pdb> [--drop-5p]
"""

from __future__ import annotations
import argparse, sys
from collections import Counter
from pathlib import Path

COORD = ("ATOM", "HETATM")
PASS = ("TER", "MODEL", "ENDMDL")


def rec(ln: str) -> str:
    return ln[:6].strip()


def res_key(ln: str):
    return (ln[21], int(ln[22:26]), ln[26])


def atom_key(ln: str):
    return res_key(ln) + (ln[12:16].strip(),)


def bfac(ln: str) -> float:
    try:
        return float(ln[60:66])
    except ValueError:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refined", type=Path, required=True)
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--drop-5p", action="store_true", help="do not re-inject residue 1's 5'-phosphate")
    args = ap.parse_args()

    orig = args.original.read_text().splitlines()
    ref_atoms = [ln for ln in args.refined.read_text().splitlines() if rec(ln) in COORD]
    orig_atoms = [ln for ln in orig if rec(ln) in COORD]
    refined_map = {atom_key(ln): ln for ln in ref_atoms}
    orig_keys = {atom_key(ln) for ln in orig_atoms}

    # refined-only atoms, grouped by residue; B = that residue's mean original B-factor
    res_b, extra = {}, {}
    for ln in orig_atoms:
        res_b.setdefault(res_key(ln), []).append(bfac(ln))
    for ln in ref_atoms:
        if atom_key(ln) not in orig_keys:
            extra.setdefault(res_key(ln), []).append(ln)
    last_of_res = {res_key(ln): i for i, ln in enumerate(orig) if rec(ln) in COORD}
    first_res = {}
    for ln in orig_atoms:
        if rec(ln) == "ATOM":
            first_res.setdefault(ln[21], res_key(ln))

    def with_b(ln, b):
        return ln[:60] + f"{b:6.2f}" + ln[66:]

    # (kind, line, original serial or None); serials and CONECT are rewritten afterwards
    out, n_reused, n_restored, n_extra, n_dropped = [], 0, 0, 0, 0
    for i, ln in enumerate(orig):
        r = rec(ln)
        if r in COORD:
            k = atom_key(ln)
            if k in refined_map:
                # refined coords (cols 31-54) and element, original record name and B-factor (cols 61-66)
                rl = refined_map[k]
                out.append(("atom", ln[:6] + rl[6:60] + ln[60:66] + rl[66:], int(ln[6:11])))
                n_reused += 1
            elif (
                args.drop_5p
                and r == "ATOM"
                and res_key(ln) == first_res[ln[21]]
                and k[-1] in ("P", "OP1", "OP2", "OP3")
            ):
                n_dropped += 1
            else:
                out.append(("atom", ln, int(ln[6:11])))
                n_restored += 1
            rk = res_key(ln)
            if last_of_res[rk] == i:
                b = sum(res_b[rk]) / len(res_b[rk])
                for el in extra.pop(rk, []):
                    out.append(("atom", with_b(el, b), None))
                    n_extra += 1
        elif r in PASS:
            out.append((r, ln, None))
        elif r == "CONECT":
            out.append(("conect", ln, None))
        elif r != "END":
            out.append(("other", ln, None))
    # refined-only atoms of residues the original lacks: after the last atom, refined B kept
    tail = [el for lines in extra.values() for el in lines]
    if tail:
        print(
            f"[warn] {len(tail)} refined-only atoms in residues absent from the original; "
            "their B-factors are the refined file's",
            file=sys.stderr,
        )
        last = max(j for j, (kind, _, _) in enumerate(out) if kind == "atom")
        out[last + 1 : last + 1] = [("atom", el, None) for el in tail]
        n_extra += len(tail)

    # renumber serials (TER takes the next serial) and remap CONECT
    lines, remap, serial = [], {}, 0
    for kind, ln, old in out:
        if kind == "atom":
            serial += 1
            if old is not None:
                remap[old] = serial
            lines.append(ln[:6] + f"{serial:>5d}" + ln[11:])
        elif kind == "TER":
            serial += 1
            lines.append(f"TER   {serial:>5d}" + ln[11:] if len(ln) > 11 else f"TER   {serial:>5d}")
        elif kind == "conect":
            ids = [int(ln[c : c + 5]) for c in range(6, 31, 5) if ln[c : c + 5].strip()]
            lines.append("CONECT" + "".join(f"{remap[s]:>5d}" for s in ids))
        else:
            lines.append(ln)
    lines.append("END")

    # record-count checks: every original record and every refined atom is in the output once
    cin, cout = Counter(rec(ln) for ln in orig), Counter(rec(ln) for ln in lines)
    n_atoms_out = cout["ATOM"] + cout["HETATM"]
    out_keys = Counter(atom_key(ln) for ln in lines if rec(ln) in COORD)
    checks = [
        (
            n_atoms_out == len(orig_atoms) + n_extra - n_dropped,
            f"atoms out {n_atoms_out} != original {len(orig_atoms)} + refined-only {n_extra} - dropped {n_dropped}",
        ),
        (cout["HETATM"] >= cin["HETATM"], f"HETATM out {cout['HETATM']} < original {cin['HETATM']}"),
        (all(out_keys[k] >= 1 for k in refined_map), "a refined atom is missing from the output"),
    ] + [(cout[r] == cin[r], f"{r} out {cout[r]} != original {cin[r]}") for r in PASS + ("CONECT",)]
    bad = [msg for ok, msg in checks if not ok]
    if bad:
        sys.exit(f"[error] {args.out.name}: " + "; ".join(bad))

    args.out.write_text("\n".join(lines) + "\n")
    print(
        f"[OK] {args.out.name}: {n_atoms_out} atoms (ATOM {cout['ATOM']}, HETATM {cout['HETATM']}; "
        f"reused refined coords {n_reused}, restored from original {n_restored}, "
        f"refined-only {n_extra}, 5'-phosphate dropped {n_dropped})",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
