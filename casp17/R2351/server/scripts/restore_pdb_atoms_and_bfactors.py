"""Restore missing atoms (e.g. 5'-phosphate stripped by OpenMM) and B-factors
from an original prediction PDB onto a refined PDB.

Use case: OpenMM strips P/OP1/OP2/OP3 from each chain's first residue and
sets B_iso=1. To produce a CASP-ready submission with daslab-oracle layout
(KEEP OP3 res1) and pLDDT-as-B-factor, we re-inject missing atoms with
original coordinates and restore B-factors keyed on (chain, resnum,
atom_name).

Usage:
    python restore_pdb_atoms_and_bfactors.py \
        --refined <openmm.pdb> --original <orig.pdb> --out <fixed.pdb>
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

def parse_atoms(pdb: Path):
    """Return list of (key, line) where key=(chain, resnum_int, atom_name)."""
    out = []
    for ln in pdb.read_text().splitlines():
        if not ln.startswith("ATOM"):
            continue
        atom = ln[12:16].strip()
        chain = ln[21]
        resnum = int(ln[22:26])
        out.append(((chain, resnum, atom), ln))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refined", type=Path, required=True)
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    orig_atoms = parse_atoms(args.original)
    orig_map = {k: ln for k, ln in orig_atoms}
    refined_atoms = parse_atoms(args.refined)
    refined_keys = {k for k, _ in refined_atoms}

    # Walk through original atom order. If atom present in refined, take refined coords
    # but restore B-factor from original. If missing, take original line verbatim.
    out_lines = []
    n_restored = 0
    n_reused_refined = 0
    n_missing_in_orig = 0
    refined_map = {k: ln for k, ln in refined_atoms}

    for k, orig_ln in orig_atoms:
        if k in refined_map:
            r = refined_map[k]
            # Take refined coords (cols 31-54) and elem (cols 77-78)
            # but B-factor (cols 61-66) from original
            line = r[:60] + orig_ln[60:66] + r[66:]
            # Pad to 80 chars if needed
            if len(line) < 81:
                line = line + " " * (81 - len(line))
            out_lines.append(line)
            n_reused_refined += 1
        else:
            # Missing from refined → reinject from original
            out_lines.append(orig_ln)
            n_restored += 1

    # Atoms in refined that weren't in original (shouldn't happen but log)
    for k, _ in refined_atoms:
        if k not in orig_map:
            n_missing_in_orig += 1

    # Renumber serials sequentially
    out_renum = []
    for i, ln in enumerate(out_lines, start=1):
        out_renum.append(ln[:6] + f"{i:>5d}" + ln[11:])

    args.out.write_text("\n".join(out_renum) + "\n")
    print(f"[OK] {args.out.name}: {len(out_renum)} atoms "
          f"(reused refined coords {n_reused_refined}, restored from original {n_restored}, "
          f"refined-only {n_missing_in_orig})", file=sys.stderr)

if __name__ == "__main__":
    main()
