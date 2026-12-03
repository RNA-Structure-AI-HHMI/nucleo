"""Build a CASP17 multi-MODEL submission PDB from 5 Nucleo rank PDBs.

Wraps 5 independent rank_NN_pdb.pdb predictions into one CASP17 TS-format
submission file. The output mirrors the format of
example_submissions/R230{1,2}_latest/daslab.pdb (the live DASLAB CASP server
output): single-character chain id 0, MODEL/PARENT N/A/.../TER/ENDMDL block
per model, PFRMAT/TARGET/AUTHOR/METHOD header, END footer.

Per-rank surgery is intentionally minimal: only column 22 of each ATOM line is
rewritten ("A" -> "0"). Atom serials, atom names, residue names/ids,
xyz/occ/B-factor columns, and the trailing element symbol are preserved
verbatim. CONECT records are dropped.

Usage:
  python3 build_casp_submission.py \\
      --target R2341 \\
      --inputs preds/rank_01_pdb.pdb ... preds/rank_05_pdb.pdb \\
      --author DASLAB_AI_HHMI_SRV \\
      --method-file method.txt \\
      --output R2341.pdb
"""

import argparse
import hashlib
import sys
from pathlib import Path

LINE_LEN = 81


def parse_atoms(pdb_path: Path) -> list[str]:
    """Read ATOM lines from a PDB file. CONECT/TER/MODEL/etc. ignored."""
    atoms: list[str] = []
    for raw in pdb_path.read_text().splitlines():
        if raw.startswith("ATOM  "):
            atoms.append(raw)
    if not atoms:
        sys.exit(f"[error] no ATOM rows in {pdb_path}")
    return atoms


def layout_fingerprint(atoms: list[str]) -> str:
    """md5 of (atom_name, res_name, res_id) per ATOM row.

    Independent of chain id and coordinates -- two PDBs with the same fingerprint
    have the same atom ordering and residue numbering.
    """
    h = hashlib.md5()
    for line in atoms:
        # cols (0-indexed): 12-16 atom name, 17-20 res name, 22-26 res seq
        key = f"{line[12:16]}|{line[17:20]}|{line[22:26]}\n"
        h.update(key.encode())
    return h.hexdigest()


def rewrite_chain(atoms: list[str], new_chain: str = "0") -> list[str]:
    """Replace col 22 (chain id) with `new_chain` on every ATOM row."""
    if len(new_chain) != 1:
        raise ValueError("chain id must be a single character")
    out = []
    for line in atoms:
        # Pad short lines (rare) so col 22 is addressable.
        if len(line) < 22:
            line = line.ljust(22)
        out.append(line[:21] + new_chain + line[22:])
    return out


def ter_record(serial: int, last_atom_line: str, chain: str = "0") -> str:
    """Synthesize a PDB TER record matching the daslab.pdb layout.

    Format (cols 1-26): "TER   {serial:>5d}      {res_name:>3s} {chain}{res_id:>4d}"
    Then padded to 81 chars to match the existing example submissions.
    """
    res_name = last_atom_line[17:20]  # cols 18-20, right-justified 3
    res_id = int(last_atom_line[22:26])
    body = f"TER   {serial:>5d}      {res_name} {chain}{res_id:>4d}"
    return body.ljust(LINE_LEN)


def build_submission(
    target: str,
    rank_paths: list[Path],
    author: str,
    method_lines: list[str],
    output_path: Path,
) -> None:
    if len(rank_paths) != 5:
        sys.exit(f"[error] expected exactly 5 input PDBs, got {len(rank_paths)}")

    # Load + validate all 5 ranks share the same atom layout.
    rank_atoms: list[list[str]] = [parse_atoms(p) for p in rank_paths]
    fingerprints = [layout_fingerprint(a) for a in rank_atoms]
    if len(set(fingerprints)) != 1:
        sys.exit(
            "[error] atom-layout fingerprint differs across ranks; cannot build"
            " consistent multi-MODEL file:\n  "
            + "\n  ".join(f"{p.name}: {fp}" for p, fp in zip(rank_paths, fingerprints))
        )
    atom_count = len(rank_atoms[0])
    print(
        f"[ok] all 5 ranks share atom layout (fingerprint={fingerprints[0][:12]}, "
        f"n_atoms={atom_count})",
        file=sys.stderr,
    )

    # Header.
    out: list[str] = []
    out.append("PFRMAT TS")
    out.append(f"TARGET {target}")
    out.append(f"AUTHOR {author}")
    for line in method_lines:
        out.append(f"METHOD {line}")

    # Five MODEL blocks.
    for model_idx, atoms in enumerate(rank_atoms, start=1):
        out.append(f"MODEL {model_idx}")
        out.append("PARENT N/A")
        rewritten = rewrite_chain(atoms, new_chain="0")
        out.extend(rewritten)
        out.append(ter_record(serial=atom_count + 1, last_atom_line=rewritten[-1]))
        out.append("ENDMDL")

    # Footer (no trailing newline after END, matching daslab.pdb).
    body = "\n".join(out) + "\nEND"
    output_path.write_text(body)
    print(f"[ok] wrote {output_path} ({atom_count} atoms x 5 models)", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", required=True, help="CASP target id, e.g. R2341")
    ap.add_argument(
        "--inputs",
        nargs=5,
        required=True,
        type=Path,
        help="exactly 5 rank PDBs in the order they should appear as MODEL 1..5",
    )
    ap.add_argument("--author", required=True, help="AUTHOR string for the header")
    ap.add_argument(
        "--method-file",
        required=True,
        type=Path,
        help="text file with one METHOD line per non-empty line",
    )
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    method_lines = [
        ln.rstrip()
        for ln in args.method_file.read_text().splitlines()
        if ln.strip()
    ]
    if not method_lines:
        sys.exit(f"[error] {args.method_file} is empty -- need at least one METHOD line")

    build_submission(
        target=args.target,
        rank_paths=args.inputs,
        author=args.author,
        method_lines=method_lines,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
