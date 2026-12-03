"""Build a CASP17 multi-MODEL, multi-CHAIN TS submission PDB from 5 Nucleo rank PDBs.

For a target with several RNA chains, CASP R-targets require NUMERIC chain ids, so
source chains are mapped to "0", "1", ... in the order of the official CASP template
(for example chain A -> "0" and chain B -> "1"). R2429 itself has one chain (A -> "0").

Generalizes the single-chain build_casp_submission.py of an earlier CASP17 campaign
to N chains:
  - per-source-chain relabel via --chain-map A:0,B:1 (default),
  - one TER record after each chain per model (CASP wants >= n_chains*n_models),
  - rstrip every ATOM line to <=80 cols (OpenMM/restore emits 81-col records;
    the trailing blank charge field is safe to drop, element stays in cols 77-78).

Per-rank surgery is otherwise minimal: only the chain-id column (22) is rewritten;
atom serials, names, resnames/ids, xyz/occ/B-factor and element are preserved.
CONECT records dropped.

Usage:
  python3 build_casp_submission.py --target R2429 \
      --inputs r1.pdb r2.pdb r3.pdb r4.pdb r5.pdb \
      --chain-map A:0 --author <AUTHOR_CODE> \
      --method-file method.txt --output R2429_DASLAB_BASE.pdb
"""

import argparse
import hashlib
import sys
import textwrap
from pathlib import Path

METHOD_WRAP = 72  # "METHOD " (7) + 72 = 79 <= 80 cols (CASP TS wraps METHOD across lines)


def parse_atoms(pdb_path: Path) -> list[str]:
    atoms: list[str] = []
    for raw in pdb_path.read_text().splitlines():
        if raw.startswith("ATOM  "):
            atoms.append(raw.rstrip())  # drop the 81st trailing col here
    if not atoms:
        sys.exit(f"[error] no ATOM rows in {pdb_path}")
    return atoms


def layout_fingerprint(atoms: list[str]) -> str:
    """md5 of (atom_name, res_name, chain, res_id) per ATOM row — coordinate-independent.

    Includes chain so we also validate that all ranks share the same chain ORDER
    (chain A block before chain B block), not just atom ordering within a chain.
    """
    h = hashlib.md5()
    for line in atoms:
        key = f"{line[12:16]}|{line[17:20]}|{line[21]}|{line[22:26]}\n"
        h.update(key.encode())
    return h.hexdigest()


def rewrite_and_split(atoms: list[str], chain_map: dict[str, str]) -> list[tuple[str, list[str]]]:
    """Relabel chain col (22) per chain_map; return [(new_chain, [lines]), ...] in file order.

    Preserves the order chains appear in the file. Fails loudly on an unmapped
    source chain or if a chain re-appears after another (interleaved chains).
    """
    blocks: list[tuple[str, list[str]]] = []
    order_seen: list[str] = []
    for line in atoms:
        if len(line) < 22:
            line = line.ljust(22)
        src = line[21]
        if src not in chain_map:
            sys.exit(f"[error] source chain '{src}' not in --chain-map {chain_map}")
        new = chain_map[src]
        rew = line[:21] + new + line[22:]
        if not blocks or blocks[-1][0] != new:
            if new in order_seen:
                sys.exit(f"[error] chain '{new}' is interleaved (re-appears non-contiguously)")
            order_seen.append(new)
            blocks.append((new, [rew]))
        else:
            blocks[-1][1].append(rew)
    return blocks


def ter_record(serial: int, last_atom_line: str) -> str:
    res_name = last_atom_line[17:20]
    chain = last_atom_line[21]
    res_id = int(last_atom_line[22:26])
    # cols 1-26 only; no trailing pad so the record stays <=80 cols
    return f"TER   {serial:>5d}      {res_name} {chain}{res_id:>4d}"


def build_submission(target, rank_paths, chain_map, author, method_lines, output_path):
    if len(rank_paths) != 5:
        sys.exit(f"[error] expected exactly 5 input PDBs, got {len(rank_paths)}")

    rank_atoms = [parse_atoms(p) for p in rank_paths]
    fps = [layout_fingerprint(a) for a in rank_atoms]
    if len(set(fps)) != 1:
        sys.exit("[error] atom-layout fingerprint differs across ranks:\n  "
                 + "\n  ".join(f"{p.name}: {fp}" for p, fp in zip(rank_paths, fps)))
    n_atoms = len(rank_atoms[0])
    # guard: any line still >80 after rstrip?
    toolong = [ln for a in rank_atoms for ln in a if len(ln) > 80]
    if toolong:
        sys.exit(f"[error] {len(toolong)} ATOM lines still >80 cols after rstrip, e.g.\n  {toolong[0]!r}")
    print(f"[ok] 5 ranks share layout (fp={fps[0][:12]}, n_atoms={n_atoms}, chains={list(chain_map.values())})",
          file=sys.stderr)

    out = ["PFRMAT TS", f"TARGET {target}", f"AUTHOR {author}"]
    for ln in method_lines:
        for chunk in textwrap.wrap(ln, width=METHOD_WRAP) or [""]:
            out.append(f"METHOD {chunk}")

    for model_idx, atoms in enumerate(rank_atoms, start=1):
        out.append(f"MODEL {model_idx}")
        out.append("PARENT N/A")
        blocks = rewrite_and_split(atoms, chain_map)
        serial = n_atoms + 1
        for new_chain, lines in blocks:
            out.extend(lines)
            out.append(ter_record(serial=serial, last_atom_line=lines[-1]))
            serial += 1
        out.append("ENDMDL")

    body = "\n".join(out) + "\nEND"
    output_path.write_text(body)
    n_chains = len({b[0] for b in rewrite_and_split(rank_atoms[0], chain_map)})
    print(f"[ok] wrote {output_path} ({n_atoms} atoms x 5 models x {n_chains} chains)", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", required=True)
    ap.add_argument("--inputs", nargs=5, required=True, type=Path)
    ap.add_argument("--chain-map", default="A:0,B:1",
                    help="comma list of src:dst chain relabels, e.g. A:0,B:1")
    ap.add_argument("--author", required=True)
    ap.add_argument("--method-file", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    chain_map = dict(pair.split(":") for pair in args.chain_map.split(","))

    method_lines = [ln.rstrip() for ln in args.method_file.read_text().splitlines() if ln.strip()]
    if not method_lines:
        sys.exit(f"[error] {args.method_file} empty -- need >=1 METHOD line")

    build_submission(args.target, args.inputs, chain_map, args.author, method_lines, args.output)


if __name__ == "__main__":
    main()
