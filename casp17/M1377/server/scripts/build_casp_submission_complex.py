"""Build CASP17 TS multi-MODEL submission from 5 protein+RNA complex rank PDBs.

Generalizes build_casp_submission_homodimer.py to a 3-chain assembly. Each MODEL:
  chain "0" (was A, protein) / TER / chain "1" (was B, protein) / TER /
  chain "2" (was C, RNA) / TER / ENDMDL
Serials renumbered globally within each MODEL. KEEP OP3 res1 (daslab oracle
format). PARENT N/A per MODEL. END footer, no CONECT. Header PFRMAT TS / TARGET /
AUTHOR / METHOD.

Chain order in the output follows CHAIN_ORDER (A,B,C -> 0,1,2), matching the
M1377 input topology (2 protein chains then the RNA).

Usage:
  python3 build_casp_submission_complex.py \\
      --target M1377 \\
      --inputs rank_01_pdb.pdb ... rank_05_pdb.pdb \\
      --author <registration code withheld> \\
      --method-file method.txt \\
      --output M1377_DASLAB_HHMI_BASE.pdb
"""
from __future__ import annotations
import argparse
import hashlib
import sys
from pathlib import Path

LINE_LEN = 81
CHAIN_ORDER = ["A", "B", "C"]
CHAIN_MAP = {"A": "0", "B": "1", "C": "2"}


def parse_atoms_by_chain(pdb_path: Path) -> dict[str, list[str]]:
    by_chain: dict[str, list[str]] = {}
    for raw in pdb_path.read_text().splitlines():
        if not raw.startswith("ATOM  "):
            continue
        by_chain.setdefault(raw[21], []).append(raw)
    if set(by_chain.keys()) != set(CHAIN_ORDER):
        sys.exit(f"[error] {pdb_path}: expected chains {CHAIN_ORDER}, got {sorted(by_chain.keys())}")
    return by_chain


def fingerprint(atoms: list[str]) -> str:
    h = hashlib.md5()
    for line in atoms:
        h.update(f"{line[12:16]}|{line[17:20]}|{line[22:26]}\n".encode())
    return h.hexdigest()


def rewrite_chain(atoms: list[str], new_chain: str) -> list[str]:
    out = []
    for line in atoms:
        line = line.ljust(22) if len(line) < 22 else line
        out.append(line[:21] + new_chain + line[22:])
    return out


def renumber_serial(line: str, serial: int) -> str:
    return line[:6] + f"{serial:>5d}" + line[11:]


def ter_record(serial: int, last_atom_line: str) -> str:
    res_name = last_atom_line[17:20]
    chain = last_atom_line[21]
    res_id = int(last_atom_line[22:26])
    return f"TER   {serial:>5d}      {res_name} {chain}{res_id:>4d}".ljust(LINE_LEN)


def build_model_block(by_chain: dict[str, list[str]]) -> list[str]:
    lines: list[str] = []
    serial = 0
    for src in CHAIN_ORDER:
        atoms = rewrite_chain(by_chain[src], CHAIN_MAP[src])
        for atom in atoms:
            serial += 1
            lines.append(renumber_serial(atom, serial))
        serial += 1
        lines.append(ter_record(serial, lines[-1]))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", required=True)
    ap.add_argument("--inputs", nargs=5, required=True, type=Path)
    ap.add_argument("--author", required=True)
    ap.add_argument("--method-file", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    method_lines = [ln.rstrip() for ln in args.method_file.read_text().splitlines() if ln.strip()]
    if not method_lines:
        sys.exit(f"[error] {args.method_file} empty")

    rank_chains = [parse_atoms_by_chain(p) for p in args.inputs]
    # per-chain layout must be consistent across the 5 ranks
    for src in CHAIN_ORDER:
        fps = [fingerprint(rc[src]) for rc in rank_chains]
        if len(set(fps)) != 1:
            sys.exit(f"[error] chain {src} atom-layout differs across ranks: {fps}")

    out: list[str] = ["PFRMAT TS", f"TARGET {args.target}", f"AUTHOR {args.author}"]
    for m in method_lines:
        out.append(f"METHOD {m}")
    for idx, by_chain in enumerate(rank_chains, start=1):
        out.append(f"MODEL {idx}")
        out.append("PARENT N/A")
        out.extend(build_model_block(by_chain))
        out.append("ENDMDL")
    args.output.write_text("\n".join(out) + "\nEND")
    n = {s: len(rank_chains[0][s]) for s in CHAIN_ORDER}
    print(f"[ok] wrote {args.output}: 5 models, atoms/model A={n['A']} B={n['B']} C={n['C']} "
          f"(total {sum(n.values())})", file=sys.stderr)


if __name__ == "__main__":
    main()
