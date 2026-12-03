#!/usr/bin/env python3
"""Inject the predicted GTP into each MODEL of a CASP TS submission, producing a
single PFRMAT TS file holding the full RNA-GTP complex.

The RNA receptor lines are kept byte-identical (only the GTP is added, as HETATM
records on a separate chain, after the RNA's TER and before ENDMDL). CASP scores
the RNA atoms and discards the rest; the GTP rides along so the submission is the
complete complex. GTP coords are the relaxed pose (same frame as the RNA); GTP
B-factors are restored from the raw pick's pLDDT by atom name.
"""
import argparse, sys
from pathlib import Path

LIG_CHAIN = "1"      # RNA receptor is chain "0"; ligand goes on a distinct numeric chain
LIG_RESNAME = "l01"  # CASP ligand identifier for R2365 (from the target SMILES file)


def gtp_lines(relaxed: Path, raw: Path, start_serial: int):
    """GTP HETATM lines (chain + resname rewritten, serials renumbered, B-factor=raw pLDDT).

    Ligand atom names are relabeled to prime-free generic names (element + per-element
    counter, e.g. C1/N1/O1/P1): CASP's HETATM verifier rejects the prime character (') that
    RNA ribose CCD names carry (C1'/C2'/O4'...), though RNA ATOM records may keep them.
    """
    raw_b = {}
    for ln in raw.read_text().splitlines():
        if ln.startswith("HETATM"):
            raw_b[ln[12:16]] = ln[60:66]
    out, serial = [], start_serial
    elem_count = {}
    for ln in relaxed.read_text().splitlines():
        if not ln.startswith("HETATM"):
            continue
        b = raw_b.get(ln[12:16], ln[60:66])
        elem = ln[76:78].strip() or ln[12:16].strip()[0]
        elem_count[elem] = elem_count.get(elem, 0) + 1
        new_name = f"{elem}{elem_count[elem]}"          # prime-free, <=3 chars (C1..C10, O14, ...)
        name_field = " " + new_name.ljust(3)            # cols 13-16
        # cols: [:6]=record, serial[6:11], [11]=space, name[12:16], altLoc[16], resName[17:20], [20]=space, chain[21]
        line = ln[:6] + f"{serial:>5d} " + name_field + " " + LIG_RESNAME + " " + LIG_CHAIN + ln[22:60] + b + ln[66:]
        out.append(line.rstrip())
        serial += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", required=True, type=Path, help="existing RNA-only TS submission")
    ap.add_argument("--relaxed", nargs=5, required=True, type=Path, help="GTP source (relaxed), MODEL 1..5 order")
    ap.add_argument("--raw", nargs=5, required=True, type=Path, help="raw picks (for GTP pLDDT), same order")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    lines = args.ts.read_text().splitlines()
    out, model_idx = [], -1
    # n RNA atoms per model = max ATOM serial before first ENDMDL
    rna_n = 0
    for ln in lines:
        if ln.startswith("ATOM"):
            rna_n = max(rna_n, int(ln[6:11]))
        elif ln.startswith("ENDMDL"):
            break

    for ln in lines:
        if ln.startswith("MODEL "):
            model_idx += 1
        if ln.startswith("ENDMDL"):
            # RNA TER consumed serial rna_n+1; ligand atoms start at rna_n+2
            out.extend(gtp_lines(args.relaxed[model_idx], args.raw[model_idx], rna_n + 2))
            ter_serial = rna_n + 2 + 32
            out.append(f"TER   {ter_serial:>5d}      {LIG_RESNAME} {LIG_CHAIN}   1".ljust(81))
        out.append(ln)
    args.out.write_text("\n".join(out) + ("\n" if args.ts.read_text().endswith("\n") else ""))
    print(f"[ok] {args.out.name}: injected GTP into {model_idx + 1} models "
          f"({rna_n} RNA + 32 GTP atoms each)", file=sys.stderr)


if __name__ == "__main__":
    main()
