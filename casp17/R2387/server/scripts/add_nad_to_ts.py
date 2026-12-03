#!/usr/bin/env python3
"""Inject the predicted NAD+ into the HOLO models of a CASP TS submission, leaving
the rnaonly models RNA-only (the bundle design: complex ckpts carry the
ligand, rnaonly ckpts don't).

Adapted from R2365 add_gtp_to_ts.py. Per model, the NAD source PDB is checked for
NAD HETATM: if present -> inject (after the RNA TER, before ENDMDL); else the model
is left untouched. NAD atom names are relabeled to prime-free generic names (element +
per-element counter), the R2365-proven CASP-accepted scheme. Ligand goes on chain "1",
resname = the CASP ligand id (VERIFY against the R2387 target ligand spec; default l01).

The resulting models have DIFFERENT atom counts (holo: RNA+NAD; rnaonly: RNA). CASP's
TS scoring is RNA-only; this tests whether the verifier accepts heterogeneous
models. (build_casp_submission.py's uniform-layout check is bypassed: build the RNA-only
TS there first, then inject here.)
"""
import argparse, sys
from pathlib import Path

LIG_CHAIN = "1"


def nad_hetatms(src: Path):
    return [ln for ln in src.read_text().splitlines() if ln.startswith("HETATM")
            and ln[17:20].strip() in ("NAD", "l01", "L01")]


def relabel(hets, start_serial, lig_resname):
    out, serial, elem_count = [], start_serial, {}
    for ln in hets:
        elem = (ln[76:78].strip() or ln[12:16].strip()[0])
        elem_count[elem] = elem_count.get(elem, 0) + 1
        new_name = f"{elem}{elem_count[elem]}"            # prime-free, <=3 chars
        name_field = " " + new_name.ljust(3)              # cols 13-16
        line = ln[:6] + f"{serial:>5d} " + name_field + " " + lig_resname + " " + LIG_CHAIN + ln[22:80]
        out.append(line.rstrip())
        serial += 1
    return out, serial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", required=True, type=Path, help="RNA-only TS (5 MODEL blocks)")
    ap.add_argument("--sources", nargs=5, required=True, type=Path,
                    help="per-model NAD source PDBs (MODEL 1..5 order); holo->has NAD HETATM")
    ap.add_argument("--ligand-id", default="l01", help="CASP ligand id (resname). VERIFY for R2387.")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    lines = args.ts.read_text().splitlines()
    # RNA atom count per model = max ATOM serial before first ENDMDL (RNA layout is uniform)
    rna_n = 0
    for ln in lines:
        if ln.startswith("ATOM"):
            rna_n = max(rna_n, int(ln[6:11]))
        elif ln.startswith("ENDMDL"):
            break

    out, model_idx, n_holo = [], -1, 0
    for ln in lines:
        if ln.startswith("MODEL "):
            model_idx += 1
        if ln.startswith("ENDMDL"):
            hets = nad_hetatms(args.sources[model_idx])
            if hets:                                  # holo model -> inject NAD
                lig, ter_serial = relabel(hets, rna_n + 2, args.ligand_id)  # RNA TER consumed rna_n+1
                out.extend(lig)
                out.append(f"TER   {ter_serial:>5d}      {args.ligand_id} {LIG_CHAIN}   1".ljust(81))
                n_holo += 1
        out.append(ln)
    args.out.write_text("\n".join(out) + "\n")
    print(f"[ok] {args.out.name}: NAD injected into {n_holo}/{model_idx + 1} (holo) models; "
          f"rest RNA-only. ligand_id={args.ligand_id} (VERIFY).", file=sys.stderr)


if __name__ == "__main__":
    main()
