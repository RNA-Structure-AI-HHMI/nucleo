"""Transplant AF3-server model coordinates onto the Nucleo atom layout.

For the R2353 AHS swap: AHS rank_05 (lowest-pLDDT Nucleo member) is replaced by
AF3-server model_0. AF3 and the Nucleo ranks share an identical (resnum, atom)
set (8432 heavy atoms, both carry the 5'-OP3), so we write AF3's geometry +
AF3's per-atom pLDDT (B-factor) onto a Nucleo-layout template. This keeps the
atom ordering byte-compatible with the retained ranks 1-4 so build_casp_submission
accepts a consistent 5-MODEL bundle. No relaxation here (raw AF3 coords);
OpenMM is applied downstream only if the Phenix clashscore is high.

Usage: python build_af3_swap_rank.py --af3 <model.cif> --template <nucleo.pdb> --out <out.pdb>
"""
import argparse
from pathlib import Path


def af3_coords(cif):
    """(resnum, atom_name) -> (x, y, z, bfactor) from an AF3 mmCIF."""
    d = {}
    for ln in Path(cif).read_text().splitlines():
        if not ln.startswith("ATOM"):
            continue
        f = ln.split()
        key = (int(f[15]), f[3].strip('"'))
        d[key] = (float(f[10]), float(f[11]), float(f[12]), float(f[14]))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--af3", type=Path, required=True)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    coords = af3_coords(args.af3)
    out_lines, missing = [], []
    for ln in args.template.read_text().splitlines():
        if not ln.startswith("ATOM"):
            out_lines.append(ln)
            continue
        key = (int(ln[22:26]), ln[12:16].strip())
        if key not in coords:
            missing.append(key)
            continue
        x, y, z, b = coords[key]
        new = ln[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + ln[54:60] + f"{b:6.2f}" + ln[66:]
        out_lines.append(new)
    if missing:
        raise SystemExit(f"[error] {len(missing)} template atoms absent from AF3: {missing[:5]}")
    n = sum(1 for l in out_lines if l.startswith("ATOM"))
    args.out.write_text("\n".join(out_lines) + "\n")
    print(f"[ok] wrote {args.out} ({n} atoms, AF3 geometry on Nucleo layout)")


if __name__ == "__main__":
    main()
