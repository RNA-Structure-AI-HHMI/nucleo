#!/usr/bin/env python3
"""Reproduce the CASP RNA model check: match a submission's atoms POSITIONALLY (in file order)
against the official target template, on (resnum, resname, atom name).

This is the check that removed iteration_00 ("Atom O5' G 1 chain 0 ... not found in the template"):
CASP walks both atom lists from the top, so one missing/extra leading atom mis-registers everything
after it. The template also fixes the expected chain id.

Usage: check_vs_official_template.py <template.pdb> <model-file> [<model-file> ...]
"""
import sys


def atoms(path):
    out = []
    for ln in open(path):
        if ln.startswith("ATOM"):
            out.append((int(ln[22:26]), ln[17:20].strip(), ln[12:16].strip(), ln[21]))
    return out


def main():
    tpl = atoms(sys.argv[1])
    print(f"template: {len(tpl)} atoms, {len({a[0] for a in tpl})} residues, chain(s) "
          f"{sorted({a[3] for a in tpl})}")
    bad = 0
    for m in sys.argv[2:]:
        mo = atoms(m)
        errs = []
        if len(mo) != len(tpl):
            errs.append(f"atom count {len(mo)} != template {len(tpl)}")
        for i, (t, o) in enumerate(zip(tpl, mo)):
            if t[:3] != o[:3]:
                errs.append(f"position {i+1}: model {o[2]} {o[1]} {o[0]} != template {t[2]} {t[1]} {t[0]}")
                break
            if t[3] != o[3]:
                errs.append(f"position {i+1}: chain {o[3]!r} != template {t[3]!r}")
                break
        tag = m.rsplit("/", 1)[-1]
        if errs:
            bad += 1
            print(f"  FAIL {tag}: " + "; ".join(errs))
    n = len(sys.argv) - 2
    print(f"\n{n - bad}/{n} files match the official template atom-for-atom, in order."
          + ("" if not bad else "  <-- FIX"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
