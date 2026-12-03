#!/usr/bin/env python3
"""Restore per-atom NMN pLDDT into the B-factor column of a CASP TS bundle.

The holo relax rebuilt NMN in nmn_template.pdb (8HB8 CCD) atom order and add_nmn_to_ts
genericized the names IN THAT ORDER, so submission NMN atom i corresponds to nmn_template
atom i's CCD name. Both the template and the raw predictions use CCD NMN names, so we map
submission_atom_i -> template_ccd[i] -> raw_prediction_pLDDT[ccd].

SAFETY: before trusting the order, we regenerate the expected generic names from the
template element order (element + per-element counter, exactly add_nmn_to_ts's scheme) and
assert they equal the actual submission NMN names for every holo model. If the order ever
diverged, the assertion fails and nothing is written.

Apo models (no NMN) are untouched. RNA atom B-factors (already pLDDT) are untouched.

Parametrized (unlike R2387's hardcoded PICKS): pass the per-model raw source PDBs that the
bundle's models came from, in MODEL 1..5 order, as a comma list ("none" for an apo model).
"""
import argparse
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
TEMPLATE = PROJ / "holo_relax" / "nmn_template.pdb"


def template_ccd_order():
    return [l[12:16].strip() for l in open(TEMPLATE)
            if l.startswith(("ATOM", "HETATM"))]


def expected_generic_names(ccd_order):
    """Reproduce add_nmn_to_ts's element+counter naming in template order."""
    names, cnt = [], {}
    for ccd in ccd_order:
        elem = ccd[0]                       # NMN heavy atoms: P/O/C/N -> first char
        cnt[elem] = cnt.get(elem, 0) + 1
        names.append(f"{elem}{cnt[elem]}")
    return names


def raw_plddt(pick_path):
    out = {}
    for l in open(pick_path):
        if l.startswith("HETATM") and l[17:20].strip() == "NMN":
            out[l[12:16].strip()] = float(l[60:66])
    return out


def restore(bundle, picks, ligand_id):
    ccd_order = template_ccd_order()
    exp_names = expected_generic_names(ccd_order)
    n_lig = len(ccd_order)
    lines = bundle.read_text().split("\n")
    out, model, lig_i, n_fixed = [], 0, 0, 0
    plddt_cur = None
    for l in lines:
        if l.startswith("MODEL"):
            model = int(l.split()[1]); lig_i = 0
            pick = picks[model - 1]
            plddt_cur = raw_plddt(pick) if pick and pick.lower() != "none" else None
        if l.startswith("HETATM") and l[17:20].strip() == ligand_id:
            name = l[12:16].strip()
            assert name == exp_names[lig_i], (
                f"model {model} atom {lig_i}: name {name!r} != expected "
                f"{exp_names[lig_i]!r} -> ORDER MISMATCH, aborting")
            assert plddt_cur is not None, f"model {model} has NMN but no raw pick given"
            ccd = ccd_order[lig_i]
            b = plddt_cur[ccd]
            l = l[:60] + f"{b:6.2f}" + l[66:]
            lig_i += 1; n_fixed += 1
        out.append(l)
    bundle.write_text("\n".join(out))
    print(f"[ok] {bundle.name}: restored pLDDT on {n_fixed} NMN atoms "
          f"({n_fixed // n_lig} holo models)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--picks", required=True,
                    help="comma list of per-model raw source PDBs (MODEL 1..5; 'none' for apo)")
    ap.add_argument("--ligand-id", default="l01")
    args = ap.parse_args()
    picks = [p.strip() for p in args.picks.split(",")]
    assert len(picks) == 5, f"need 5 picks, got {len(picks)}"
    restore(args.bundle, picks, args.ligand_id)


if __name__ == "__main__":
    main()
