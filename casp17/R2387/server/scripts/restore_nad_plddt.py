#!/usr/bin/env python3
"""Restore per-atom NAD+ pLDDT into the B-factor column of the CASP TS bundles.

The holo relax rebuilt NAD+ in nad_template.pdb (8HBA CCD) atom order and add_nad_to_ts
genericized the names IN THAT ORDER, so submission NAD atom i corresponds to
nad_template atom i's CCD name. Both the template and the raw predictions use CCD NAD
names, so we map submission_atom_i -> template_ccd[i] -> raw_prediction_pLDDT[ccd].

SAFETY: before trusting the order, we regenerate the expected generic names from the
template element order (element + per-element counter, exactly add_nad_to_ts's scheme)
and assert they equal the actual submission NAD names for every holo model. If the
order ever diverged, the assertion fails and nothing is written.

Apo models (no NAD) are untouched. RNA atom B-factors (already pLDDT) are untouched.
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
TEMPLATE = PROJ / "holo_relax" / "nad_template.pdb"

# per-model raw prediction picks (MODEL 1..5). None = apo model (no NAD to restore).
PICKS = {
    "ahs": [  # all 5 holo
        "fleet_outputs_spec_atomtpl/R2387/ITT_contact/R2387/seed_101/predictions/R2387_seed_101_sample_3.pdb",
        "fleet_outputs_ahs_2tpl/R2387/A2_complex_tpl_msaon/R2387/seed_202/predictions/R2387_seed_202_sample_0.pdb",
        "fleet_outputs_spec_atomtplcon/R2387/ITT_contact/R2387/seed_101/predictions/R2387_seed_101_sample_3.pdb",
        "fleet_outputs_ahs_2tpl/R2387/A2_complex_tpl_msaoff/R2387/seed_101/predictions/R2387_seed_101_sample_0.pdb",
        "fleet_outputs_ahs_2tpl/R2387/A1_complex_no_tpl_msaon/R2387/seed_202/predictions/R2387_seed_202_sample_0.pdb",
    ],
    "base": [  # models 1,3 holo; 2,4,5 apo
        "fleet_outputs_base/R2387/A2_complex_tpl/R2387/seed_202/predictions/R2387_seed_202_sample_0.pdb",
        None,
        "fleet_outputs_base/R2387/A1_complex_no_tpl/R2387/seed_303/predictions/R2387_seed_303_sample_0.pdb",
        None,
        None,
    ],
    "ahs_v2": [  # quartet-gated re-pick: models 1,2,3 holo; 4,5 apo (rnaonly)
        "fleet_outputs_ahs_2tpl/R2387/A2_complex_tpl_msaon/R2387/seed_202/predictions/R2387_seed_202_sample_0.pdb",
        "fleet_outputs_ahs_2tpl/R2387/A2_complex_tpl_msaoff/R2387/seed_101/predictions/R2387_seed_101_sample_0.pdb",
        "fleet_outputs_ahs_2tpl/R2387/A1_complex_no_tpl_msaon/R2387/seed_101/predictions/R2387_seed_101_sample_0.pdb",
        None,
        None,
    ],
    "ahs_v2b": [  # two-axis hedge: 1-3 quartet holo (ligand-pose hedge); 4 alt-fold+ligand
                  # (specialist, template pose); 5 alt-fold apo (rnaonly msaoff). 4 holo + 1 apo.
        "fleet_outputs_ahs_2tpl/R2387/A2_complex_tpl_msaon/R2387/seed_202/predictions/R2387_seed_202_sample_0.pdb",
        "fleet_outputs_ahs_2tpl/R2387/A2_complex_tpl_msaoff/R2387/seed_101/predictions/R2387_seed_101_sample_0.pdb",
        "fleet_outputs_ahs_2tpl/R2387/A1_complex_no_tpl_msaon/R2387/seed_101/predictions/R2387_seed_101_sample_0.pdb",
        "fleet_outputs_spec_atomtplcon/R2387/ITT_contact/R2387/seed_101/predictions/R2387_seed_101_sample_3.pdb",
        None,
    ],
    "ahs_v3": [  # r1 = augmented-conditioning quartet+template-pose (spec_quartet); r2 A2_msaon,
                 # r3 A1 (quartet, unconditioned poses); r4 specialist alt-fold+template-pose; r5 apo.
        "fleet_outputs_spec_quartet/R2387/ITT_contact/R2387/seed_303/predictions/R2387_seed_303_sample_0.pdb",
        "fleet_outputs_ahs_2tpl/R2387/A2_complex_tpl_msaon/R2387/seed_202/predictions/R2387_seed_202_sample_0.pdb",
        "fleet_outputs_ahs_2tpl/R2387/A1_complex_no_tpl_msaon/R2387/seed_101/predictions/R2387_seed_101_sample_0.pdb",
        "fleet_outputs_spec_atomtplcon/R2387/ITT_contact/R2387/seed_101/predictions/R2387_seed_101_sample_3.pdb",
        None,
    ],
}


def read_atoms(path, hetatm_only=False):
    rows = []
    for l in open(path):
        if l.startswith("HETATM") or (not hetatm_only and l.startswith("ATOM")):
            rows.append(l)
    return rows


def template_ccd_order():
    return [l[12:16].strip() for l in open(TEMPLATE)
            if l.startswith(("ATOM", "HETATM"))]


def expected_generic_names(ccd_order):
    """Reproduce add_nad_to_ts's element+counter naming in template order."""
    names, cnt = [], {}
    for ccd in ccd_order:
        elem = ccd[0]                       # NAD heavy atoms: P/O/C/N -> first char
        cnt[elem] = cnt.get(elem, 0) + 1
        names.append(f"{elem}{cnt[elem]}")
    return names


def raw_plddt(pick_path):
    out = {}
    for l in read_atoms(pick_path, hetatm_only=True):
        if l[17:20].strip() == "NAD":
            out[l[12:16].strip()] = float(l[60:66])
    return out


def restore(tag, bundle):
    ccd_order = template_ccd_order()
    exp_names = expected_generic_names(ccd_order)
    lines = bundle.read_text().split("\n")
    out, model, nad_i, n_fixed = [], 0, 0, 0
    plddt_cur = None
    for l in lines:
        if l.startswith("MODEL"):
            model = int(l.split()[1]); nad_i = 0
            pick = PICKS[tag][model - 1]
            plddt_cur = raw_plddt(PROJ / pick) if pick else None
        if l.startswith("HETATM") and l[17:20].strip() == "l01":
            name = l[12:16].strip()
            assert name == exp_names[nad_i], (
                f"{tag} model {model} atom {nad_i}: name {name!r} != expected "
                f"{exp_names[nad_i]!r} -> ORDER MISMATCH, aborting")
            assert plddt_cur is not None, f"{tag} model {model} has NAD but no raw pick"
            ccd = ccd_order[nad_i]
            b = plddt_cur[ccd]
            l = l[:60] + f"{b:6.2f}" + l[66:]
            nad_i += 1; n_fixed += 1
        out.append(l)
    bundle.write_text("\n".join(out))
    print(f"[ok] {bundle.name}: restored pLDDT on {n_fixed} NAD atoms "
          f"({n_fixed // 44} holo models)")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", help="single PICKS tag (e.g. ahs_v2)")
    ap.add_argument("--bundle", help="bundle PDB to restore (with --tag)")
    args = ap.parse_args()
    if args.tag:
        restore(args.tag, Path(args.bundle))
        return
    sub = PROJ / "submissions" / "casp_upload"
    for tag in ("ahs", "base"):
        restore(tag, sub / f"R2387_{tag}.pdb")


if __name__ == "__main__":
    main()
