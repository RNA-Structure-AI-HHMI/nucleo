#!/usr/bin/env python3
"""Assemble the per-cell AHS specialist grid input JSONs
fleet_inputs/M2415_grid_<cell>/bare_input.json. Captures the inline grid-input builder.

Every cell = the base 12-chain complex + the SAME 8R63 drug-pocket atom-template
(atom_template_cif=pocket_V3_pip_phen.cif, 10 mappings) + the SAME 4 pharmacophore-anchor
contacts (both from the V3 input made by build_atom_templates.py). Cells differ ONLY in:
  - scaffold cells {6QX9,4PJO,3PGW}: add the C1'/token-3D whole-assembly scaffold
    (template_cif=scaffold_<donor>_c1.cif, template_unified_slot=True, identity
    chain-mapping over the chains present in that donor, zero residue offset).
  - 'off' cells (memorized): NO template_cif (pocket + contacts only).
  - _Zn cells: append a 14th {"ion":{"ion":"ZN","count":1}} entry (seats the U1-C ZnF).
Then symlinks A.a3m/B.a3m from fleet_inputs/M2415/. single_predict_grid.sh derives
--data.template.enable_3D from the cell name (True on scaffold cells, False on 'off').

NOTE: the SELECTION grid is {off,6QX9,4PJO}x{,_Zn}; 3PGW/3PGW_Zn were run+scored but
EXCLUDED from selection (not in select_ahs.py ARR).

Usage: build_grid_inputs.py            # writes {off,6QX9,4PJO,3PGW} x {,_Zn} = 8 cells
       build_grid_inputs.py --dry ROOT # write to ROOT/ instead (for verification)
"""
import os, sys, json, gemmi

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AT = f"{PROJ}/atom_templates"
ROOT = f"{PROJ}/fleet_inputs"
if len(sys.argv) == 3 and sys.argv[1] == "--dry":
    ROOT = sys.argv[2]


def load1(p):
    d = json.load(open(p))
    return d[0] if isinstance(d, list) else d


base = load1(f"{PROJ}/fleet_inputs/M2415/bare_input.json")
v3 = load1(f"{PROJ}/fleet_inputs/M2415_V3_pip_phen/bare_input.json")
pocket = {k: v3["conditioning"][k] for k in ("atom_template_cif", "atom_template_mappings", "contact_pairs")}
ZN = {"ion": {"ion": "ZN", "count": 1}}


def donor_chains(donor):
    return [c.name for c in gemmi.read_structure(f"{AT}/scaffold_{donor}_c1.cif")[0]]


for donor in [None, "6QX9", "4PJO", "3PGW"]:
    for zn in (False, True):
        cell = ("off" if donor is None else donor) + ("_Zn" if zn else "")
        cond = dict(pocket)
        if donor is not None:
            chains = donor_chains(donor)
            cond["template_cif"] = f"{AT}/scaffold_{donor}_c1.cif"
            cond["template_chain_mapping"] = {c: c for c in chains}
            cond["template_residue_offset"] = {c: 0 for c in chains}
            cond["template_unified_slot"] = True
        seqs = list(base["sequences"]) + ([ZN] if zn else [])
        out = {"name": base["name"], "sequences": seqs, "conditioning": cond}
        d = f"{ROOT}/M2415_grid_{cell}"
        os.makedirs(d, exist_ok=True)
        json.dump(out, open(f"{d}/bare_input.json", "w"), indent=1)
        for a in ("A.a3m", "B.a3m"):
            link = f"{d}/{a}"
            if not os.path.lexists(link):
                os.symlink(f"../M2415/{a}", link)
        print(f"grid_{cell}: {len(seqs)} chains, scaffold={'-' if donor is None else donor}")
