#!/usr/bin/env python3
"""Emit the R2353 inference inputs from the SAME base-verified RMAP as build_corrected_motif.py.
- infer.json          : seq-only (weight-edit-only test)
- infer_atomtpl.json  : atom-template input = the 3MXH Vc2 motif fed by-name to the docked register.
🚨 3MXH motif is chain R -> template_chain="R" (query chain "A"). Mirror of R2352's make_infer_jsons.py.
"""
import os, json

HERE = "$NUCLEO_REPO/projects/CAMPAIGN/20260608_R2353_itt"
CIF  = "$NUCLEO_REPO/projects/CAMPAIGN/atom_template/3MXH_motif.cif"
SEQ_JSON = "$NUCLEO_REPO/projects/CAMPAIGN/fleet_inputs/R2353/bare_input.json"
OUT = os.path.join(HERE, "data/R2353")

RMAP = {**{134+i: 32+i for i in range(4)},
        **{206+i: 58+i for i in range(7)},
        **{232+i: 76+i for i in range(5)}}

SEQ = json.load(open(SEQ_JSON))[0]["sequences"][0]["rnaSequence"]["sequence"]

def seq_entry():
    return {"name": "R2353", "sequences": [{"rnaSequence": {"sequence": SEQ, "count": 1}}]}

json.dump([seq_entry()], open(os.path.join(OUT, "infer.json"), "w"), indent=1)

e = seq_entry()
e["conditioning"] = {
    "atom_template_cif": CIF,
    "atom_template_mappings": [
        {"template_chain": "A", "template_res": RMAP[t], "query_chain": "A", "query_res": t}
        for t in sorted(RMAP)
    ],
}
json.dump([e], open(os.path.join(OUT, "infer_atomtpl.json"), "w"), indent=1)
print(f"wrote {OUT}/infer.json + infer_atomtpl.json  ({len(RMAP)} mappings, template_chain=A)")
