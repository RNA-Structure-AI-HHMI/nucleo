#!/usr/bin/env python3
"""Emit the R2352 inference inputs from the SAME base-verified RMAP as build_corrected_motif.py.

- infer.json          : seq-only (weight-edit-only test)
- infer_atomtpl.json  : atom-template input = the 9K9G IC3 motif fed by-name to the docked register,
                        for the atom-template ITT base (candidate C). template_res = 9K9G residue,
                        query_res = R2352 target residue.
Mirror of projects/CAMPAIGN/20260608_R2351_itt/data/R2351/infer*.json.
"""
import os, json

HERE = "$NUCLEO_REPO/projects/CAMPAIGN/20260608_R2352_itt"
CIF  = "$NUCLEO_REPO/projects/CAMPAIGN/atom_template/9K9G_motif.cif"  # cropped IC3 TLR ROI
SEQ_JSON = "$NUCLEO_REPO/projects/CAMPAIGN/fleet_inputs/R2352/bare_input.json"
OUT = os.path.join(HERE, "data/R2352")

# identical RMAP to build_corrected_motif.py (docked loop 129-132->56-59, str1 +5, str2 -6)
RMAP = {**{129+i: 56+i  for i in range(4)},
        **{201+i: 206+i for i in range(7)},
        **{227+i: 221+i for i in range(5)}}

SEQ = json.load(open(SEQ_JSON))[0]["sequences"][0]["rnaSequence"]["sequence"]

def seq_entry():
    return {"name": "R2352",
            "sequences": [{"rnaSequence": {"sequence": SEQ, "count": 1}}]}

# seq-only
json.dump([seq_entry()], open(os.path.join(OUT, "infer.json"), "w"), indent=1)

# atom-template
e = seq_entry()
e["conditioning"] = {
    "atom_template_cif": CIF,
    "atom_template_mappings": [
        {"template_chain": "A", "template_res": RMAP[t], "query_chain": "A", "query_res": t}
        for t in sorted(RMAP)
    ],
}
json.dump([e], open(os.path.join(OUT, "infer_atomtpl.json"), "w"), indent=1)
print(f"wrote {OUT}/infer.json + infer_atomtpl.json  ({len(RMAP)} mappings)")
