#!/usr/bin/env python3
"""Generate the 8 conditioning-permutation input JSONs for the v341_3cond p@0.95 ckpt:
MSA {on,off} x token-3D-template {on,off} x atom-template {on,off}.

All three "on" channels convey the SAME ROI motif from the SWM C7.2 crystal (correct register):
  - MSA on        -> unpairedMsaPath = R2350 A.a3m  (+ CLI --use_msa True)
  - token-3DT on  -> template_cif = swm_c72.cif, template_residue_map = corrected RMAP (C1' token)
  - atom-T on     -> atom_template_cif = swm_c72.cif, atom_template_mappings (all heavy atoms; carries
                     U229's bulged base orientation -- the lever a C1' template can't express)

Emits one JSON per cell (CLI flags --use_msa / --data.template.enable_3D are set per-cell by the
submit script). Also writes cells.tsv (cell -> msa/tok/atom flags) for the launcher.
"""
import json, os

HERE = "$NUCLEO_REPO/projects/CAMPAIGN"
EXP  = "$NUCLEO_REPO/projects/CAMPAIGN"
OUTD = os.path.join(HERE, "atom_template/inputs"); os.makedirs(OUTD, exist_ok=True)
SEQ  = json.load(open(os.path.join(EXP, "fleet_inputs/R2350/bare_input.json")))[0]["sequences"][0]["rnaSequence"]["sequence"]
A3M  = os.path.join(EXP, "fleet_inputs/R2350/A.a3m")
CIF  = os.path.abspath(os.path.join(HERE, "atom_template/swm_c72.cif"))
MAPPINGS = json.load(open(os.path.join(HERE, "atom_template/mappings.json")))
RMAP = {**{129+i:150+i for i in range(4)}, **{203+i:224+i for i in range(7)}, **{227+i:247+i for i in range(5)}}
TEMPLATE_RESIDUE_MAP = {"A": {str(t): c for t, c in RMAP.items()}}

def build(msa, tok, atom):
    name = f"R2350_msa{int(msa)}_tok{int(tok)}_atom{int(atom)}"
    rna = {"sequence": SEQ, "count": 1}
    if msa:
        rna["unpairedMsaPath"] = A3M
    cond = {}
    if tok:
        cond["template_cif"] = CIF
        cond["template_chain_mapping"] = {"A": "A"}
        cond["template_residue_map"] = TEMPLATE_RESIDUE_MAP
    if atom:
        cond["atom_template_cif"] = CIF
        cond["atom_template_mappings"] = MAPPINGS
    sample = {"name": name, "sequences": [{"rnaSequence": rna}]}
    if cond:
        sample["conditioning"] = cond
    json.dump([sample], open(os.path.join(OUTD, f"{name}.json"), "w"), indent=1)
    return name

rows = []
for msa in (0, 1):
    for tok in (0, 1):
        for atom in (0, 1):
            n = build(msa, tok, atom)
            rows.append((n, msa, tok, atom))
with open(os.path.join(HERE, "atom_template/cells.tsv"), "w") as fh:
    fh.write("cell\tmsa\ttok3d\tatom\n")
    for n, m, t, a in rows:
        fh.write(f"{n}\t{m}\t{t}\t{a}\n")
print(f"wrote {len(rows)} permutation JSONs -> {OUTD}")
for n, m, t, a in rows:
    print(f"  {n}   msa={m} tok3d={t} atom={a}")
