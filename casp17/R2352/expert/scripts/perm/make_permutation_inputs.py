#!/usr/bin/env python3
"""Generate the 8 conditioning-permutation input JSONs for R2352 on the v341_3cond p@0.95 atom-template ckpt:
MSA {on,off} x token-3D-template {on,off} x atom-template {on,off}.

Mirror of projects/CAMPAIGN/scripts/build_permutation_inputs.py. All three "on" channels convey
the SAME base-verified 9K9G IC3 motif (the CORRECTED template, vs the prior homology/JohnTBM templates):
  - MSA on        -> unpairedMsaPath = R2352 A.a3m  (+ CLI --use_msa True)
  - token-3DT on  -> template_cif = 9K9G_motif.cif, template_residue_map = RMAP (C1' token; the corrected prior)
  - atom-T on     -> atom_template_cif = 9K9G_motif.cif, atom_template_mappings (all heavy atoms)
RMAP is the same base-verified map used by the ITT supervision (loop 129-132->56-59, str1 201-207->206-212,
str2 227-231->221-225). Emits one JSON/cell + cells.tsv (cell -> msa/tok/atom flags) for the launcher.
"""
import json, os

PARENT = "$NUCLEO_REPO/projects/CAMPAIGN"
EXP    = "$NUCLEO_REPO/projects/CAMPAIGN"
OUTD   = os.path.join(PARENT, "atom_template/inputs"); os.makedirs(OUTD, exist_ok=True)
SEQ    = json.load(open("$NUCLEO_REPO/projects/CAMPAIGN/fleet_inputs/R2352/bare_input.json"))[0]["sequences"][0]["rnaSequence"]["sequence"]
A3M    = os.path.join(EXP, "fleet_inputs/R2352/A.a3m")
CIF    = os.path.join(PARENT, "atom_template/9K9G_motif.cif")

RMAP = {**{129+i: 56+i  for i in range(4)},
        **{201+i: 206+i for i in range(7)},
        **{227+i: 221+i for i in range(5)}}
TEMPLATE_RESIDUE_MAP = {"A": {str(t): c for t, c in RMAP.items()}}
MAPPINGS = [{"template_chain": "A", "template_res": RMAP[t], "query_chain": "A", "query_res": t}
            for t in sorted(RMAP)]

def build(msa, tok, atom):
    name = f"R2352_msa{int(msa)}_tok{int(tok)}_atom{int(atom)}"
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
            rows.append((build(msa, tok, atom), msa, tok, atom))
with open(os.path.join(PARENT, "atom_template/cells.tsv"), "w") as fh:
    fh.write("cell\tmsa\ttok3d\tatom\n")
    for n, m, t, a in rows:
        fh.write(f"{n}\t{m}\t{t}\t{a}\n")
print(f"wrote {len(rows)} permutation JSONs -> {OUTD}")
for n, m, t, a in rows:
    print(f"  {n}   msa={m} tok3d={t} atom={a}")
