#!/usr/bin/env python3
"""Stage EXPERT v2 input dirs (token-3D protein fold-pin, M2415 pattern).

Two RNA states, protein pinned in BOTH (unified_slot=False -> pin folds, free docking):
  M1439_expert2_free : template_cif = scaffold_prot_c1.cif       (protein pinned, RNA free/rMSA)
  M1439_expert2_tpl  : template_cif = scaffold_rna_prot_c1.cif   (protein + group-I RNA pinned)

No A.templates.csv in these dirs -> harness injects no template_csv_files -> template_cif survives
(template_cif and template_csv_files collide, infer_data_pipeline_rna.py L619). MSA symlinked from the
existing expert arm.
"""
import json, os, shutil

P = "$NUCLEO_REPO/projects/CAMPAIGN"
SRC = f"{P}/fleet_inputs/M1439_expert"
TSRC = f"{P}/templates_src"
base = json.load(open(f"{SRC}/bare_input.json"))

def cond_block(cif, chains):
    return {
        "template_cif": f"{TSRC}/{cif}",
        "template_chain_mapping": {c: c for c in chains},
        "template_residue_offset": {c: 0 for c in chains},
        "template_unified_slot": False,
    }

VARIANTS = {
    "M1439_expert2_free": cond_block("scaffold_prot_c1.cif", ["B"]),
    "M1439_expert2_tpl":  cond_block("scaffold_rna_prot_c1.cif", ["A", "B"]),
}

for name, cond in VARIANTS.items():
    d = f"{P}/fleet_inputs/{name}"
    os.makedirs(d, exist_ok=True)
    data = json.loads(json.dumps(base))       # deep copy
    data[0]["conditioning"] = cond
    json.dump(data, open(f"{d}/bare_input.json", "w"), indent=2)
    # MSA files + A.templates.csv. The CSV is only to satisfy the harness's per-RNA-chain
    # existence check (discover_rna_paths); it is INJECTED as template_csv_files then DROPPED by
    # the featurizer collision rule (template_cif wins, infer_data_pipeline_rna.py L619) -> the
    # token-3D template_cif is what actually drives templating. RNA is free in the _free variant
    # (its template_cif has only chain B) and group-I-pinned in the _tpl variant.
    for fn in ("A.a3m", "A.MSA.fasta", "B.a3m", "B.MSA.fasta", "A.templates.csv"):
        dst = f"{d}/{fn}"
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.realpath(f"{SRC}/{fn}"), dst)
    print(f"{name}: template_cif={cond['template_cif'].split('/')[-1]} "
          f"chains={list(cond['template_chain_mapping'])}")
