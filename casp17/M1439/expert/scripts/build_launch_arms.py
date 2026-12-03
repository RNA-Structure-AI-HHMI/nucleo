#!/usr/bin/env python3
"""Build the two CRIT-B launch arms (320-sample fanout) from the constructed model.

Same pattern as work/gen/build_inputs.py (symlinked MSAs, protein pin, contact_pairs) but the
RNA template is the CRIT-B one: core (25-101,166-288, which contains P4 82-87/176-181) PLUS the
constructed A-rich bulge 151-156, taken from target/critB_target_v2.pdb.

Two deliberate deviations from the literal launch instruction, both forced by measured behaviour:

1. The CRIT-B template is delivered as a COMBINED CIF (RNA C1' chain A + protein chain B), not as
   `A.templates.csv`.  `infer_data_pipeline_rna.py:687` DROPS template_csv_files whenever
   template_cif is present, and every iter04 arm sets template_cif for the protein pin:
       WARNING ... Both template_cif and template_csv_files were supplied ...; using template_cif
                and ignoring template_csv_files.
   So a CSV-only build would silently condition on NOTHING but the protein.  The equivalent CSV is
   still copied into each arm dir (the harness requires one and rewrites template_csv_files with it),
   so the rewritten _inputs JSON carries it for provenance -- but the CIF is the live channel.

2. Spec is fleet_spec_atomtpl.yaml, not m1439_expert3_itt.yaml.  Identical checkpoint; the only
   difference is use_atom_template true vs false.  m1439_expert3_itt.yaml would pass
   --data.template.enable_atom_template False and disable the atom-level channel, which is the
   channel CRIT-B needs (base-edge geometry is not encoded by C1' pins).

Arms differ only in the CRIT-D docking contact, per the launch instruction:
  cb_p61  RNA132 <-> prot261   (P6.1/P5b)
  cb_p91  RNA312 <-> prot261   (P9.1b)
prot261 = our verified conventional R239.
"""
import json, os, shutil

ROOT = "$NUCLEO_REPO"
CAMP = f"{ROOT}/projects/CAMPAIGN"
EXP = (f"{ROOT}/projects/CAMPAIGN/iterations/iter04_expert_r2/"
       f"experiments/critB_atomtpl")
TPL = f"{EXP}/inputs/tpl"
OUT = f"{EXP}/inputs"
SRC_IN = f"{CAMP}/fleet_inputs/M1439_hedge_reg1"

T3D_CIF = f"{TPL}/critB_core_bulge_prot_c1.cif"
T3D_CSV = f"{TPL}/critB_core_bulge.templates.csv"
ATOM_CIF = f"{TPL}/critB_atom_tight.cif"
ATOM_RES = [152, 153, 83, 180, 84, 179]

ARMS = {
    "cb_p61": [(132, 261, 0.8)],
    "cb_p91": [(312, 261, 0.8)],
}


def main():
    spec0 = json.load(open(f"{SRC_IN}/bare_input.json"))
    for arm, contacts in ARMS.items():
        d = f"{OUT}/{arm}"
        os.makedirs(d, exist_ok=True)
        for name, tgt in [("A.a3m", f"{CAMP}/MSA/M1439_A.a3m"),
                          ("A.MSA.fasta", f"{CAMP}/MSA/M1439_A.a3m"),
                          ("B.a3m", f"{CAMP}/fleet_inputs/M1439_expert/B.a3m"),
                          ("B.MSA.fasta", f"{CAMP}/fleet_inputs/M1439_expert/B.a3m")]:
            p = f"{d}/{name}"
            if os.path.islink(p) or os.path.exists(p):
                os.remove(p)
            os.symlink(tgt, p)
        shutil.copy(T3D_CSV, f"{d}/A.templates.csv")

        spec = json.loads(json.dumps(spec0))
        cond = spec[0]["conditioning"]
        cond["template_cif"] = T3D_CIF
        cond["template_chain_mapping"] = {"A": "A", "B": "B"}
        cond["template_residue_offset"] = {"A": 0, "B": 0}
        cond["template_unified_slot"] = False
        cond.pop("template_csv_files", None)
        cond["atom_template_cif"] = ATOM_CIF
        cond["atom_template_mappings"] = [
            {"template_chain": "A", "template_res": int(r),
             "query_chain": "A", "query_res": int(r)} for r in sorted(ATOM_RES)]
        cond["contact_pairs"] = [{"chain_i": "A", "res_i": i, "chain_j": "B", "res_j": j,
                                  "weight": w} for i, j, w in contacts]
        json.dump(spec, open(f"{d}/bare_input.json", "w"), indent=1)
        print(f"[arm] {arm}: {d}")
        print(f"        template_cif      = {os.path.basename(T3D_CIF)}")
        print(f"        atom_template_cif = {os.path.basename(ATOM_CIF)} ({len(ATOM_RES)} residues)")
        print(f"        contacts          = " +
              ", ".join(f"RNA{i}<->prot{j}(w{w})" for i, j, w in contacts))


if __name__ == "__main__":
    main()
