# R2341 inputs

| file | used by | what it is, and where it came from |
|---|---|---|
| `bare_input.json` | base, server (pool 1) | Sequence only (186 nt, one copy). `fleet_predict.py` attaches the MSA and template for each checkpoint. |
| `msa/R2341_A.a3m` | all arms (MSA-on cells) | 1,673 hits plus the query, converted from T to U from the raw aligned FASTA `in.afa`. The origin of `in.afa` is not recorded; its GenBank-style headers suggest a `cmsearch` / `nhmmer` search. |
| `templates_8UO6/A.templates_8UO6_only.csv` | the pool 1 fleet run (template checkpoints A2 and A4 only; held models using it: base 3-4) | One template slot, 8UO6. These are its C1' coordinates on 128 of 186 positions, with the other positions empty. It is slot 1 of the KamiTBM search output (Kaggle2 database, temporal cutoff 2026-05-18). |
| `templates_4SLII/A.templates.csv`, `manifest.json` | server (pool 2), expert model 3 | Four template slots: 9C2K, 9E7G, 9E7D and 9E7E, all chain R. They were aligned locally to R2341 by `server/scripts/build_5pdb_template_csv.py`, with C1' coordinates on the matched positions only. Placements are in `manifest.json`. |
| `templates_4SLII/input_4fresh_tpl_{msaon,msaoff}.json` | server (pool 2), expert model 3 | `predict_rna.py` inputs for pool 2 (`template_max_slots` 4). The absolute paths are rewritten to paths relative to this folder. |
| `contacts_4SL/input_contacts_4SL.json` | expert model 5 | 57 contact pairs encoding the 4-stem-loop fold. Built by `expert/scripts/build_slot5_contacts.py`. |
| `contacts_4SL/R2341_4SL.dbn` | expert model 5 | The 4-SL dot-bracket, used as the obedience reference. |
| `fleet_spec/calibrated_20260424_msa_both.yaml` | base, server (pool 1) | Fleet spec: 5 `calibrated_20260424` checkpoints, each with MSA on and off. Unchanged since the run. |
