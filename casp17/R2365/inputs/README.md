# R2365 inputs

Sequence (60 nt): `GGGCGGCAGUAGCCAACACGAGUACUGCUUCGGCAGUGGAACCAACGUAGUAUGCCGCCC`. Ligand: `CCD_GTP`.

| file | used by | what it is, and where it came from |
|---|---|---|
| `complex_gtp_input.json` | base, server | Sequence + one `CCD_GTP`. The complex checkpoints (A1, A2) take the GTP; the RNA-only checkpoints ignore it. `fleet_predict.py` attaches the MSA and template per checkpoint. |
| `msa/R2365_family.a3m` | all three arms (MSA-on runs) | Query + 51 sequences of the "10-10" isolate family from the original in-vitro selection (Carothers and Szostak, 2004), built from a FASTA of that selection that an agent's search found, T to U, query first, 60 columns. The rMSA search for this designed sequence came back shallow and noisy and was not used. The expert runs used a byte-identical copy. |
| `templates_9HRF_apical/A.templates.csv` | base, server (template checkpoints A2 and A4 only) | One template slot: the C1' coordinates of 9HRF (a class V GTP aptamer) for residues 25-38 only, the designed stem-loop cassette, whose sequence and numbering are identical in R2365 and 9HRF. All other positions are empty, so the ligand pocket is untemplated. Built by `projects/CAMPAIGN/scripts/build_apical_template_csv.py` from a PDB search in the agent session. The method text calls it a JohnTBM search hit; the record shows a 9HRF cut chosen in the agent session (BASE took it through the joint run). |
| `fleet_specs/calibrated_20260424.yaml` (copy of the development repository's fleet spec) | base, server (MSA-on pool) | The 5-checkpoint fleet, MSA on. Training-run paths in the `description` fields are shortened to repo-relative paths. |
| `fleet_specs/calibrated_20260424_no_msa.yaml` | server (MSA-off pool) | The same fleet with `use_msa: false`. |
| `atom_templates/{GC,CG}_pair_baseribose.cif` | expert models 2-5 | One G-C Watson-Crick pair (chain A res 2 = C, chain B res 7 = G) without phosphate atoms. Mapped so the guanine lands on the GTP and the cytosine on the target residue. GC is used for C42 and C46, CG for C17 and C19. Source geometry not recorded. |
| `expert_inputs/atomtpl_br_C19_CG.json` | expert model 3 | Sequence + GTP + the CG template at C19. |
| `expert_inputs/atomtpl_br_C42_GC.json` | expert model 4 | Sequence + GTP + the GC template at C42. Also the template input that ran with the ITT-overfit checkpoint. |
| `expert_inputs/v8b_C46_r02.json`, `v8b_C17_r14.json` | expert models 2 and 5 | The atom-template input plus 11 stem-pin contacts and engulfment contacts (GTP atoms N9, C4, C5 to a random set of loop residues). Written by `expert/scripts/inputs/build_v8b_inputs.py` (originals `fleet_inputs/v8b/C46_r02.json`, `C17_r14.json`). |
| `fleet_specs/atomtpl_msaon.yaml` | expert model 3 | One checkpoint (ITT_contact), MSA on, atom template on, contacts off. |
| `fleet_specs/v8b_base.yaml` | expert models 2 and 5 | ITT_contact, MSA on, contacts on, atom template on. |
| `fleet_specs/itt_tpl_C42.yaml` | expert model 4 | The ITT-overfit C42 step-19 checkpoint, MSA on, atom template on. Written by `infer_tpl.sh` at run time; its `ckpt_dir` is replaced with a placeholder (the checkpoint is not released). |
| `itt_C42_motif/{seq.csv,coords_motif.csv}` | expert model 4 (training) | The overfit example: full sequence, heavy-atom coordinates of 20 pocket residues taken from our own earlier C42 atom-template prediction. No GTP coordinates. |

Absolute paths inside the copied JSON and YAML files are rewritten (atom templates to `../atom_templates/`); the
original paths are not included. Model 1 of the expert arm (MassiveFold) used no input of ours.
