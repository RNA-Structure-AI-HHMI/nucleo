# R2387 inputs

Sequence (43 nt): `GGUGCGUUGCUUCCGAUGACGGCACCUUAAAAACAAUAGGAGA`. Ligand: NAD+ (`CCD_NAD`).

These are the inputs of the base and server arms and of expert model 2. The material we hold for the expert arm
(TS820) lacks the inputs of its ITT models (1, 4, 5) and of model 3 (see `../expert/RECIPE.md`).

| file | used by | what it is, and where it came from |
|---|---|---|
| `bare_input_holo.json` | base, server (fleet pools) | Sequence + one `CCD_NAD`. The complex checkpoints (A1, A2) predict the NAD+; the RNA-only checkpoints (A3, A3-wildcard, A4) drop it and predict the RNA alone. `fleet_predict.py` attaches the MSA and template per checkpoint. |
| `msa/A.a3m` | all MSA-on runs of the base and server arms, expert model 2 | 161 homologs plus the query (43 columns). Output `R2387.afa` of an rMSA run (LSF job 151288863: blastn over RNAcentral and nt, then cmsearch rounds), converted T to U. All hits are NAD+-II (pnuC motif) family members. |
| `templates/A.templates.csv` | the template checkpoints A2 and A4 (base models 1-2, server model 2) | Two template slots, C1' coordinates only: slot 1 = 8HBA chain A (NAD+-bound), slot 2 = 8HB8 chain A (NMN-bound), both single-strand NAD+-II crystal constructs, all 43 positions filled. Cut by `stage_templates.py` from a KamiTBM search over a library built from the v341 training PDBs (temporal cutoff 2026-06-15; `single_predict_kamitbm.sh`). JohnTBM and a sequence / title search found the same family. |
| `specialist/atomtpl_contact_nad.json` | server model 4 | Sequence + NAD+ + conditioning: an atom template of the NAD+ pocket (`../atom_templates/nad_pocket_8hba.cif`; 9 pocket residues 5-7, 20-22, 33-35 plus the NAD+, 237 atoms matched at run time) and 13 contacts (9 RNA-to-NAD+ atom-wise contacts on the nicotinamide, 4 pseudoknot pairs 11-42, 12-41, 13-40, 14-39). Built by `server/scripts/build_specialist_inputs.py`. |
| `specialist/atomtpl_contact_nad_quartet.json` | server model 1 | As above, plus the four core-quartet residues (8, 15, 19, 38) in the atom template (`../atom_templates/nad_pocket_quartet_8hba.cif`, 324 atoms over 14 residue mappings at run time) and 3 quartet contacts (8-38, 8-15, 15-19); 16 contacts in all. Built by `server/scripts/build_specialist_inputs_quartet.py`. |
| `atom_templates/nad_pocket_8hba.cif`, `nad_pocket_quartet_8hba.cif` | server models 4 and 1; `nad_pocket_8hba.cif` also expert model 2 | Atom-level templates in the 8HBA frame, renumbered to R2387. Only residues whose base type is conserved between 8HBA and R2387 are included. Taken from the 8HBA entry of the v341 training set. |
| `fleet_specs/calibrated_20260424.yaml` (copy of the development repository's fleet spec) | base | The 5-checkpoint fleet, MSA on. Training-run paths in the `description` fields are shortened to repo-relative `output/...` paths. |
| `fleet_specs/calibrated_20260424_msa_both.yaml` | server models 2, 3, 5 | The same 5 checkpoints, each run with MSA on and off (10 effective checkpoints). |
| `fleet_specs/specialist_atomT_contact.yaml` | server models 1, 4; expert model 2 | One checkpoint, `RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999`, MSA on, C1' template off, contacts and atom template on. |
| `ligand/nad_template.pdb` | relax of every holo model (all three arms) | The NAD+ of 8HBA with CCD atom names. The relax scripts take bond orders and atom order from it, and `restore_nad_plddt.py` uses its atom order. The scripts expect it at `holo_relax/nad_template.pdb` in the campaign folder. |

The specialist JSONs' `atom_template_cif` paths are rewritten from absolute paths to `../atom_templates/`; the
original paths are not included.

Not included, because no held model used them: the 1-template CSV (8HBA only) and its 150-prediction pool, the
contact-only specialist input and the sequence-only `bare_input.json`. Also not included: the atom-template-only
specialist input JSON, which produced expert model 2 (its atom template is `atom_templates/nad_pocket_8hba.cif`).
