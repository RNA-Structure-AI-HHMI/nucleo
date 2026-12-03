# R2387 expert arm (TS820, DASLAB_AI_HHMI): recipe

We built this arm and formatted it on 2026-06-24 as the five-model file `R2387_DASLAB_HUMAN.pdb` (src:bb0694f6f5d6).
CASP holds models 1-5, and each equals the same model of that file line for line (atom names, coordinates and
B-factors, 967 atoms). We hold the arm's material as a curated extract of the campaign folder (assembled
2026-11-26): the final bundle, the build note and script, the relax launchers, inputs, atom templates, MSA, picks
and mechanism-score tables. The extract leaves out the prediction pools and the ITT checkpoints. The campaign
PROVENANCE and `target.md` say the AI_HHMI arm was not built; our build note and the held files show that it was.

## Code and environment

- PARTIAL: no gitstate survives for any run of this arm, so the commit of the checkout is not known.
- The relax launchers load site modules `cuda/12.8 gcc/12.3`, activate env `nucleo` and run from the repository
  root with the campaign folder as `$PROJ`.

## Checkpoints

- Model 2: `RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`, the atom template and
  contacts specialist (released as `specialists/atom_template_contacts.pt`), through
  `../inputs/fleet_specs/specialist_atomT_contact.yaml`.
- Models 1, 4 and 5: three checkpoints from the campaign's inference-time training folder `20260619_R2387_itt`,
  variants `combv3` (model 1), `v7` (model 4) and `combv5` (model 5). They are not released, and the extract does
  not include them. PARTIAL: the base checkpoint, training structure, step count and learning rate of each are not
  recorded in the material.
- Model 3: PARTIAL: not recorded.

## Inputs

- Model 2: sequence plus one `CCD_NAD`, MSA on (`../inputs/msa/A.a3m`), C1' template off, and the 8HBA NAD+ pocket
  atom template `../inputs/atom_templates/nad_pocket_8hba.cif` (residues 5-7, 20-22, 33-35 plus the NAD+) with no
  contacts. PARTIAL: the input JSON of this atom-template-only run is not in this release or in the extract.
- Models 1, 4 and 5: PARTIAL: the inputs and conditioning of the ITT predictions are not recorded.
- Model 3: PARTIAL: not recorded.

## Steps

1. **Model 2 prediction (2026-06-16).** The atom-template-only specialist pool (`fleet_outputs_spec_atomtpl`, seeds
   101, 202, 303, 5 samples each) produced seed 101, sample 3 (src:72d28360c0b9; the 2026-09-26 audit found it
   0.30 A C1' RMSD from held model 2). The server arm's first bundle of 06-16 ranked it first by
   `mechanism_score.py` (copy in `../base/scripts/`), as `ahs_rank_01`.
2. **Model 2 holo relax (2026-06-16).** We ran `relax_holo_nad_bb.py` (copy in `../base/scripts/`) on
   `holo_relax/ahs_rank_01_in.pdb`: amber14 + GBN2, NAD+ parametrised with GAFF, RNA backbone restrained at
   10 kcal/mol/A^2, bases free, NAD+ restrained at 3. The script strips the 5'-phosphate of residue 1 before the
   minimisation and writes B-factors of 0. The output carries an OpenMM stamp of 2026-06-16 and became bundle
   `rank02.pdb`. A 06-16 server-arm bundle file in the extract (`submitted/R2387_ahs.pdb`) holds the same relaxed
   model as its model 1 (0.01 A C1' from held model 2). PARTIAL: the launcher and iteration count of this relax are
   not in the material.
3. **ITT pools (2026-06-19 to 06-23).** The extract keeps the mechanism-score tables (written by
   `mechanism_score.py`) of eleven ITT variants. `combv3` has 15 predictions (seeds 101, 202, 303 x 5 samples, RNA
   pLDDT 92.3-92.7) and `v7` has 25 (seeds 101-505 x 5, RNA pLDDT 92.4-92.7); no table exists for `combv5`.
   PARTIAL: the ITT training and prediction commands are not in the material.
4. **ITT holo relax.** `scripts/run_holo_relax_itt_combv3.sh` (2026-06-19), `scripts/run_holo_relax_itt_combv5.sh`
   (2026-06-22) and `scripts/run_holo_relax_v7.sh` (2026-06-23) each run `relax_holo_nad_bb.py` with its default
   1000 iterations on `rank_01..05_in.pdb` of `20260619_R2387_itt/holo_relax_<variant>/`. Held model 1 comes from
   `combv3` rank 2, model 4 from `v7` rank 5 and model 5 from `combv5` rank 5 (OpenMM stamps 06-19, 06-23, 06-22).
   PARTIAL: no script records which pool predictions became each `rank_0N_in.pdb`, so the seed and sample of models
   1, 4 and 5 are unknown. PARTIAL: the extract does not include the arm's own copy of `relax_holo_nad_bb.py`;
   the copy in `../base/scripts/` is the campaign version of 2026-06-16.
5. **Bundle (2026-06-23).** We assembled `20260623_R2387_final_bundle/rank01..05.pdb`: `combv3` rank 2,
   the server pick of step 1, a file of unknown origin, `v7` rank 5 and `combv5` rank 5. `rank03.pdb` has the layout
   of a `fleet_predict.py` pick file (5'-phosphate with OP3, per-atom pLDDT B-factors, NAD+ with CCD atom names, no
   OpenMM stamp). We hand-picked the five models; the METHOD text says we ranked them by a mechanism-consistency
   score together with pLDDT. PARTIAL: the source run, seed, sample and relax of rank 3 are not recorded.
6. **Restore (2026-06-24).** Bundle ranks 1, 2, 4 and 5 lacked the 5'-phosphate and had B-factors of 0. Our
   agent session found each rank's pre-relax source by a chain-A coordinate search (the files named in steps 2
   and 4) and ran `restore_pdb_atoms_and_bfactors.py` (copy in `../base/scripts/`) against them: it
   re-inserts P, OP1, OP2 and OP3 of residue 1 with the pre-relax coordinates and copies the per-atom pLDDT
   B-factors, keyed on chain, residue and atom name. Rank 3 skipped this step. PARTIAL: the restore commands and
   their output files (session scratch) are not saved.
7. **Format (2026-06-24).** `scripts/build_r2387_human.py`: RNA chain `A` to `0`; NAD+ chain `B` to `1`, residue name
   `l01`, atom names relabelled to element plus counter (`P1`, `O1`, ...), the convention of the accepted server-arm
   files; NAD+ B-factors copied by position from the pre-relax files for ranks 1, 2, 4, 5 (44 atoms, element order
   checked); serials renumbered; `PARENT N/A`; a TER after the RNA and after the NAD+; three METHOD lines (text in
   the script); an AUTHOR line, replaced here by `<AUTHOR_CODE>`. The script stops if the atom layout differs across
   the five models. The build note records 967 atoms per model (923 RNA + 44 NAD+), no zero B-factors, OP3 present
   and the target sequence.
8. **Upload.** PARTIAL: the upload date is not recorded (human deadline 2026-06-29). CASP removed the AUTHOR and
   METHOD records from the held files.

## Checks on the held files

- RNA mean B-factor (pLDDT) 92.6, 83.0, 93.6, 92.6, 93.7 and NAD+ mean 81.4, 82.8, 83.0, 79.4, 88.6 for models 1-5.
- Shortest NAD+-RNA heavy-atom distance 2.39-2.59 A, with at most one pair under 2.5 A per model; residue 1 P-O5'
  1.54-1.66 A after the restore.

## Ligand-pose files

`submission/R2387LG820_1..5` come from the CASP ligand tarball. Each is the TS820 model's RNA block plus the NAD+ as
an RDKit MDL block, with the same coordinates as `R2387TS820_<k>` (checked). PARTIAL: no record describes building
or uploading them.

## Notes

- The launchers and the build script are copied with site paths replaced by `$NUCLEO_REPO`, the campaign folder by
  `projects/CAMPAIGN`, the session scratch folder by `<SCRATCH>` and the registration code by `<AUTHOR_CODE>`; the
  code is unchanged.
- `build_r2387_human.py` writes `R2387_DASLAB_human.pdb`; the file in the material is named `R2387_DASLAB_HUMAN.pdb`.
