# R2350 expert arm (TS820, DASLAB_AI_HHMI)

A hand-built hedge, made with an expert reviewer between 2026-06-06 and 2026-06-08. Models 1-3 keep the confident
register, in which U229 pairs inside the J6-6a receptor. Models 4-5 bulge U229 out, as chemical probing suggests.
Model 2 is not a Nucleo model: it is an AlphaFold3 prediction from MassiveFold.

## Code

- Commit `dev:36` (branch `dev`; also on `dev`) holds the final
  bundle. Commit `dev:37` holds the campaign's scripts, analysis and supervision data.
- Its parent `dev:38` commits the code these runs needed:
  - the `itt_motif` training set used for ITT;
  - the atom-template inference fix, which reshapes the flat atom template to (slots, atoms, 3), motif in slot 0.
- PARTIAL: the runs (2026-06-06 to 06-07) came before that commit. They used this code uncommitted, on top of
  `dev:39` (branch `dev`); the sweep's `GITSTATE.txt` records only `dev:39`.
- The ITT runs were made in a folder that was later moved into `20260606_R2350_corrected/`. The project paths in
  `scripts/itt/*.sh` were rewritten after the move; the logs show the old paths.

## Checkpoints

- `release_data/checkpoints/calibrated_20260424/A1_complex_no_tpl.pt` (model 1), `A4_rnaonly_tpl.pt` (model 3).
- The atom-template checkpoint, used directly for model 5 and as the ITT starting point for model 4:
  - `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`,
    md5 `0e068e9373460a1fe534b70b863ccda1`;
  - the runs loaded the identical training output `23999_ema_0.999.pt`;
  - it was fine-tuned from Protenix base with MSA, token templates, contacts and atom templates (atom-template
    leak 0.95), architecture `protenix_base_default_v1.0.0`, `max_atom_templates 3`;
  - it is not part of the fleet; it is released as the atom template and contacts specialist.
- The ITT checkpoint for model 4, `C_atomtpl_lr3e-4` step 19 (`19.pt`), is target-specific and is not released.
- Every predict_rna run here passed a checkpoint id as `--model_name`, which at the time gave 4 recycles, not 10.

## Reference geometry

- The receptor reference is a published 2018 Rosetta stepwise Monte Carlo (SWM) model of the C7.2
  tetraloop-receptor. It is a prediction, not an experimental structure. It is shipped as
  `inputs/expert/atom_template/swm_c72.cif`.
- `scripts/atom_template/corrected_correspondence.py` holds the residue map, verified by base identity:
  - loop 129-132 -> SWM 150-153;
  - receptor strand 1 203-209 -> 224-230;
  - strand 2 227-231 -> 247-251.
- An earlier hard-coded map had strand 1 shifted by +2. It made the fleet models look wrong at the receptor and a
  grafted model look right. Every score below uses the corrected map.

## Steps

1. **Fleet pools.** These are the base and server fleet runs (`scripts/fleet/`; see `../base/RECIPE.md` and
   `../server/RECIPE.md`): MSA `inputs/R2350_A.a3m`, JohnTBM templates `inputs/A.templates.csv`, 5 samples x seeds
   101,202,303, `--inference_dropout True` (a no-op before 2026-10-16; drop it on a re-run).
2. **Re-score the pools.** `scripts/atom_template/screen_u229_bulge.py` scored every fleet prediction:
   - all-atom loop+receptor RMSD to the SWM model;
   - DSSR recall of the 6 receptor pairs, run one file at a time (batched DSSR returns empty output);
   - the U229 pairing state and U229 N3 solvent accessibility (the bulge gate).
3. **Model 1.** The highest-pLDDT fleet model: A1_complex_no_tpl, MSA on, seed 303 sample 2. It is the same raw
   prediction as base model 1, relaxed in a separate run. It scores 5/6 receptor pairs, with U229 paired.
4. **Model 3.** The most diverse receptor-correct fleet model: A4_rnaonly_tpl, MSA off, seed 101 sample 3, about
   2.1 A C1' from model 1. It was chosen on a gPDE vs RMSD-to-model-1 view of the pool. PARTIAL: the script that
   wrote `outputs/diversity_data.tsv` is not identified.
5. **Model 2 (AlphaFold3, not Nucleo).**
   - The expert reviewer supplied MassiveFold AlphaFold3 runs of the same construct: 8,040 models over the
     MSA / template ablations.
   - We re-scored them with the corrected map and took the one with the highest AF3 ranking_score:
     `Model_10_af3_woPaired_woTemplates_af3_seed_742034_sample_1_pred_816.cif` (0.71, 6/6 receptor pairs).
   - It was converted to PDB with the Nucleo atom order and shipped unrelaxed.
   - PARTIAL: the conversion and the re-scoring commands are not saved (re-scoring lists:
     `R2350_rescore/top.txt` and `SELECTED_MF.txt`).
6. **Model 5 (atom-template conditioning).**
   - `scripts/atom_template/build_permutation_inputs.py` wrote 8 cell JSONs: MSA x token template x atom template,
     all carrying the SWM motif.
   - `scripts/atom_template/submit_permutations.sh` -> `single_perm.sh` ran `runner/predict_rna.py` on the
     atom-template checkpoint: `--max_atom_templates 3`, `--data.template.atom_template_inject_mode both`,
     `--sample_diffusion.N_step 200`, 3 seeds x 8 samples per cell. `--inference_dropout True` was passed (a no-op
     then).
   - Only atom-template-on cells bulged U229. From the `scripts/atom_template/screen_perm.py` screen, 6 finalists
     that were receptor-correct with U229 bulged were staged (`atom_template/bulged_relax/manifest.json`).
   - `scripts/relax_and_build/relax_bulged.sh` relaxed and restored them; `score_bulged_relaxed.py` re-scored them.
   - Model 5 is finalist `rank_4`: cell `R2350_msa1_tok0_atom1` (MSA on, no token template, atom template on), seed
     303 sample 2. Input: `inputs/expert/atom_template/R2350_msa1_tok0_atom1.json`. Its MSA, a byte-identical copy
     of `R2350_A.a3m` in the expert folder, is called `A.a3m` there.
   - It was picked for a milder bulge than model 4 (N3 SASA 13 vs 19). OpenMM reported success but did not move
     this model (0.0001 A): the held model is effectively the raw prediction.
7. **Model 4 (inference-time training, ITT).**
   - `scripts/itt/build_corrected_motif.py` wrote `inputs/expert/itt/{seq.csv,coords_motif.csv}`: SWM atoms for the
     16 loop and receptor residues, base identity 16/16; all other residues are unsupervised.
   - `scripts/itt/submit_itt.sh` -> `train_itt.sh` ran `runner/train_rna.py` on `itt_motif`. Six candidates:
     - starting checkpoint: fleet A1, or the atom-template checkpoint with or without atom-template input;
     - lr 3e-4 or 1e-4, constant schedule, 20 steps, a checkpoint every 5;
     - `--loss.weight.alpha_diffusion 4.0`, every other loss at 0; MSA, token templates and chemmap off;
       `--ema_decay -1`.
   - The winner, `C_atomtpl_lr3e-4`, started from the atom-template checkpoint, with the motif leaked as atom-template
     input (`leak_atom_template_probability 1.0`, `atom_template_reveal_all true`, inject mode both).
   - `scripts/itt/submit_infer.sh` -> `infer_itt.sh` ran `predict_rna.py` at steps 9/14/19, seeds 101,202, 3 samples,
     MSA off, `--inference_dropout False`, with the SWM atom-template input (`inputs/expert/itt/infer_atomtpl.json`).
   - `scripts/itt/score_itt.py` ranked the samples. Model 4 is step 19, seed 202, sample 0:
     - receptor RMSD 0.71 A to the SWM model;
     - U229 bulged (N3 SASA 18.9), 6/6 receptor pairs.
8. **Relax.** OpenMM amber14-all, unrestrained, 100 iterations (`run_openmm_variant.py --variant openmm_only
   --model-family v1`; `relax_bulged.sh` uses env `nucleo_openmm`), then `restore_pdb_atoms_and_bfactors.py`. This was done for models 1,
   3 and 4; model 2 was not relaxed, and model 5 was not moved (step 6).
   - PARTIAL: the commands for models 1 and 3 (`build/`) and model 4 (`expert_review/relaxed/`) are not saved.
     `openmm_variant_results.json` in each folder shows `run_openmm_variant.py` ran with no error.
9. **Format.** `scripts/relax_and_build/build_casp_submission.py`:
   - inputs `submission_final/build/m1_native, m2_af3, m3_diverse, m4_itt, m5_rank4`;
   - METHOD text `scripts/relax_and_build/method.txt`;
   - chain `0`, 5 models, 8,325 atoms each.
   Built on 2026-06-08 as `submission_final/R2350_DASLAB_final.pdb`. CASP holds it as `submission/R2350TS820_1..5`.

## Checks and corrections

- Each held model equals the matching `submission_final/build/m*.pdb` file exactly.
- The local bundle is not copied: its AUTHOR and METHOD header lines make it differ from the held files.
- Not held by CASP:
  - three earlier corrected bundles (`submission/`, `submission_06062026/`, `submission_hedge/`);
  - the two pre-correction expert bundles (06-02, 06-05).
  Several campaign notes call one of these the submission; the download shows `submission_final` was held.
- The final PROVENANCE says model 5 was relaxed. It was not moved (see step 6).
