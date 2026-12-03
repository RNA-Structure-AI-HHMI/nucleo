# R2352 expert arm (TS820, DASLAB_AI_HHMI): recipe

CASP holds models 1-5 (`submission/R2352TS820_1..5`). Each one has the same atoms, coordinates and B-factors as
MODEL k of our local bundle `submission_corrected/R2352_DASLAB_corrected.pdb` (built and uploaded 2026-06-09) and
as the per-model files listed in `models.tsv` (checked again for this record). The local bundle is not copied:
it is one multi-model file, not byte-identical to the per-model files CASP holds, and its header carries our
registration line.

The records name other bundles as the TS820 submission at various points: the first-day copy of the server
bundle (`20260527_CASP17_R2352/submissions/casp_upload/R2352_DASLAB_AI_HHMI.pdb`), `submission_top5_initial/`
and `submission_with_hedge/` (recorded as uploaded first; CASP keeps only the last upload, so this cannot be
checked). CASP holds none of them as TS820. The download wins.

All five models are Nucleo. The MassiveFold (AlphaFold3) model of the earlier bundles was removed.

## Code

- No single commit produced this arm. The bundle, its scripts and the analysis were committed afterwards in
  `dev:37` (2026-06-11, branch `dev`).
- Models 3 and 4 (the diverse MSA-on fleet pool, 2026-06-04): PARTIAL: the HEAD at run time is not recorded. The
  pool folder's last GITSTATE line is `dev:40` (2026-06-02, branch `dev`), written for an
  earlier wave.
- Models 1, 2, 5 (2026-06-08): HEAD `dev:41` on branch `dev` (the permutation sweep's GITSTATE
  line). It contains the ITT code (`dev:38`, the `itt_motif` train set). PARTIAL: whether the working
  tree had uncommitted changes is not recorded.
- Env `nucleo` for inference, ITT and OpenMM. PARTIAL: the env of the review relax is not recorded.

## Checkpoints

- `release_data/checkpoints/calibrated_20260424/A1_complex_no_tpl.pt` (model 3) and
  `A3_rnaonly_no_tpl_wildcard.pt` (model 4), through the fleet spec `inputs/fleet_spec/f0424_msaon_notpl.yaml`
  (all five calibrated checkpoints, MSA on, templates off).
- `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`:
  the atom-template / contact checkpoint (v341_3cond, template leak p 0.95, step 23999, EMA). Model 2 used it
  directly; the permutation jobs loaded it from its training folder as `23999_ema_0.999.pt` (same size; the
  launcher records the same md5). Models 1 and 5 start from the release copy.
- ITT checkpoints (not released, 4.5 GB each, in the campaign folder):
  `itt_B_atomckpt_lr3e-4_20260608_120659/checkpoints/14.pt` (model 1) and
  `itt_B_atom_s40_20260608_195613/checkpoints/19.pt` (model 5).

## Shared inputs

- Sequence: `inputs/bare_input.json` (389 nt).
- MSA (models 2, 3, 4): the same 4,508-sequence rMSA as the base arm (the expert folder's `A.a3m` has the same
  md5 as `inputs/R2352_A.a3m`). Models 1 and 5 use no MSA.
- Receptor reference: 9K9G, a public cryo-EM structure (released 2026-04-22, before the target) of the Anabaena
  pre-tRNA(Leu) group I intron, which carries an IC3 tetraloop receptor in its native context. It is not the R2352
  structure. 9K9G has two GAAA tetraloop / receptor contacts; the one that matches R2352's receptor sequence and
  is docked (loop 56-59, receptor 206-212 / 221-225, 4.1 A minimum C1' distance) was chosen by geometry and
  sequence. Residue map target -> 9K9G, checked by base identity (16/16): loop 129-132 -> 56-59, receptor
  201-207 -> 206-212, 227-231 -> 221-225. `inputs/expert/9K9G_motif.cif` is the 24-residue crop used
  (`scripts/itt/crop_motif_cif.py`).

## Steps, in order

### A. Native pool (models 3 and 4)

1. Inference. `scripts/native_pool/single_diverse.sh` -> `single_fleet_expert.sh` (job 150479851, H200,
   2026-06-04): `fleet_predict.py --fleet_spec f0424_msaon_notpl.yaml --n_sample 8 --seeds 404,505,606 --top_n 8
   --max_per_ckpt 8 --rank_by plddt --postprocess none`, RNA-only input with the MSA. Per-checkpoint JSONs of the
   two held models: `inputs/expert/native_pool/` (paths cut to file names). 120 predictions.
   - `--inference_dropout True` (fleet_predict default then) was a no-op. A re-run drops the flag (refused since
     2026-10-24).
   - The checkpoint id as `--model_name` meant 4 recycles. A matching re-run passes `--model.N_cycle 4`.

### B. Permutation sweep with the corrected 9K9G motif (model 2)

2. Inputs. `scripts/perm/make_permutation_inputs.py` wrote 8 JSONs (MSA x token template x atom template, on/off;
   `inputs/expert/perm/cells.tsv`). The held cell is `R2352_msa1_tok1_atom0.json` (MSA on, the 9K9G motif as
   token template through `template_residue_map`, no atom-template entry).
3. Inference. `scripts/perm/submit_permutations.sh` -> `single_perm.sh`, one job per cell (jobs
   150882924-150882931): `runner/predict_rna.py --model_name 23999_ema_0.999 --seeds 101,202,303
   --sample_diffusion.N_step 200 --sample_diffusion.N_sample 8 --max_atom_templates 3 --use_msa True
   --data.template.enable_3D True --data.template.enable_atom_template True
   --data.template.atom_template_inject_mode both --inference_dropout True --load_strict False` (contact, 2D, 1D
   off). 24 predictions per cell, 192 in all.
   - `--inference_dropout True` was a no-op at the time. A re-run drops the flag.
   - A checkpoint id as `--model_name` meant 4 recycles.

### C. Inference-time training on the 9K9G motif (model 1)

4. Supervision. `scripts/itt/build_corrected_motif.py` wrote `inputs/expert/itt/seq.csv` and `coords_motif.csv`
   (the 16 mapped 9K9G residues, all heavy atoms); `scripts/itt/make_infer_jsons.py` wrote
   `inputs/expert/itt/infer.json` (sequence only).
5. Training. `scripts/itt/submit_itt.sh` -> `train_itt.sh`, six jobs (150882857-150882862, 2026-06-08 12:06).
   Model 1 comes from candidate B: the atom-template checkpoint with no atom-template input during training.
   `runner/train_rna.py --model_name protenix_base_default_v1.0.0 --load_params_only true --load_strict false
   --lr_scheduler constant --lr 3e-4 --warmup_steps 1 --max_steps 20 --checkpoint_interval 5
   --loss.weight.alpha_diffusion 4.0` (smooth lDDT, distogram, confidence weights 0), train set
   `itt_motif` only, crop 1024, EMA off, MSA / token template / atom template / chemical mapping off
   (job 150882858). Checkpoints at steps 4, 9, 14, 19.
6. Inference. `scripts/itt/submit_infer.sh` -> `infer_itt.sh` (job 150883001): steps 9, 14, 19;
   `--seeds 101,202 --sample_diffusion.N_sample 3 --inference_dropout False --use_msa False` and every template
   channel off. The step number as `--model_name` meant 4 recycles. 144 ITT predictions over all candidates.

### D. Scoring, review package, first bundles

7. Scoring. `scripts/select/make_candidate_table.py` scored all 456 predictions (ITT, permutation, native) with
   `scripts/select/screen_register.py`: all-atom receptor RMSD and docking-register RMSD to 9K9G after receptor
   superposition (a 1-bp register shift reads about 5.5 A; checked on deliberate offsets), and backbone breaks.
   Every native was already within 1.5-2.2 A, so the register was already right; ITT tightened it to 1.0-1.1 A.
8. Review set. `scripts/select/select_candidates.py` took 10 break-free picks: the 3 best ITT families
   (sequence-only, register <= 1.5 A), the best native per checkpoint (4), and the best permutation cell (3).
   The atom-template-input cells were left out (they degraded). The 10 were OpenMM-relaxed (openmm_only, v1, 100
   iterations) and restored (5'-phosphate, pLDDT B-factors) into `review/restored/`;
   `scripts/select/build_review_metrics.py` added DSSR receptor-pair recall, docking pairs and gPDE. PARTIAL:
   the relax and restore commands are not recorded; `scripts/relax_and_build/` holds the campaign's copies of
   `run_openmm_variant.py` and `restore_pdb_atoms_and_bfactors.py` (every campaign copy on disk is byte-identical).
9. Two earlier bundles (not held): `submission_top5_initial/` (one ITT, one native, one permutation model, one
   MassiveFold model, a second ITT) after the first review, then `submission_with_hedge/` with an 11ntR-register
   hedge in place of the permutation model.

### E. Register hedge in the wild-type 11-nt receptor register (model 5)

10. Template. `scripts/hedge_itt/build_alt_register.py` mapped the wild-type Tetrahymena loop and 11-nt receptor
    from the public structure 9CBU onto R2352 (loop 129-132 -> 150-153; receptor 201, 202, 204-207 -> 222-227 and
    227-231 -> 247-251; R2352 203 is the IC3 insertion and is left out), superposed on the receptor of a native
    prediction. Output `inputs/expert/hedge_itt/template_11ntR_register.pdb`; the loop sits 4.3 A from the IC3
    dock. The user checked the template visually before training.
11. Supervision. `inputs/expert/hedge_itt/coords_motif.csv`: backbone atoms only for the 15 residues (bases
    masked, so the sequence difference does not matter), plus `seq.csv` and `infer.json`. PARTIAL: the command
    that converted the template PDB to this CSV is not recorded.
12. Training. `scripts/hedge_itt/train_itt.sh` (job 150888360, `B_atom_s40`): the same recipe as step 5 from the
    same base checkpoint, lr 3e-4, 40 steps, checkpoints every 5. PARTIAL: the submit script is not on disk; the
    log header gives the checkpoint, lr and step count.
13. Inference. `scripts/hedge_itt/infer_itt.sh` (job 150888370): steps 19, 29, 39; `--seeds 101,202
    --sample_diffusion.N_sample 4`, sequence only, every template channel off, `--inference_dropout False`.
    `scripts/hedge_itt/score_register.py` classified each prediction as 11ntR or IC3 by loop RMSD to the two
    registers: 81 of 96 hedge predictions (over the four hedge runs) took the 11ntR register.
14. Re-pick for the global fold. After the expert's global-fold comment (section F), five 11ntR predictions were
    re-mined for both the alternative register and an intact fold, relaxed (OpenMM, v1) and restored into
    `alt_register_hedge/hedge_globalfold/`. h1 (B_atom_s40 step 19, seed 101 sample 3; matched by md5 to the raw
    file) is model 5. PARTIAL: the re-mining and relax commands are not recorded. The record calls it "lr 3e-4,
    step 19" without naming the 40-step run; the md5 match does.

### F. Final bundle

15. Global-fold gate. Every candidate was checked for the long-range kissing loop (residues 56-60 with 326-330,
    at least 3 of 5 antiparallel pairs, base-edge atoms < 3.5 A) and for TM-score to the apo wild-type
    ribozyme 7EZ0 (`USalign model.pdb 7EZ0_rna.pdb -mol RNA`, gate about 0.95). PARTIAL: the scripts for both
    checks are not on disk; the numbers come from `submission_corrected/PROVENANCE.md`.
16. Selection. The earlier top ITT model (A_fleet, register 1.02 A) had the kissing loop open (0/5, TM 0.888) and
    the MassiveFold model had TM 0.884; both were dropped. The final five: the best-register clean ITT model
    (ITT_2, TM 0.947, kept although just under 0.95 and flagged to the expert), the permutation model PERM_1
    (0.964), two natives NATIVE_3 (0.966) and NATIVE_2 (0.954), and the re-picked hedge h1 (0.950). All five
    form the kissing loop (4/5).
17. Formatting. `scripts/relax_and_build/build_casp_submission.py` (the copy from an earlier CASP17 campaign; same file as
    the base and server copies) with `scripts/relax_and_build/method.txt` wrote the 5-model bundle (chain `0`,
    8,327 atoms per model, 5'-phosphate, pLDDT in B-factor), uploaded 2026-06-09. PARTIAL: the command line is
    not recorded; the registration argument is left out here.
18. QA recorded: 0 backbone breaks and 0 clashes in all five. PARTIAL: no Phenix clashscore is recorded for the
    final five, and the expert's approval of this exact set before upload is not recorded (it was sent for
    re-review and uploaded the same day).

## Notes

- The campaign docs say the fleet checkpoint with sequence-only ITT wins on this target. That holds for the
  register score (ITT_1, A_fleet), but that model failed the global-fold gate. The held ITT model comes from the
  atom-template checkpoint (candidate B).
- Model 2's JSON has no atom-template entry, although the job set `enable_atom_template True`; in effect it is
  conditioned only on the token template and the MSA.
