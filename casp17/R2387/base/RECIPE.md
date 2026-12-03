# R2387 base arm (TS488, DASLAB_HHMI_BASE): recipe

The frozen automated policy: one run of the `calibrated_20260424` fleet (MSA on, two NAD+-II C1' templates, NAD+
given to every checkpoint), the top 5 by pLDDT with one pick per checkpoint, OpenMM relax of the RNA, then a holo
relax of the two models that carry NAD+. A mixed bundle: models 1 and 3 are RNA + NAD+ (967 atoms), models 2, 4, 5
are RNA only (923 atoms); CASP accepted it. Built 2026-06-16 in `projects/CAMPAIGN/`.

## Code

- Inference commit `dev:52` (branch `dev`), from the `gitstate.txt` the fleet script wrote at launch.
- Campaign commit `dev:53` (same branch): the scripts, inputs and bundles. Later commits changed only notes and one
  comment in `build_specialist_inputs.py`.
- Environments: `nucleo` (inference, OpenMM, formatting), `nucleo_openmm` (GAFF holo relax), Phenix 2.0
  (clashscores). site modules `cuda/12.8 gcc/12.3`, `A100`, bf16.
- Checkpoints: `release_data/checkpoints/calibrated_20260424/{A1_complex_no_tpl,A2_complex_tpl,A3_rnaonly_no_tpl,A3_rnaonly_no_tpl_wildcard,A4_rnaonly_tpl}.pt`.

## Steps

1. **Inputs.**
   - MSA: rMSA job 151288863; its `R2387.afa` converted T to U into `inputs/msa/A.a3m` (162 sequences).
     PARTIAL: the rMSA launch command and the T-to-U conversion are not saved as scripts.
   - Templates: `scripts/single_predict_kamitbm.sh` builds a KamiTBM library from the v341 training set
     (`scripts/build_v341_kamitbm_library.py`, temporal cutoff 2026-06-15) and runs the repo's
     `scripts/kamitbm_search.py`. `scripts/stage_templates.py --templates 8hba_A,8hb8_A` (the two single-strand
     NAD+-II parents found by the workflow's template search) then wrote `inputs/templates/A.templates.csv` (slot 1
     8HBA_A, slot 2 8HB8_A).
2. **Pool (75 predictions).** `scripts/submit_all.sh` submits `scripts/single_fleet.sh` (job 151289292), which runs
   `fleet_predict.py`:
   - fleet spec `inputs/fleet_specs/calibrated_20260424.yaml` (5 checkpoints, MSA on);
   - input `inputs/bare_input_holo.json` (RNA + `CCD_NAD`), MSA and template CSV from `fleet_inputs/R2387/`;
   - seeds 101, 202, 303; `N_sample` 5; `--top_n 5 --rank_by plddt --max_per_ckpt 1 --postprocess none`.
   - `fleet_predict.py` passed `--inference_dropout True` to `predict_rna.py` by default. That flag was a no-op
     before 2026-10-16, so no dropout was applied; a re-run drops it.
   - The checkpoint id was passed as `--model_name`, so the runs used 4 recycles, not 10 (`num_recycles: 4` in the
     confidence summaries).
   - The same `submit_all.sh` launched the server arm's pools (see `../server/RECIPE.md`).
3. **Scoring.** `scripts/mechanism_score.py` scored all 420 pool predictions (pseudoknot, A-tract triplex, P1,
   NAD+ pocket, chain breaks) into `analysis/mechanism_score.tsv`. The base rule uses only its `plddt_rna` column.
4. **Selection.** `scripts/select_top5.py` (`select_base`): from the base pool only, the highest-`plddt_rna`
   prediction of each checkpoint, ranked by `plddt_rna`. No validity gate. Result: A2 s202/0, A4 s101/0, A1 s303/0,
   A3-wildcard s303/3, A3 s101/0 (`models.tsv`).
   - PARTIAL: the copied `select_top5.py` is the later version (it adds the server arm's quartet gate). `select_base`
     is the frozen rule; the first run's version was not committed separately.
5. **RNA relax.** The picks were copied without HETATM lines into `openmm/base/rna_only_inputs/`.
   `scripts/run_openmm_submission.sh` (job 151289305) runs `scripts/run_openmm_variant.py --variant openmm_only
   --model-family v1`: OpenMM amber14-all, unrestrained, 100 iterations.
   - `scripts/restore_pdb_atoms_and_bfactors.py` restored the 5'-phosphate and pLDDT B-factors into
     `openmm/base_full/rank_0N_pdb.openmm.pdb`.
   - PARTIAL: the staging copy and the restore loop ran in the agent session; no script records them.
6. **Clash arbitration.** `scripts/run_clash_arbitrate.sh` runs `scripts/clash_arbitrate.py` (Phenix clashscore,
   raw vs relaxed RNA). The relaxed model won all five ranks (raw 5.8-44.8, relaxed 0.0-0.7).
7. **Holo relax (models 1 and 3).** The workflow's OpenMM step relaxed the RNA without the NAD+, so the predicted
   NAD+ still clashed with it (on the five v1 server models, full-complex Phenix clashscores were 34-50 against 1.4
   for the RNA alone). We fixed the step and re-ran it: `scripts/relax_holo_nad_bb.py` (env `nucleo_openmm`) relaxed
   each holo model as a complex: input = the relaxed RNA plus the raw predicted NAD+
   (`holo_relax/base_rank_0{1,3}_in.pdb`); NAD+ parametrised with GAFF from its SMILES, bond orders from
   `inputs/ligand/nad_template.pdb`; amber14 + GBN2 implicit solvent; RNA backbone restrained at 10 kcal/mol/A^2,
   bases free, NAD+ restrained at 3 kcal/mol/A^2. After this, NAD+-RNA heavy-atom overlaps below 2.0 A were 0 in
   both models.
   - The RNA of each holo output, with the 5'-phosphate and pLDDT restored, went to `rebuild/base/rank_0{1,3}_rna.pdb`;
     ranks 2, 4, 5 kept their step 5 files.
   - PARTIAL: the batch driver (iteration count; the notes say 3000) and the rebuild step are not saved.
8. **Formatting.**
   - `scripts/build_casp_submission.py` wrote the RNA-only TS file (chain `0`, 5 models, METHOD from
     `scripts/method_base.txt`).
   - `scripts/add_nad_to_ts.py` added the relaxed NAD+ to models 1 and 3 only: chain `1`, residue name `l01`,
     prime-free names (element + counter).
   - `scripts/restore_nad_plddt.py` (default mode, tag `base`) wrote each NAD+ atom's predicted pLDDT into its
     B-factor (the holo relax had set them to 0). The pre-restore file is kept as
     `submissions/casp_upload/.bak_pre_nadplddt/R2387_base.pdb`.
   - The local file `projects/CAMPAIGN/submissions/casp_upload/R2387_base.pdb` equals
     `submission/R2387TS488_1..5` atom line for atom line (checked; the audit agrees). It is not copied: it is a
     multi-model file with the registration code in its header.

## Notes

- The core quartet U8-G15-A19-A38 (see `../README.md`) was found after this bundle was built. By the campaign's
  DSSR check, models 2 and 5 form it; models 1 and 4 keep the U8-A38 anchor pair but not the full quartet; model 3
  has the U8-A36 mispair. The base arm was left frozen.
- CASP holds no ligand-pose (LG) file for TS488 on R2387. It holds LG files for the server and expert groups (see
  their recipes).
