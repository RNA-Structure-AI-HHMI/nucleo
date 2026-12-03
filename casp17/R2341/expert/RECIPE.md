# R2341 expert arm (TS820, DASLAB_AI_HHMI): recipe

This is an expert-guided rebuild of the AI_HHMI bundle (2026-05-31 to 06-01, in
`projects/CAMPAIGN/`).
- Models 1-4 are four 5-stem-loop (5-SL) predictions from distinct 3D basins of the RRE insert, reused from the
  automated pools.
- Model 5 is a new prediction forced into the documented 4-stem-loop (4-SL) alternative with a base-pair contact map
  and MSA off.

The first PROVENANCE (`projects/CAMPAIGN/`) says AI_HHMI equals the server bundle. CASP holds this
expert bundle as TS820, and the download wins.

## Code

- Recorded commit: `dev:31` (2026-06-01, branch `dev`; adds the campaign and the submission file).
  Campaign scripts are unchanged since then.
- At run time the last commit on that branch was `dev:32` (2026-05-31).
  - The slot 5 run used an uncommitted diff: temporary debug logging in `nucleo/model/modules/pairformer.py` to
    confirm that the contact map reached the model. It was reverted afterwards.
  - PARTIAL: the exact working tree at run time is not recorded.
- Environment: `nucleo`.
- Tools: Phenix 2.0-5936 (clashscore), x3dna-dssr (secondary structure), ViennaRNA (MFE check only, in a separate
  install).

## Checkpoints

- Models 1-4: `release_data/checkpoints/calibrated_20260424/{A1_complex_no_tpl,A3_rnaonly_no_tpl_wildcard,A4_rnaonly_tpl}.pt`
  (from the automated pools).
- Model 5: a checkpoint outside the fleet, which is not released.
  - It is `5999_ema_0.999.pt` from the chemmap-v2 ligand-conditioning fine-tune (run
    `complex_distill_finetune_ligand_conditioning_20260531_121145`, trained with `leak_contact_probability` 0.25).
  - It was symlinked as `protenix_base_default_v1.0.0.pt` and run with `--model.template_embedder.version
    per_modality`.
  - Not released.

## Steps

1. **Target analysis.** Sequence alignment against 8UO6 and against Rfam RF00036 established the construct:
   - residues 1-30 and 150-186 are the 8UO6 tRNA scaffold, an exact match;
   - residues 31-149 are the RRE 3' region (SL-III, SL-IV and SL-V);
   - the Rev-binding SL-II three-way junction is absent.

   The secondary structure was fixed as 5-SL. Four sources agree: the Rfam consensus, two recent papers' secondary
   structures, the ViennaRNA MFE and all 5 AlphaFold3 server models. The 4-SL (SL-III and SL-IV merged; an in-gel
   SHAPE result from 2015) was kept as the one hedge.
   - PARTIAL: the alignment and Rfam-projection scripts (`sequence_analysis/map_r2341.py`, `project_rfam.py`)
     informed the strategy but produced no model. They are not copied.
2. **Pool.** The pool has 285 Nucleo predictions:
   - the base/server fleet pool (150, template 8UO6);
   - server pool 2 (60, four SL-II templates);
   - a top-75-by-pLDDT set from Nucleo variants trained elsewhere (shared by collaborators; none was picked).

   The 5 AlphaFold3 server models were added for clustering only; none was picked.
3. **Triage.** Every pool structure was scored in four ways:
   - Phenix clashscore, an LSF fan-out of 10 shards: `scripts/lsf/submit_phenix.sh`, `scripts/lsf/single_phenix.sh`,
     `scripts/clash/run_phenix_shard.py`, `scripts/clash/merge_phenix.py` (`run_phenix_pools.py` is the serial
     version);
   - DSSR dot-bracket: `scripts/sequence_analysis/run_dssr_pools.py`;
   - fold class and base-pair F1 against the 5-SL and 4-SL references: `scripts/classify_folds.py`,
     `scripts/compute_f1_folds.py`;
   - confidence.

   `scripts/build_master_table.py` joins these. `scripts/other_methods_af3.py` adds the AF3 rows. Result: 284 of 285
   are 5-SL and none is 4-SL.
4. **Clustering.** `scripts/cluster_5sl.py` (run by `scripts/lsf/single_cluster.sh`) clusters the 289 5-SL
   structures (284 Nucleo + 5 AF3).
   - Metric: pairwise Kabsch C1' RMSD over the insert only (residues 31-149); average linkage, 10 A cutoff.
   - Result: 118 basins, 9 of them with 5 or more members.
5. **Models 1-4.** Four basins were chosen: 87 (n=14), 69 (n=8), 39 (n=6) and 53 (n=31, the most populated).
   - In each basin the lowest-gPDE member was taken.
   - The four are 21.5-27.7 A apart on the insert and come from four distinct checkpoint variants.
   - The bundle is ordered by gPDE.
   - PARTIAL: choosing the basins, to balance confidence, population and spread, was a manual decision. The picks are
     hard-coded as P1-P4 in `scripts/lsf/single_openmm.sh`.
   - `select_5sl_v2.py` and `selection_5sl_top4.tsv`, which PROVENANCE cites as the selection record, list a
     different, earlier set and are not copied (audit correction).
6. **Model 5 input.** `scripts/build_slot5_contacts.py` takes the base pairs of relaxed model 1 from DSSR. It keeps
   every pair outside residues 58-112 and replaces that region with a greedy combined SL-III/IV hairpin.
   - Result: 57 contact pairs in `inputs/contacts_4SL/input_contacts_4SL.json`, with the reference dot-bracket in
     `R2341_4SL.dbn`.
7. **Model 5 run.** `scripts/lsf/single_predict_slot5.sh`, with `USE_MSA=False` (LSF job 150351340), runs
   `predict_rna.py` with these flags:
   - `--data.template.enable_contact True`, with 3D, 2D, 1D and atom templates off;
   - `--model.template_embedder.version per_modality`, `--load_strict False`, torch triangle kernels;
   - seeds 101, 202, 303; `N_sample` 5.

   About the flags:
   - The script passes `--inference_dropout True`. That flag was a no-op before 2026-10-16, so no dropout was
     applied; a re-run drops it.
   - `--model_name` was a registered architecture name, so by the recycle rule this run used 10 recycles.
     PARTIAL: the count is not logged.
   - A matched MSA-on run (job 150351355) adopted the 4-SL in 1 of 15 samples (median obedience 74%). The MSA-off
     run adopted it in 15 of 15 (median 100%, C1'-C1' within 12 A). The MSA-on run is not shipped.
8. **Model 5 pick.** The pick is MSA-off seed 101, sample 0: the highest pLDDT (67.2) in the dominant 4-SL basin,
   with 100% contact obedience.
   - PARTIAL: the 4-SL clustering script (`cluster_4sl.py`) and the obedience computation are named in the notebook
     but are not on disk.
9. **Relax.** `scripts/lsf/single_openmm.sh` (models 1-4, job 150351302) and `scripts/lsf/single_openmm_slot5.sh`
   (model 5, job 150351376) run `scripts/run_openmm_variant.py`: amber14-all, unrestrained, max_iter 100, model
   family v1. Then `scripts/restore_pdb_atoms_and_bfactors.py` restores the 5' phosphate and pLDDT B-factors.
   - OpenMM was kept on all 5: clashscore 0.00-0.17 after relax, against a raw 13-19 for models 1-4.
   - PARTIAL: the relaxed clashscores are as recorded in PROVENANCE. No per-rank arbitration table for this arm is on
     disk.
10. **Formatting.** `scripts/build_casp_submission.py` was run on the relaxed slots in the order 1, 3, 4, 2, 5. The
    output is `projects/CAMPAIGN/submissions/casp_upload/R2341_DASLAB_AI_HHMI.pdb`.
    - Its models equal `submission/R2341TS820_1..5` atom line for atom line (checked; the audit agrees).
    - It is not copied: it is a multi-model file with the registration code in its header.
    - PARTIAL: the exact command line was not saved.
