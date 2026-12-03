# R2353 base arm (TS488, DASLAB_HHMI_BASE): recipe

The frozen-policy automated pipeline: the 5-checkpoint calibrated fleet with the MSA and JohnTBM templates,
top 5 by pLDDT (one per checkpoint), OpenMM relax with per-rank clash arbitration. All five models are Nucleo
predictions.

CASP holds models 1-5 (`submission/R2353TS488_1..5`). Their ATOM records are identical to MODEL 1-5 of our
local bundle `submissions/casp_upload/R2353_DASLAB_HHMI_BASE.pdb` and to `openmm/base_full/rank_0k_pdb.openmm.pdb`
(checked again for this record). The local bundle is not copied: it is not byte-identical to the per-model files
CASP holds, and its header carries our registration line.

## Code

- Commit `dev:42` (branch `dev`), tag `casp17-r2353-final` (on the hash back-fill `dev:43`).
- The run (2026-05-28 17:27) came before that commit. `dev:42` adds only project files on top of its parent
  `dev:44`, so the code that ran is `dev:44`. PARTIAL: uncommitted changes in the working tree at run time
  are not recorded.
- Env `nucleo`. OpenMM runs through `runner/postprocess.py`, which calls the `nucleo_openmm` worker env.

## Checkpoints

`release_data/checkpoints/calibrated_20260424/{A1_complex_no_tpl,A2_complex_tpl,A3_rnaonly_no_tpl,A3_rnaonly_no_tpl_wildcard,A4_rnaonly_tpl}.pt`.
Fleet spec `inputs/fleet_spec/calibrated_20260424.yaml`. Only A2 and A4 read templates.

## Steps

1. **MSA.** Cluster rMSA (our local rMSA databases; Rfam pre-screen hits RF00028, RF00218) gave `R2353.afa`
   with 4,809 sequences, converted to U-form a3m: `inputs/R2353_A.a3m`. PARTIAL: the rMSA job script and the
   conversion command are not saved in the campaign folder (only the logs and outputs), and the job id is given
   as 150044114 in PROVENANCE but 150043954 in the plan (`target.md`); the log carries neither.
2. **Templates.** `scripts/single_predict_johntbm.sh` (job 150043953, CPU): the JohnTBM runner (not released) `runner/predict_rna_johntbm.py
   --n_templates 5 --temporal_cutoff 2026-05-27 --arena_mode 5`. The top 4 hits fill the 4 slots of
   `inputs/A.templates.csv`: 7YC8, 7YCI_N, 7YCI, 7XD7 (the 5th, 7XD4, is not used). All are Tetrahymena ribozyme
   cryo-EM structures. `inputs/johntbm_manifest.json` is the search manifest.
3. **Fleet.** `scripts/single_fleet_base.sh` (job 150044271, `H100`, 2026-05-28): `fleet_predict.py
   --fleet_spec calibrated_20260424.yaml --n_sample 5 --seeds 101,202,303 --top_n 5 --rank_by plddt
   --max_per_ckpt 1 --postprocess none`. 75 predictions; per-checkpoint inputs in `inputs/fleet_variant_json/base/`.
   - `--inference_dropout True` was passed by default (the log says so). It was a no-op before 2026-10-16; a
     re-run must drop the flag (refused since 2026-10-24).
   - The checkpoint id passed as `--model_name` gave 4 recycles, not 10. A matching re-run passes
     `--model.N_cycle 4`.
4. **Selection.** Top 5 by pLDDT, at most one per checkpoint (`fleet_top_5_by_plddt/manifest.tsv`). See
   `models.tsv`.
5. **Relax.** The 5 ranks were staged to `openmm/base/rna_only_inputs/` and relaxed by
   `scripts/run_openmm_base_only.sh` (job 150044421, `L4`): `run_openmm_variant.py --variant openmm_only
   --model-family v1` (OpenMM amber14-all, unrestrained, 100 iterations).
6. **Restore.** `scripts/restore_pdb_atoms_and_bfactors.py` put back the 5'-phosphate (OP3) and the pLDDT
   B-factors into `openmm/base_full/`. PARTIAL: the staging and restore commands are not saved.
7. **Arbitration.** `scripts/run_clash_base.sh` (job 150044437): Phenix clashscore on raw and relaxed per rank,
   ship the lower. Relaxed won on all five (raw 17.5-22.8, relaxed 0.0).
8. **Format.** `scripts/build_casp_submission.py` with `submissions/method.txt.base`: chain `0`, 5 models, 8,432
   atoms each, pLDDT in the B-factor column. Built 2026-05-28. PARTIAL: the exact command line is not saved; the
   registration argument is left out here.
