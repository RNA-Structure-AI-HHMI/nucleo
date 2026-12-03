# R2365 base arm (TS488, DASLAB_HHMI_BASE): recipe

The frozen checkpoints and selection rule, on the joint run's inputs: one run of the `calibrated_20260424` fleet
with the 51-sequence 10-10 family MSA, a 9HRF template on the apical hairpin and GTP as the ligand; the
top 5 by pLDDT with one pick per checkpoint; OpenMM relax with per-rank clash arbitration. RNA only. Built
2026-06-02/03 in `projects/CAMPAIGN/`.

## Code

- Branch `dev`. Recorded commit: `dev:47` (tag `casp17-r2365-final` = `dev:48`, a note-only
  backfill).
- PARTIAL: no gitstate was written for these runs. The fleet runs (2026-06-02 23:44 and 06-03 00:14) follow commit
  `dev:49` (2026-06-02 18:44), the last commit before them; `dev:47` added only the campaign files.
- Environment: `nucleo`, site modules `cuda/12.8 gcc/12.3`, bf16. Phenix 2.0 for clashscores.
- Checkpoints: `release_data/checkpoints/calibrated_20260424/{A1_complex_no_tpl,A2_complex_tpl,A3_rnaonly_no_tpl,A3_rnaonly_no_tpl_wildcard,A4_rnaonly_tpl}.pt`.

## Steps

1. **Pool (75 predictions).** `scripts/single_fleet_ahs.sh` (LSF job 150452330) runs `fleet_predict.py`:
   - fleet spec `inputs/fleet_specs/calibrated_20260424.yaml` (all five checkpoints MSA on);
   - input `inputs/complex_gtp_input.json` (60 nt + `CCD_GTP`). The complex checkpoints (A1, A2) take the GTP;
     the RNA-only checkpoints (A3, A3-wildcard, A4) predict the RNA alone;
   - MSA `inputs/msa/R2365_family.a3m` (attached by `fleet_predict.py` from `INPUT_MSA_DIR`);
   - template `inputs/templates_9HRF_apical/A.templates.csv`, read by the template checkpoints A2 and A4 only;
   - seeds 404, 505, 606; `N_sample` 5; `--top_n 5 --rank_by plddt --max_per_ckpt 1`.
   - `fleet_predict.py` passed `--inference_dropout True` to `predict_rna.py` by default. That flag was a no-op
     before 2026-10-16, so no dropout was applied; a re-run drops it.
   - The checkpoint id was passed as `--model_name`, so the runs used 4 recycles, not 10 (`num_recycles: 4` in the
     summaries).
   - The same pool is the MSA-on half of the server arm's pool (shared through the joint run). The campaign notes
     call the base seeds "101/202/303"; the run used 404/505/606.
   - An earlier BASE pool with MSA off (`fleet_outputs_base/`) was retired before submission and is not used.
2. **Selection.** The fleet's own output `fleet_top_5_by_plddt/` (one pick per checkpoint, ranked by pLDDT) is the
   bundle order: A3-wildcard s505/3, A4 s404/0, A3 s404/0, A2 s404/2, A1 s505/0 (`models.tsv`).
3. **Staging.** The five picks were copied into `openmm/base/rna_only_inputs/rank_0{1..5}_pdb.pdb` with HETATM
   lines removed (ranks 4-5 are holo predictions; the GTP was dropped).
   - PARTIAL: this copy ran in the agent session; no script records it.
4. **Relax.** `scripts/run_openmm_base_iter20.sh` (job 150452346): `scripts/run_openmm_variant.py`, OpenMM
   amber14-all, unrestrained, `--openmm-iter 20`.
5. **Restore and arbitrate.** `scripts/run_restore_arbitrate_base.sh` (job 150452347):
   `scripts/restore_pdb_atoms_and_bfactors.py` restores the 5'-phosphate and pLDDT B-factors, then
   `scripts/clash_arbitrate.py` compares Phenix clashscores of raw and relaxed per rank. Ranks 1, 2, 4, 5 take the
   relaxed model (clashscore 22.8 -> 13.0, 17.5 -> 4.2, 22.7 -> 2.6, 21.2 -> 8.8).
6. **Rank 3 rescue.** At 20 iterations rank 3 got worse (42.0 -> 70.5). `scripts/run_openmm_base_r3_iter500.sh`
   (job 150452351) re-ran it at 500 iterations and restored it.
   - The held TS488_3 is this 500-iteration model (checked by coordinates).
   - PARTIAL: the campaign's `clash/shipped_paths.tsv` and `phenix_arbitration.tsv` still name the raw rank 3; the
     PROVENANCE says the row was patched in the agent session to the 500-iteration
     file. Its clashscore (0.5) is quoted from the
     PROVENANCE; no log holds it.
7. **Formatting.** `scripts/build_casp_submission.py` writes one CASP TS file: chain `0`, residues 1-60, 5 models, no
   ligand.
   - The local file is `projects/CAMPAIGN/submissions/casp_upload/R2365_DASLAB_BASE.pdb`. Its models
     equal `submission/R2365TS488_1..5` line for line (the audit agrees). It is not copied: it is a multi-model file
     with the registration code in its header, so it is not byte-identical to the held files.
   - PARTIAL: the command that built the final file is not saved. The saved `lsf/run_build_base.sh` is an older
     version that points at raw models of the retired pool.
