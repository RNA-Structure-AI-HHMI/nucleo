# R2454 base arm (TS488, DASLAB_HHMI_BASE): recipe

Built 2026-08-01 (server deadline 2026-08-02). CASP holds models 1-5. Every ATOM record of each held model equals
the matching MODEL of our local bundle `submissions/casp_upload/R2454_DASLAB_BASE.pdb` in the campaign (checked for
this record, 482 atoms per model). That bundle is not copied: it is one multi-model file carrying the group
registration line, so it is not byte-identical to the held per-model files. `casp_submission/R2454_base.pdb` has the
same coordinates with a placeholder AUTHOR line. Held model 1 is the same model as server model 5 (TS859_5).

BASE uses the frozen checkpoints and selection rule, on the joint run's register-threaded template: the five
predictions are the ones `fleet_predict.py` itself ranked top 5 at run time, in its order. Per-model arbitration chose
only which relaxed variant of each prediction ships, and finalised the files.

## Commit and environment

- Pool: commit `dev:60`, branch `dev`, uncommitted diff limited to
  docs, skill files, other campaigns' files, `scripts/rna_predict_select/` and `scripts/verify_cxc.py` (no model,
  runner or `fleet_predict.py` change).
- Env `nucleo`, site modules `cuda/12.8 gcc/12.3`, GPU `H200`, 1 GPU. OpenMM in `nucleo_openmm`, OST in
  `nucleo_ost`, Phenix 2.0-5936, DSSR.
- `fleet_predict.py` at this commit passes `--inference_dropout True` by default. The run was before 2026-10-16, when
  the flag was a no-op (no dropout applied). A re-run must drop it (it is refused since 2026-10-24).
- The run passed the checkpoint id as `--model_name`, so it used 4 recycles (the default then), not 10.
- Campaign scripts were untracked at the time and first committed in `dev:28` (2026-09-26); copied in `scripts/`.

## Checkpoints

`release_data/checkpoints/calibrated_20260424_re0512/`: `A4_rnaonly_tpl.pt` (models 1, 2), `A2_complex_tpl.pt` (3, 4),
`A3_rnaonly_no_tpl_wildcard.pt` (5). `A1_complex_no_tpl` and `A3_rnaonly_no_tpl` ran but did not reach the top 5.

## Steps

1. Inputs (`inputs/README.md`): `scripts/build_register_template.py --target R2454 --register A --out
   templates/R2454_regA.templates.csv` (copied to `fleet_inputs/R2454_regA/A.templates.csv`), the rMSA as
   `A.a3m`, and `bare_input.json`. PARTIAL: the staging commands (MSA copy and check, bare JSON) are not recorded as a
   script.
2. Pool: `scripts/submit_all.sh` -> `scripts/single_arm.sh` with `SPEC=calibrated_20260424_re0512_msa_both`,
   `ARM=R2454_regA`, i.e. `fleet_predict.py --n_sample 15 --seeds 101,202,303 --top_n 5 --max_per_ckpt 1 --rank_by
   plddt --postprocess none` (job 153238431, 450 predictions over 10 cells). The fleet wrote its top 5 (best pLDDT per
   cell, then by pLDDT across cells) to `fleet_top_5_by_plddt/manifest.tsv`. This list is the BASE set.
3. Relax the whole pool: `scripts/relax_whole_pool.py --iters 100,500` (OpenMM amber14-all + GBn2 implicit solvent,
   unrestrained, via `runner/_postprocess_openmm_worker.py --k 0.0`).
4. Score raw and relaxed: `scripts/score_g4_pool.py` -> `scored.tsv`, `research/scored_relax100.tsv`,
   `research/scored_relax500.tsv` (`scripts/g4_metrics.py`: DSSR tetrads, cyclic Hoogsteen bonds, ribose chirality).
5. Variant per prediction: `scripts/exact_shortlist.py` always includes the five BASE predictions, runs Phenix
   clashscore on their variants (raw, relax100, relax500) and keeps, among variants with clashscore <= 2.0, the one
   whose 3'-outer tetrad area moved least from raw -> `scored_exact.tsv`. All five BASE models ship relax100.
6. Select: `scripts/select_picks_g4.py` (`select_base`) reads the fleet manifest of step 2 and looks up each
   prediction (target, cell, seed, sample) in `scored_exact.tsv`; it refuses any pick outside the calibrated fleet.
   Output `picks_v2/R2454/base/`. No structural or steric gate is applied to BASE. PARTIAL: the command is not
   logged.
7. Finalise: per-atom pLDDT restored into the B-factor column and the 5'-phosphate rebuilt on the relaxed sugar
   (`finalize()` in `scripts/finalize_bundle.py`, `scripts/rebuild_5p_phosphate.py` in the repo) ->
   `picks_v2/R2454/base_ship/`. PARTIAL: the call that wrote `picks_v2/*_ship/` is not recorded.
8. QC: `PICKDIR=picks_v2 scripts/qc_ship.py` -> `QC_SHIPPED_picks_v2.tsv`. Models 1-4: 3 tetrads, 24 Hoogsteen bonds,
   OST 0/0/0, Phenix clashscore 1.39, 0.00, 0.00, 0.00. Model 5: 3 tetrads but 22 of 24 Hoogsteen bonds (it fails the
   server arm's gate; shipped anyway, as the policy has no gate), Phenix 0.00. No inverted ribose in any model.
9. Format: `scripts/build_casp_bundle.py --target R2454 --bundle picks_v2/R2454/base_ship --out <file> --author
   <AUTHOR_CODE> --method scripts/method.txt.base`: chain `0`, residues 1-22, 482 atoms per model, `PARENT N/A`,
   residue 1 with P/OP1/OP2 and no OP3; `scripts/casp_format_check.py` (repo) PASS. PARTIAL: the exact command line
   is not logged.

## Notes

- The METHOD text uploaded is `scripts/method.txt.base`.
- In the first build, BASE model 1 was an R2453 prediction: the lookup was keyed on (cell, seed, sample) without the
  target, and both targets ran the same cells and seeds. The format check caught it (a guanine at position 16); the
  lookup now filters on target first. The held model 1 is the correct R2454 prediction (A16 present).
- The campaign's RESULT.md says BASE model 1 has Phenix clashscore 72.02 "on both targets". For R2454 that is wrong:
  the held model 1 scores 1.39 (72.02 is the R2453 value).
