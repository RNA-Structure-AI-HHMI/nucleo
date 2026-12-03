# R2452 base arm (TS488, DASLAB_HHMI_BASE): recipe

Submitted 2026-07-31 (server deadline 2026-07-31). CASP holds models 1-5; every ATOM record matches MODELs 1-5 of
our local bundle `submissions/casp_upload/R2452_DASLAB_BASE.pdb` in the campaign (that file is not copied: it is a
single multi-model file with the group registration line, so it is not byte-identical to the held per-model files).

## Commit and environment

- Predictions (`core` pool): commit `dev:02`, branch `dev`, with an
  uncommitted diff (per-pool gitstate written at launch). The diff touched other campaigns' files and
  `runner/_postprocess_openmm_worker.py` (pair-restraint windows, reached only with `--restrain-pairs`, which this
  campaign never passes). Env `nucleo`, site modules `cuda/12.8 gcc/12.3`, GPU `A100` (LSF log `core.out`;
  `submit_all.sh` defaults to the H200 queue, overridden with `Q`).
- Selection, relax and formatting ran from the campaign's own scripts, untracked at the time and first committed in
  `dev:28` (2026-09-26). They are copied in `scripts/`.
- `fleet_predict.py` at that commit passes `--inference_dropout True` by default. The flag was a no-op before
  2026-10-16 (no dropout applied). A re-run must drop it (refused since 2026-10-24).
- The runs passed the checkpoint id as `--model_name`, so they used 4 recycles (the default then), not 10.

## Checkpoints

`release_data/checkpoints/calibrated_20260424_re0512/`: `A4_rnaonly_tpl.pt` (model 1), `A2_complex_tpl.pt` (2),
`A3_rnaonly_no_tpl_wildcard.pt` (3), `A3_rnaonly_no_tpl.pt` (4), `A1_complex_no_tpl.pt` (5). BASE used this fleet
only.

## Steps

1. Inputs: `scripts/build_inputs.py` wrote `bare_input.json`, the canonical `A.a3m` and the token templates
   (`inputs/README.md`). Template cells of the fleet read `multi_core.templates.csv` (the
   workflow's structure-guided map, taken through the joint run instead of JohnTBM).
2. Pool `core`: `scripts/submit_all.sh` -> `scripts/prod.sh R2452 101,202,303
   fleet_specs/calibrated_20260424_re0512_msa_both.yaml 15 core`, i.e. `fleet_predict.py --n_sample 15 --seeds
   101,202,303 --top_n 5 --max_per_ckpt 1 --rank_by plddt --postprocess none`. 10 cells x 15 samples x 3 seeds = 450
   predictions. (The same submission also ran the `exact` and `ext` pools used by the server arm.)
3. Ingest and score: `scripts/ingest_pool.py` (pool.tsv with every confidence channel), `scripts/exact_metrics.py
   --pool` (DSSR pair calls; used only to annotate the BASE manifest, not to select).
4. Selection, `scripts/select_exact.py --base`: the frozen policy. Only the re0512 `core` pool is eligible (the
   exact_balanced fleet postdates the freeze and the `ext` map is a server-arm input built by `build_inputs.py`).
   One prediction per checkpoint, MSA on and off pooled, chosen by that checkpoint's own ranker (A1 pLDDT, A2 pLDDT,
   A3 pTM, A3_wildcard ranking_score, A4 pTM), then the five ordered by pLDDT. The checkpoints have exactly five
   members, so BASE is one model from each; all five picks happen to be MSA-on.
5. Relax, `scripts/finalize_bundle.py --bundle picks/base --out picks/base_final --iters
   20,40,60,80,100,500,2000`: OpenMM amber14, unrestrained (repo `scripts/run_openmm_variant.py --variant
   openmm_only --model-family v1`), per model the iteration count with zero inverted ribose stereocentres (all four
   centres) and the lowest Phenix clashscore, raw kept if it beats every relax. iter100 chosen for all five. pLDDT
   restored to the B-factor column (repo `scripts/restore_bfactors_only.py`). The relaxed picks carry a 5'-OH.
   PARTIAL: `picks/base_final` is dated 15:25 on 2026-07-30 and `finalize_bundle.py` was last edited at 15:40 the
   same day, so the copy here may differ slightly from the version that ran (the step's log matches its output).
6. Format, `scripts/build_casp_submission.py --inputs picks/base_final/rank_0{1..5}.pdb --raw-dir
   submissions/raw_sources/base --author <AUTHOR_CODE> --method-file method.txt.base --output
   submissions/casp_upload/R2452_DASLAB_BASE.pdb`: chain `0`, residues 1-51, 1080 atoms per model, `PARENT N/A`.
   The 5'-phosphate (P, OP1, OP2) required by the official template is rebuilt on residue 1 from the raw
   prediction's internal geometry onto the relaxed sugar, then turned about O5'-C5' to the rotamer with the best
   element-aware vdW clearance (`scripts/rebuild_5p_phosphate.py`). No OP3. PARTIAL: the exact command line is not
   logged; the arguments above are the script's interface and the campaign's file names.
7. QC on the built file: repo `scripts/casp_format_check.py` against the official template PASS; OST stereochemistry
   0 bad bonds / 0 bad angles / 0 clashes on all five; Phenix clashscore 0.00, 0.00, 1.23, 0.00, 0.00 (model 3's
   residual is the rebuilt phosphate against C42); 0 inverted ribose stereocentres.

## Notes

- Three of the five BASE models are template-free and form neither the second pseudoknot P1.1 nor the catalytic
  contact; the two template models form P1.1 but not the catalytic hydrogen bond (5.68 and 4.64 A).
- `rebuild_5p_phosphate.py` is copied from commit `dev:58` (2026-07-30 19:08), the commit that added the
  element-aware clash check. PARTIAL: this file was built at 17:55, before that commit; the campaign record says
  BASE model 1 improved from clashscore 0.61 to 0.00 with the fix, so the fixed version was on disk, but the exact
  bytes that ran are not recorded.
- `build_casp_submission.py` is copied as it was except that a registration code in its usage example was replaced
  by `<AUTHOR_CODE>`. The METHOD text uploaded is `scripts/method.txt.base`.
- Repo-level code used and not copied (at the commit above): `fleet_predict.py`, `runner/predict_rna.py`,
  `scripts/rna_predict_select/selection.py` (the per-checkpoint rankers), `scripts/run_openmm_variant.py`,
  `scripts/restore_bfactors_only.py`, `scripts/casp_format_check.py`.
- `scripts/run_all.sh` is the campaign's CPU driver; its BASE steps are steps 4 and 5 above. PARTIAL: `picks/base`
  was written at 15:20 on 2026-07-30, and the copied `select_exact.py` (16:31), `exact_metrics.py` (15:32) and
  `run_all.sh` (15:50) were last edited after it, so they may differ slightly from what ran. The current `--base`
  logic, with the ranker table at `dev:02`, reproduces `picks/base/manifest.tsv`.
