# R2453 base arm (TS488, DASLAB_HHMI_BASE): recipe

Built 2026-08-01 (server deadline 2026-08-02). CASP holds models 1-5. Every ATOM record matches MODELs 1-5 of the
campaign's `submissions/casp_upload/R2453_DASLAB_BASE.pdb` and the files `picks_v2/R2453/base_ship/rank_0{1..5}.pdb`.
The local bundle is not copied: it is one multi-model file with the group registration line, so it is not
byte-identical to the held per-model files. PARTIAL: the upload date and time are not recorded.

## Commit and environment

- Predictions: commit `dev:60`, branch `dev`, with an uncommitted
  diff (per-arm `gitstate.txt`, identical for all arms). The diff touched docs, other campaigns' files,
  `scripts/rna_predict_select/` and `scripts/verify_cxc.py`; none is on the prediction path. Env `nucleo`,
  site modules `cuda/12.8 gcc/12.3`, GPU `H200`.
- Relax: the repo's `runner/_postprocess_openmm_worker.py` (last commit before the run `dev:61`), env
  `nucleo_openmm`. 5'-phosphate rebuild: the repo's `scripts/rebuild_5p_phosphate.py` (last commit `dev:58`).
  PARTIAL: the working-tree state of these two files at relax time (2026-08-01 08:35-12:52) is not recorded.
- Scoring, selection and formatting ran from the campaign's own scripts, untracked at the time and first committed
  in `dev:28` (2026-09-26). They are copied in `scripts/`.
- `fleet_predict.py` at that commit passes `--inference_dropout True` by default. The flag was a no-op before
  2026-10-16 (no dropout applied). A re-run must drop it (refused since 2026-10-24).
- The runs passed the checkpoint id as `--model_name`, so they used 4 recycles (the default then), not 10.

## Checkpoints

`release_data/checkpoints/calibrated_20260424_re0512/`: `A4_rnaonly_tpl.pt` (models 1, 2), `A2_complex_tpl.pt`
(3, 4), `A3_rnaonly_no_tpl.pt` (5). BASE used this fleet only.

## Steps

1. Inputs (`inputs/README.md`): `bare_input.json`, the rMSA canonicalised to `R2453_A.a3m` (710 sequences),
   and register-threaded token-3D templates built by `scripts/build_register_template.py` from the 7Q6L / 7Q48 / 7QA2
   medoid frames, twelve core guanines only. Two arms: `R2453_regA` (tract 3 = G13-G15) and `R2453_regB` (G14-G16).
2. Pool: `scripts/submit_all.sh` -> `scripts/single_arm.sh` per arm, i.e. `fleet_predict.py --fleet_spec
   fleet_specs/calibrated_20260424_re0512_msa_both.yaml --n_sample 15 --seeds 101,202,303 --top_n 5 --max_per_ckpt 1
   --rank_by plddt --postprocess none`. 10 cells x 15 samples x 3 seeds = 450 predictions per arm (LSF jobs
   153238432 regA, 153238433 regB). `fleet_predict.py` wrote the frozen top 5 to
   `fleet_top_5_by_plddt/manifest.tsv`: one prediction per cell, by pLDDT.
3. Relax the whole pool: `scripts/relax_whole_pool.py --iters 100,500` (unrestrained OpenMM amber14, `--k 0.0`).
4. Score raw and relaxed variants: `scripts/score_g4_pool.py` (DSSR tetrads, cyclic Hoogsteen bonds 2.4-3.4 A, ribose
   chirality at four centres, register calls; `scripts/g4_metrics.py`) -> `scored.tsv`,
   `research/scored_relax100.tsv`, `research/scored_relax500.tsv`; then `scripts/exact_shortlist.py` (exact Phenix
   clashscore on the top 5 admissible predictions per cell, plus the frozen BASE members always) -> `scored_exact.tsv`.
   Per prediction this picks the variant to ship: among variants with 3 tetrads, 24 bonds and 0 inverted riboses,
   those at clashscore <= 2.0, then the least tetrad inflation; otherwise the lowest clashscore. PARTIAL: the
   score_g4_pool calls on the relaxed variants are not logged. (The campaign's `merge_variants.py` /
   `scored_shipped.tsv` is not on the path: the shipped variants match `scored_exact.tsv`, not it.)
5. Selection, `scripts/select_picks_g4.py --scored scored_exact.tsv --target R2453 --out picks_v2/R2453`: BASE reads
   the register-A arm's frozen manifest and takes its five (cell, seed, sample) identities in order, with no filter.
   PARTIAL: the command line is not logged; the table and output names are those on disk.
   Record correction: the lookup was keyed on (cell, seed, sample) over both arms, so for ranks 2, 4 and 5 it took
   the register-B arm's prediction with the same identity. Ranks 2 and 4 are therefore template-fed with the
   register-B template, not register A (see `models.tsv`).
6. Ship: pLDDT restored to the B-factor column and the 5'-phosphate (P, OP1, OP2) rebuilt onto the relaxed sugar with
   a clash-checked O5'-C5' rotamer, using `finalize()` in `scripts/finalize_bundle.py`; output
   `picks_v2/R2453/base_ship/`. Variants shipped: model 1 raw (keeps its OP3), 2 and 3 relax500, 4 and 5 relax100.
   PARTIAL: the script as saved reads `picks/<T>/<b>_final`, not `picks_v2/`; the call that wrote `picks_v2/*_ship`
   is not on disk.
7. Format: `scripts/build_casp_bundle.py --target R2453 --bundle picks_v2/R2453/base_ship --out
   submissions/casp_upload/R2453_DASLAB_BASE.pdb --author <AUTHOR_CODE> --method submissions/method.txt.base`
   (METHOD text in `scripts/method.txt.base`): chain `0`, residues 1-22, `PARENT N/A`, pLDDT B-factors. PARTIAL: the
   exact command is not logged; the arguments are the script's interface, and the output matches it apart from the
   header.
8. QC on the built file: repo `scripts/casp_format_check.py` against the campaign's template skeleton PASS (the
   skeleton was rebuilt from the sequence, not downloaded); sequence and coordinate identity to `base_ship` checked;
   `QC_SHIPPED_picks_v2.tsv`: OST 0/0/0 except model 1 (7 clashes); Phenix clashscore 72.02, 0, 0, 0, 0; 0 inverted
   ribose centres; 3 tetrads with 24 / 24 / 24 / 0 / 23 Hoogsteen bonds.

## Notes

- The pool also ran the exact_balanced fleet and the atom-template arm. BASE excludes both by design (they postdate
  the frozen policy or are built for this target); the selector asserts it.
- Repo code used and not copied (at the commit above): `fleet_predict.py`, `runner/predict_rna.py`,
  `runner/_postprocess_openmm_worker.py`, `scripts/rebuild_5p_phosphate.py`, `scripts/casp_format_check.py`.
- Scripts are copied as they were. Phenix and repo paths in them are replaced by placeholders.
