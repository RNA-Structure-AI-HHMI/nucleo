# R2452 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

Submitted 2026-07-31 (server deadline 2026-07-31). CASP holds models 1-5; every ATOM record matches MODELs 1-5 of
our local bundle `submissions/casp_upload/R2452_DASLAB_AI_HHMI_SRV.pdb` in the campaign (not copied: it is one
multi-model file with the group registration line, so not byte-identical to the held per-model files). This is
"bundle v2", built from `picks/expert_final_v2/`. The first submission table in the campaign's PROVENANCE names
`picks/expert_final/` (v1); CASP holds v2, and the same file's later "bundle v2" section is right.

CASP also holds these five models as TS820 (DASLAB_AI_HHMI): `R2452TS820_k` is byte-identical to `R2452TS859_k`
(sha256 equal, k = 1-5). The same bundle was uploaded a second time under the expert group on 2026-07-31, built by
step 8 with the expert group's registration line and `method.txt.ai_hhmi` (same text as `method.txt.ai_srv`, not
copied); only the AUTHOR line differed. No expert-curated replacement was built: an expert-review package went out
on 2026-07-31 and an external analysis came back on 2026-08-01 (summarised in `../README.md`), before the human
deadline (2026-08-12), but nothing from it was uploaded. There is no separate `expert/` folder.

## Commit and environment

- Pools `core`, `exact`, `ext`: commit `dev:02`, branch `dev`, with
  an uncommitted diff: other campaigns' files, `runner/_postprocess_openmm_worker.py` (pair-restraint windows, used
  only with `--restrain-pairs`, never passed here) and the then-untracked `fleet_specs/exact_balanced_20260723.yaml`
  (committed unchanged later in `dev:59`).
- Pool `abl`: commit `dev:60`, same branch, uncommitted diff in docs and one skill command
  file (`.claude/commands/rna-predict-and-select.md`); no code that ran here.
- Env `nucleo`, site modules `cuda/12.8 gcc/12.3`. Queues (LSF logs): `core`, `exact`, `ext` ran on `A100`
  (models 1-3 and 5); `abl` ran on `H200` (model 4). `submit_all.sh` defaults to the H200 queue, overridden with `Q`.
- Campaign scripts were untracked at the time and first committed in `dev:28` (2026-09-26); copied in `scripts/`.
- `fleet_predict.py` at these commits passes `--inference_dropout True` by default, a no-op before 2026-10-16 (no
  dropout applied). A re-run must drop it (refused since 2026-10-24).
- The runs passed the checkpoint id as `--model_name`, so they used 4 recycles (the default then), not 10.

## Checkpoints

- `release_data/checkpoints/calibrated_20260424_re0512/`: `A4_rnaonly_tpl.pt` (models 1, 3), `A2_complex_tpl.pt`
  (2, 4).
- `release_data/checkpoints/exact_balanced_20260723/20260723_share_exact_balanced_confidence_ema/`:
  `shape_m2_confidence_ema_s999.pt` (model 5). This fleet was new for this run (confidence-head fine-tunes on
  frozen trunks); its other four members ran but were not picked.
- The contact specialist (`RNAnix-contactspecialist-base_..._p@0.15_step@7999_ema_0.999.pt`) and the ITT
  checkpoint (`RNAnix-ITT-base_..._p@0.95_step@23999_ema_0.999.pt`) ran in a register test only; no held model
  comes from them.

## Steps

1. Inputs: `scripts/build_inputs.py` (bare JSON, canonical `A.a3m`, `multi_core` and `multi_ext` token templates)
   and `scripts/build_alt_register_template.py` (`multi_abl`, and `multi_alt` for the register test). See
   `inputs/README.md`.
2. Pools, each `scripts/prod.sh <arm> <seeds> <spec> <n_sample> <tag>`, i.e. `fleet_predict.py --n_sample N
   --seeds S --top_n 5 --max_per_ckpt 1 --rank_by plddt --postprocess none`, launched by `scripts/submit_all.sh`:
   - `core`: `calibrated_20260424_re0512_msa_both.yaml` (10 cells), seeds 101,202,303, 15 samples (450);
   - `exact`: `exact_balanced_20260723.yaml` (20 cells, MSA x template), seeds 101,202, 10 samples (400);
   - `ext`: `ext_template_arm.yaml` (9 template cells fed `multi_ext`), seeds 101,202, 10 samples (180);
   - `abl` (launched in the agent session, command in the LSF log): `prod.sh R2452_abl 101,202,303
     register_probe_arm.yaml 15 abl`, 4 cells (A2 and A4, MSA on and off) fed `multi_abl` (180).
   The same spec on `multi_alt` (the only other Watson-Crick-viable P1.1 register, 40-41) and a contact-map test
   ran too; the alternative register formed in 0 of 300 attempts while matched positive controls recovered the
   published one, so no model from them was shipped.
3. Ingest and score: `scripts/ingest_pool.py` -> pool.tsv; `scripts/exact_metrics.py --pool` -> exact_metrics.tsv.
   Exact criteria only: DSSR Leontis-Westhof cWW for every pair of P1 (6), P2 (6), P3 (3) and P1.1 (2); DSSR tWW for
   the U18-G23 pair; DSSR A-minor calls for A44 and A45 with the expected P3 partner pairs; and the measured
   C42:N3 to G1:O5' distance (catalytic hydrogen bond, cutoff 3.5 A; 2.67 A in 1DRZ). Every detector was first run
   on the reference crystal structures.
4. Stage, `scripts/select_exact.py --stage`: template-arm candidates that meet every criterion on the raw
   coordinates, ranked by the catalytic distance, at most 3 per cell; free candidates staged one set per checkpoint
   by catalytic geometry. Relax the superset with `scripts/finalize_bundle.py --iters 20,100,500,2000`.
   PARTIAL: the 28-model relaxed superset the pick read (`picks/_final_superset_relaxed/`, with its `source.tsv`)
   was assembled outside `scripts/run_all.sh`, which names a 21-model `_exact_superset_relaxed`; the assembling
   command is not recorded.
5. Pick v1, `scripts/select_exact.py --pick --relaxed picks/_final_superset_relaxed ...`: re-measure every criterion
   on the relaxed coordinates (relax tightened the catalytic contact, e.g. 3.59 to 2.78 A); keep models with Phenix
   clashscore < 30, zero inverted ribose stereocentres and all criteria met; one slot per checkpoint x template-map
   cell; template slots ordered by catalytic distance; rank 5 = the best template-free model whose pLDDT is within 3
   of the best free candidate, ranked last. Output `picks/expert` -> `picks/expert_final` ("expert" is the
   campaign's name for its target-specific server arm).
6. Intermediate hedge: from the `abl` pool, candidates meeting every criterion except P1.1 were staged into
   `picks/hedge_candidates` (6 models) and relaxed with `scripts/finalize_bundle.py --iters 20,100,500,2000` into
   `picks/hedge_final`; its rank 1 (`abl|re0512_A2_complex_tpl_msaon|s303|n5`, iter2000) was taken. PARTIAL: the
   staging command for `hedge_candidates` is not recorded.
7. Bundle v2 (`picks/expert_final_v2/`, its `PROVENANCE.tsv`): v1 ranks 1, 2, 4, then the hedge, then v1 rank 5. The
   dropped v1 rank 3 was the most redundant model (0.92 A from its neighbour). Reason recorded: with both P1.1
   strands unpinned, P1.1 re-forms in only 2 of 180 predictions, so P1.1 is imposed by the template and its
   presence, not its register, is what to hedge. The critic agent's call, assembled in the agent session. PARTIAL:
   no script.
8. Format, `scripts/build_casp_submission.py --inputs picks/expert_final_v2/rank_0{1..5}.pdb --raw-dir
   submissions/raw_sources/expert_v2 --author <AUTHOR_CODE> --method-file method.txt.ai_srv --output
   submissions/casp_upload/R2452_DASLAB_AI_HHMI_SRV.pdb`: chain `0`, residues 1-51, 1080 atoms per model,
   `PARENT N/A`; 5'-phosphate (P, OP1, OP2) rebuilt on residue 1 with `scripts/rebuild_5p_phosphate.py`
   (element-aware vdW rotamer sweep); no OP3. Exactly 3 atoms per model differ from the picks. PARTIAL: the exact
   command line is not logged.
9. QC on the built file: `scripts/casp_format_check.py` (repo) against the official template PASS; OST
   stereochemistry 0 / 0 / 0 on all five; Phenix clashscore 0.00, 0.61, 0.00, 0.00, 0.00 (model 2's residual is the
   rebuilt phosphate against C42); 0 inverted ribose stereocentres.

## Notes

- `build_casp_submission.py` is copied as it was except that a registration code in its usage example was replaced
  by `<AUTHOR_CODE>`. `rebuild_5p_phosphate.py` is the repo script at `dev:58` (2026-07-30 19:08, before this
  21:40 build), identical to the current file.
- `scripts/run_all.sh` is the campaign's CPU driver as it stood; steps 4 (superset name), 6 and 7 above were done
  outside it.
- Repo-level code used and not copied: `fleet_predict.py`, `runner/predict_rna.py`,
  `scripts/rna_predict_select/selection.py`, `scripts/run_openmm_variant.py`, `scripts/restore_bfactors_only.py`,
  `scripts/casp_format_check.py`; DSSR for the pair calls; `phenix.clashscore`.
- The METHOD text uploaded is `scripts/method.txt.ai_srv`.
