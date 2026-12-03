# R2429 expert arm (TS820, DASLAB_AI_HHMI): recipe

Submitted 2026-08-02 (human deadline 2026-08-03) as the iter03 "Bundle-Omega" bundle after two rounds of review by
an outside RNA structure expert. This upload replaced an earlier iter02 upload under the same group, so CASP holds
iter03 only. CASP holds models 1-5; all five match the local iter03 bundle atom for atom.

## Commits and environment

- Expert pools (t1, t2, t3): commit `dev:02`, branch `dev`, with
  uncommitted edits to campaign docs, the campaign template builder (comments only) and
  `runner/_postprocess_openmm_worker.py`. Env `nucleo`, GPU `A100` (t1, t2, t3 pools, 2026-07-29).
- Model 2 comes from the campaign pool `R2429_9kgg_msaoff` (commit `dev:57`, clean tree, GPU `H200`,
  2026-07-20; launcher and template builder in `../base/scripts/`). Coordinates depend on the GPU type, so a
  re-run should use the same queue per pool.
- Relax of models 1, 3, 4, 5 (2026-07-29 evening): HEAD `dev:02` with the same uncommitted worker edit.
  PARTIAL: the content of that edit is not recorded.
- Relax of model 2 (2026-08-02): HEAD `dev:25`, with `runner/postprocess.py` and
  `runner/_postprocess_openmm_worker.py` modified. The modifications add opt-in restraint flags that were not
  passed; the relax used the stock unrestrained path.
- `fleet_predict.py` passes `--inference_dropout True` by default at these commits: a no-op before 2026-10-16. Drop
  it on a re-run. The checkpoint id was passed as `--model_name`, so the runs used 4 recycles, not 10.

## Checkpoints

`release_data/checkpoints/calibrated_20260424_re0512/`: `A4_rnaonly_tpl.pt` (models 1, 2, 3) and
`A2_complex_tpl.pt` (models 4, 5). No other checkpoint is in the held bundle. (The ITT checkpoint
`RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt` was tried only after the
deadline, in iter04, which was not submitted.)

## Inputs

- `inputs/bare_input.json`, `inputs/msa/A.a3m` (same rMSA, depth 4962; MSA on for models 1, 3, 4, 5, off for 2).
- Token templates from 9KGG. t1-t3 built by `scripts/build_9kgg_template_blocks.py --blocks ...`; t0 by the
  campaign builder `../base/scripts/build_9kgh_template.py`:
  - `t0_A.templates.csv` `22:188:101 230:322:3` (as used by base/server; model 2)
  - `t1_A.templates.csv` `22:188:101 227:229:1 237:322:10`, linker 230-236 blanked (models 4, 5)
  - `t2_A.templates.csv` `22:188:101 227:229:1 231:322:4` (model 1)
  - `t3_A.templates.csv` `22:188:101 231:322:4`, P1 rows removed (model 3)
- Fleet specs: `fleet_specs_msaon_tplonly.yaml` (A2 and A4, MSA on) for t1-t3; `fleet_specs_msaoff.yaml` for the
  model-2 pool.

## Steps

1. Pools, `scripts/prod.sh R2429_t{1,2,3} 707,808,909 <fleet_specs_msaon_tplonly.yaml> 15 msaon`: 2 cells x 3
   seeds x 15 samples = 90 per template. The t0 arm is the campaign's `R2429_9kgg_msa_msaon` pool. Model 2's pool
   `R2429_9kgg_msaoff`: `fleet_specs_msaoff.yaml`, seeds 101,202,303, 15 samples.
2. Scoring against the frozen iter02 criteria (P1 stem 227:240, 228:239, 229:238 cWW; designed arm 9/9; core
   C1' RMSD to 9KGG <= 3.5 A; omega-G at the guanosine site by the DSSR 06-VI cHW pair 43:188 plus the
   {43,118,188} multiplet; ROI 189-226 diversity): `scripts/score_arms.py` (self-test on 9KGG first).
3. Relax shortlists, each relaxed with `scripts/run_openmm_variant.py --variant openmm_only --openmm-iter
   {100,2000}` and finalised with `scripts/finalize_bundle.py` (pLDDT to B-factors, 5'-phosphate rebuilt, no OP3):
   `work/gs2` (10 best-core A4 candidates from t1-t3, iteration 2000), `work/repl` (5 omega-G t1 candidates plus 5
   best-core t2 candidates, 100 and 2000), `work/gs3`. PARTIAL: the commands that built the `gs2` and `repl`
   shortlists are not saved (inline); their manifests are.
4. QC per relaxed variant: OST bad bonds / angles / clashes (`scripts/ost_qc_tsv.py`, env `nucleo_ost`) and
   Phenix clashscore. `scripts/arbitrate.py` gates per model on OST 0/0/0, Phenix < 30, a heavy-atom drift > 0.1 A
   (no-op guard), a core-drift ceiling, and survival of the selected feature (omega-G) after relax.
5. iter02 selection was uploaded and later overwritten; it is not held, so its selection script is not copied.
6. iter03 selection after the second review: omega-G pose RMSD measured with `scripts/gsite_rmsd.py` (the 11
   omega-G base atoms after superposition on the P7 pair; deposited docked structures give 0.53-1.31 A). The bundle
   was re-selected by exhaustive search over the 54 coordinate-distinct OST-clean relaxed candidates: four
   omega-G-docked models with rank 1 docked, ROI diversity (min pairwise C1' RMSD over 189-226 in the core frame
   >= 12 A), no near-duplicates. PARTIAL: the exhaustive-search code is not saved.
7. Hedge: model 2 was replaced by the one pool model that carries the reviewer's P1-base arrangement (U241 paired
   with G264 and U265, G226 off U241): campaign pool `R2429_9kgg_msaoff`, A4_rnaonly_tpl, seed 202, sample 7. It
   was relaxed at 100 and 2000 iterations; 2000 broke stereochemistry (OST 119/71/15, Phenix 35.8), so the
   100-iteration variant shipped (OST 0/0/0, Phenix 0.45).
8. Final QC on the shipped files: OST 0/0/0 on all five, Phenix clashscore 0.00-0.45.
9. Format, `scripts/build_casp_submission.py --target R2429 --chain-map A:0 --author <AUTHOR_CODE> --method-file
   method_ai_hhmi.txt`, inputs in rank order; checked with the repo `scripts/casp_format_check.py` with the accepted
   server-arm file as `--accepted` (same atom layout, different coordinates). The file was rebuilt once for three
   METHOD-text corrections with coordinates unchanged. Final METHOD: `scripts/method_ai_hhmi.txt`.

## Notes

- The held coordinates differ from the server arm on purpose (an expert re-selection, not a copy).
- Two criteria failed on the shipped five and were disclosed to the reviewer: only 1 of 5 models has the ROI
  (203-220) touching the rest of the molecule (target 3 of 5), and no model has fewer than 26 of 38 ROI residues
  without contacts outside the ROI shell.
- `build_casp_submission.py`: a registration code in the usage example was replaced by `<AUTHOR_CODE>`.
- `gsite_rmsd.py`: its docstring quoted the reviewer's round-2 feedback verbatim; the copy paraphrases it.
  `select_candidates.py`: a condensed round-1 request in quotation marks was reworded without quotes. Code
  unchanged in both.
