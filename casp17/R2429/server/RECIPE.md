# R2429 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

Submitted 2026-07-21 (server deadline 2026-07-22). The METHOD text was corrected and the file uploaded again on
2026-07-22 with the same coordinates. CASP holds models 1-5; all five match our local bundle atom for atom.

## Commit and environment

- Predictions: commit `dev:57`, branch `dev`, clean working tree.
  Env `nucleo`, site modules `cuda/12.8 gcc/12.3`, GPU `A100`. The strict_diverse members ran in this
  branch through `fleet_predict.py`, which loads them with `--load_strict False`: their bpp / chemmap /
  self-conditioning weights are dropped as unexpected keys and the architecture falls back to
  `protenix_base_default_v1.0.0`.
- Selection, relax and formatting: the campaign's own scripts (committed unchanged in `dev:17`), copied in
  `scripts/`.
- `fleet_predict.py` passes `--inference_dropout True` by default at that commit: a no-op before 2026-10-16. Drop it
  on a re-run.
- The checkpoint id was passed as `--model_name`, so the runs used 4 recycles, not 10.

## Checkpoints

- `release_data/checkpoints/calibrated_20260424_re0512/A4_rnaonly_tpl.pt` (models 1-2) and `A2_complex_tpl.pt`
  (model 3).
- `release_data/checkpoints/strict_diverse_20260703/m4_scgrid_rnaonly_3dt_bpp_s22499.pt` (models 4-5), a member of
  the strict_diverse fleet, trained by a collaborator on a separate development branch. Its template obedience on this RNA-only
  target was checked before use (45/45 m4 predictions within 5 A of the template core; 135/135 over m1, m2 and m4).

## Inputs

Same as the base arm: `inputs/bare_input.json`, `inputs/msa/A.a3m` (depth 4962), template
`inputs/templates/t0_A.templates.csv` (`22:188 -> 9KGG 101`, `230:322 -> 9KGG 3`). Fleet specs
`fleet_specs_msaon.yaml`, `fleet_specs_msaon_tplonly.yaml`, `fleet_specs_strictdiv.yaml`.

## Steps

1. Pools with `scripts/prod.sh`, 15 samples per seed:
   - `R2429_9kgg_msa_msaon`: `fleet_specs_msaon.yaml`, seeds 101,202,303 (models 2, 3).
   - `R2429_9kgg_msa_expand`: `fleet_specs_msaon_tplonly.yaml`, seeds 404,505,606 (model 1).
   - `R2429_9kgg_msa_sdfull`: `fleet_specs_strictdiv.yaml` (m1, m2, m4 with MSA and template; m3 left out because
     it was trained without 3D templates), seeds 101,202,303 (models 4, 5). An 8-sample smoke on seed 101 ran first.
2. Cell eligibility as in the base arm (median core RMSD to 9KGG < 5 A per cell).
3. Selection, `scripts/select_top5.py`: eligible cells from both fleets; drop clashes; core RMSD <= 4.5 A and a
   complete exon; 40 best by quality per fleet; DSSR gate on the designed homology arm (13-21 x 323-331, >= 6 of 9
   pairs; 80/80 passed); superpose each core on 9KGG and cluster the exon (189-229) conformations in that frame;
   one representative per cluster. Run with k = 5 (`picks/srv`) and k = 8 (`picks/srv_k8`).
4. Relax, `scripts/run_openmm_variant.py --variant openmm_only` on the RNA-only picks (OpenMM amber14,
   unrestrained). PARTIAL: `--openmm-iter` not recorded (default 100).
5. Final five, ordered by core RMSD to 9KGG: k = 5 picks 5, 4 and 2, plus k = 8 picks 8 and 6 (identified by C1'
   superposition of the final files on the picks, 0.18-0.32 A). PARTIAL: why k = 5 picks 1 and 3 were replaced
   is recorded only in part (one relaxed model failed OST stereochemistry and was swapped for the next
   diversity-ranked candidate; the campaign's count for it, 40 bad bonds and 43 bad angles, may be an artefact
   of a misused OST `GetBadBonds` call noted in the same record, where two scripts gave 40/43 and 2/4 on one
   file); the relaxed files of the two k = 8 picks were not kept.
6. Finalise, `scripts/finalize_bundle.py` (pLDDT to B-factors, 5'-phosphate rebuilt with the repo script
   `scripts/rebuild_5p_phosphate.py`, no OP3) into `picks/srv_final`.
7. QC on the final files: OST 0/0/0 on all five; Phenix clashscore 0.09-1.27.
8. Format, `scripts/build_casp_submission.py --chain-map A:0 --method-file method_ai_hhmi_srv.txt`, checked with
   the repo `scripts/casp_format_check.py`. METHOD as uploaded on 2026-07-22: `scripts/method_ai_hhmi_srv.txt`.

## Notes

- The first upload (2026-07-21) said in its METHOD that P1 does not form in the pool; it forms in all five models.
  The second upload corrected this. Its claim that 9KGG lacks P1 is also wrong (9KGG has P1ext).
- `select_top5.py`'s docstring says P1 forms in 0/225 models. That was an extrapolation and is wrong; it did not
  change how the script selects.
- `build_casp_submission.py`: a registration code in the usage example was replaced by `<AUTHOR_CODE>`.
