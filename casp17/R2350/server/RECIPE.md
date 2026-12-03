# R2350 server arm (TS859, DASLAB_AI_HHMI_SRV)

The same pipeline as the base arm, but on the "MSA both" fleet: each of the 5 calibrated checkpoints runs once with
the MSA and once without, giving 10 cells and a 150-prediction pool. All five models are Nucleo predictions.

## Code

- Commit `dev:33` (branch `dev`); tag `casp17-r2350-final` (= `dev:34`, a hash back-fill
  only).
- PARTIAL: the run (job 149993422, `H200`, 2026-05-27 early morning) came before that commit; HEAD then was
  `dev:35`, with no change to `runner/`, `nucleo/` or `fleet_predict.py` up to `dev:33`. Uncommitted changes at
  run time are not recorded.

## Checkpoints

`release_data/checkpoints/calibrated_20260424/` (the same 5 files as the base arm). Fleet spec
`inputs/fleet_spec/calibrated_20260424_msa_both.yaml`.

## Steps

1. **Inputs.** The same as the base arm: `inputs/bare_input.json`, `inputs/R2350_A.a3m` and `inputs/A.templates.csv`
   (JohnTBM, 4 slots). The MSA is the AWS CASP-pipeline rMSA run before prediction started.
2. **Fleet.** `scripts/single_fleet_base.sh` with `FLEET_SPEC=.../calibrated_20260424_msa_both.yaml` and
   `FLEET_TAG=0424_msa_both`. It calls `fleet_predict.py` with 5 samples, seeds 101,202,303, `--top_n 5
   --rank_by plddt --max_per_ckpt 1`. 150 predictions; the per-cell inputs are in `inputs/fleet_variant_json/server/`.
   - `--inference_dropout True` was passed by default. It was a no-op before 2026-10-16; a re-run must drop it.
   - The checkpoint id passed as `--model_name` gave 4 recycles, not 10.
3. **Selection.** Top 5 by pLDDT, at most one per cell. Both MSA settings of one checkpoint may fill slots: models 3
   and 4 are A2 with MSA off and on. See `models.tsv`.
4. **Relax.** `scripts/run_openmm_submission.sh` (the `ahs` loop): OpenMM amber14-all, unrestrained, 100 iterations,
   `--model-family v1`. All five ranks relaxed.
5. **Restore.** `scripts/restore_pdb_atoms_and_bfactors.py` restored the 5'-phosphate and the pLDDT B-factors into
   `openmm/ahs_full/`. PARTIAL: the exact command is not saved.
6. **Arbitration.** `scripts/clash_arbitrate.py` (Phenix clashscore, raw vs relaxed per rank): relaxed won on all five.
7. **Format.** `scripts/build_casp_submission.py`: chain `0`, 5 models, 8,325 atoms each. Built 2026-05-27.
   CASP holds it as `submission/R2350TS859_1..5`.

## Checks and corrections

- The held models match `submissions/casp_upload/R2350_DASLAB_AI_HHMI_SRV.pdb` exactly. That file is not copied: its
  header lines (stripped by CASP) make it differ from the held files.
- The campaign also built `R2350_DASLAB_AI_HHMI.pdb` with these same coordinates, meant for the expert group.
  CASP does not hold it for that group: TS820 is the later corrected bundle (see `../expert/RECIPE.md`).
