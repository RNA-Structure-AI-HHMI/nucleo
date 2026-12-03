# R2350 base arm (TS488, DASLAB_HHMI_BASE)

The standard automated pipeline: the 5-checkpoint calibrated fleet with MSA and JohnTBM templates, top 5 by pLDDT
(one per checkpoint), OpenMM relax with per-model clash arbitration. All five models are Nucleo predictions.

## Code

- Commit `dev:33` (branch `dev`), the commit that recorded this campaign on
  2026-05-27. Tag `casp17-r2350-final` points to `dev:34`, a later commit that only back-fills the hash into the notes.
- PARTIAL: the fleet ran at 01:55 on 2026-05-27, before `dev:33` was made. HEAD at that time was `dev:35`, and
  `runner/`, `nucleo/` and `fleet_predict.py` did not change between `dev:35` and `dev:33`. Whether the
  working tree had uncommitted changes at run time is not recorded.
- Env `nucleo`, GPU `H200` (job 149993421).

## Checkpoints

`release_data/checkpoints/calibrated_20260424/`: `A1_complex_no_tpl.pt`, `A2_complex_tpl.pt`, `A3_rnaonly_no_tpl.pt`,
`A3_rnaonly_no_tpl_wildcard.pt`, `A4_rnaonly_tpl.pt`. Fleet spec `inputs/fleet_spec/calibrated_20260424.yaml`
(MSA on for every checkpoint; templates read only by A2 and A4).

## Steps

1. **Inputs.** Sequence `inputs/bare_input.json`. MSA `inputs/R2350_A.a3m` (4,611 sequences, the rMSA run on the AWS
   CASP pipeline before prediction started, as for R2351 and R2352; an aligned FASTA converted to a3m, query first,
   no insertions).
2. **Templates.** `scripts/single_predict_johntbm.sh` ran `runner/predict_rna_johntbm.py` (the JohnTBM runner of the development repository; not released) with 5 templates,
   temporal cutoff 2026-05-27. The top 4 slots were kept (4 is the maximum): `inputs/A.templates.csv`
   (6WLS, 7YG9_N, 7YCI, 7XD7).
3. **Fleet.** `scripts/single_fleet_base.sh` (defaults) calls `fleet_predict.py --fleet_spec calibrated_20260424.yaml
   --n_sample 5 --seeds 101,202,303 --top_n 5 --rank_by plddt --max_per_ckpt 1 --postprocess none`.
   75 predictions (5 checkpoints x 3 seeds x 5 samples). The per-checkpoint inputs it wrote are in
   `inputs/fleet_variant_json/base/`.
   - `fleet_predict.py` passed `--inference_dropout True` by default. Before 2026-10-16 this was a no-op (no dropout
     applied). A re-run must drop the flag (it is refused since 2026-10-24).
   - It also passed the checkpoint id as `--model_name`, which at the time gave 4 recycles instead of 10.
4. **Selection.** Top 5 by pLDDT, at most one per checkpoint (`fleet_top_5_by_plddt/manifest.tsv`). See `models.tsv`.
5. **Relax.** `scripts/run_openmm_submission.sh` runs `scripts/run_openmm_variant.py --variant openmm_only
   --model-family v1` (OpenMM amber14-all, unrestrained, 100 iterations) on the five picks.
   - Rank 4 failed (NaN coordinate) and has no relaxed file.
   - Rank 3 came back unchanged (it had converged at the input).
6. **Restore.** `scripts/restore_pdb_atoms_and_bfactors.py` put back the 5'-phosphate (OP3/P/OP1/OP2 of residue 1)
   and the pLDDT B-factors into `openmm/base_full/`. PARTIAL: the command that ran this step is not saved; the
   script and its output are.
7. **Arbitration.** `scripts/run_clash_arbitrate.sh` -> `scripts/clash_arbitrate.py`: `phenix.clashscore` on the
   raw and the relaxed model of each rank, ship the lower one; a rank with no relaxed file ships raw. Result: relaxed for
   ranks 1, 2, 3 and 5, raw for rank 4.
8. **Format.** `scripts/build_casp_submission.py` wrote the CASP TS file: chain `0`, 5 models, 8,325 atoms each,
   pLDDT in the B-factor column. Built 2026-05-27. CASP holds it as `submission/R2350TS488_1..5`.

## Checks

- Each held model matches the local bundle `submissions/casp_upload/R2350_DASLAB_HHMI_BASE.pdb` exactly, in order.
- The local bundle is not copied here: it carries the AUTHOR and METHOD header lines that CASP strips, so it is not
  byte-identical to the held files.
