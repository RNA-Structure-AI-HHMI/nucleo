# R2341 base arm (TS488, DASLAB_HHMI_BASE): recipe

Automated, frozen policy: one fleet run, the MSA-on half of the pool, top 5 by pLDDT with one pick per underlying
checkpoint, OpenMM relax on every rank. Built 2026-05-19 in `projects/CAMPAIGN/`.

## Code

- Run-time code: branch `dev`. The run logs carry no hash; the last commit on that branch before the
  fleet job (2026-05-19 02:47) is `dev:29`.
- Recorded commit: `dev:62` (2026-05-22, adds the campaign record; branch `dev`). The tag
  `casp17-r2341-final` points at the next commit, `dev:30`, which only backfills the hash into the note files.
- Campaign scripts are unchanged since that commit.
- Environment: `nucleo`, site modules `cuda/12.8 gcc/12.3`, `H100`, bf16.

## Steps

1. **Inputs.** The sequence is in `inputs/bare_input.json`; it has no conditioning block, and `fleet_predict.py`
   attaches the MSA and template for each checkpoint.
   - MSA: `inputs/msa/R2341_A.a3m`, with 1,673 hits, converted from T to U from a raw aligned FASTA (`in.afa`).
     - PARTIAL: which search produced `in.afa` is not recorded. Its GenBank-style headers suggest
       `cmsearch` / `nhmmer` against a nucleotide database. The campaign notes say the MSA "arrived" after the first
       template-only runs.
   - 3D template: `inputs/templates_8UO6/A.templates_8UO6_only.csv`, with the single slot 8UO6 (HIV-1 RRE SL-II in a
     tRNA scaffold, X-ray). It holds C1' coordinates on 128 of 186 positions and leaves the rest empty.
     - The template came from KamiTBM (`scripts/kamitbm_search.py`, temporal cutoff 2026-05-18, 4 hits), run by
       `scripts/single_predict_kamitbm.sh`. JohnTBM also ranked 8UO6 first.
     - The CSV is slot 1 of the KamiTBM CSV: columns `ID..source_1` are equal row for row (checked).
     - PARTIAL: the step that cut slot 1 out of the KamiTBM CSV ran in the agent session for the joint run; no script.
2. **Fleet.** `scripts/single_fleet.sh` runs `fleet_predict.py` on fleet spec
   `inputs/fleet_spec/calibrated_20260424_msa_both.yaml`.
   - The spec has 10 effective checkpoints: 5 checkpoints, each with MSA on and off. Checkpoints:
     `release_data/checkpoints/calibrated_20260424/{A1_complex_no_tpl,A2_complex_tpl,A3_rnaonly_no_tpl,A3_rnaonly_no_tpl_wildcard,A4_rnaonly_tpl}.pt`.
   - Only A2 and A4 take the template.
   - Run settings: seeds 101, 202, 303; `N_sample` 5; `--postprocess none`. That gives 150 raw predictions (LSF job
     149873064).
   - `fleet_predict.py` passed `--inference_dropout True` by default. That flag was a no-op before 2026-10-16, so no
     dropout was applied. A re-run must drop it, because the runners have refused it since 2026-10-24.
   - The checkpoint id was passed as `--model_name`, so the runs used 4 recycles (the base default until 2026-10-16),
     not 10.
3. **Selection.** `scripts/rerank_pools.py` keeps only the MSA-on cells, ranks by pLDDT and allows at most one pick
   per underlying checkpoint (strategy `strategy_1_one_per_ckpt_plddt`). The result is in `models.tsv`.
4. **Relax.** `scripts/run_openmm_top5.sh` strips HETATM and runs `scripts/run_openmm_variant.py` (amber14-all,
   unrestrained minimisation, max_iter 100, model family v1, via `runner/postprocess._run_openmm`). Then
   `scripts/restore_pdb_atoms_and_bfactors.py` re-injects the 5' phosphate and writes pLDDT back into the B-factor
   column (LSF job 149874026).
5. **Arbitration.** `scripts/run_phenix_top5.sh` with `scripts/run_phenix_top5.py` computes the Phenix clashscore,
   raw and relaxed, for every rank (job 149874032).
   - Raw clashscores were 10.5-20.4; relaxed ones 0.00-0.17. OpenMM won on all 5 ranks.
   - The same two scripts also relaxed and scored an earlier server bundle, which was later replaced and is not held.
6. **Formatting.** `scripts/build_casp_submission.py` assembles the 5 relaxed PDBs into one CASP TS file: chain `0`,
   PFRMAT/TARGET/AUTHOR/METHOD header, one MODEL block per rank.
   - The local file is `projects/CAMPAIGN/submissions/casp_upload/R2341_DASLAB_HHMI_BASE.pdb`.
   - Its 5 models equal `submission/R2341TS488_1..5` atom line for atom line (checked; the audit agrees). The file is
     not copied here because it is one multi-model file, not the per-model files CASP holds, and its header carries
     the group registration code.

## Not traced

- PARTIAL: the upload date and the exact METHOD text CASP received cannot be checked (CASP strips them).
