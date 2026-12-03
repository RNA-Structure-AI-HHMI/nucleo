# R2352 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

CASP holds models 1-5 (`submission/R2352TS859_1..5`). Each one has the same atoms, coordinates and B-factors as
MODEL k of our local bundle `submissions/casp_upload/R2352_DASLAB_AI_HHMI_SRV.pdb` and as
`openmm/ahs_full/rank_0k_pdb.openmm.pdb` (checked again for this record). The local bundle is not copied: it is
one multi-model file, not byte-identical to the per-model files CASP holds, and its header carries our
registration line.

The campaign also built `submissions/casp_upload/R2352_DASLAB_AI_HHMI.pdb` with the same coordinates under the
TS820 header, and its PROVENANCE says TS820 got these atoms. CASP does not hold that file: TS820 is the later
expert bundle of 2026-06-09 (see `../expert/`). The download wins.

## Code

Same as the base arm: commit `dev:33` on branch `dev` (tag `casp17-r2352-final` on
`dev:34`, which only backfilled the hash). PARTIAL: the runs used the working tree just before that commit.
Env `nucleo`; Phenix 2.0-5936.

## Checkpoints

The same five `release_data/checkpoints/calibrated_20260424/*.pt` as the base arm, each run twice (MSA on and MSA
off), as set by the fleet spec `fleet_specs/calibrated_20260424_msa_both.yaml` (copy in
`inputs/fleet_spec/calibrated_20260424_msa_both.yaml`). Ten effective checkpoint ids; no other checkpoint.

## Steps, in order

1. Inputs. The same RNA-only `bare_input.json`, MSA (`R2352_A.a3m`, 4,508 sequences) and JohnTBM 4-slot template
   CSV as the base arm (steps 1-2 of `../base/RECIPE.md`).
2. Inference. `scripts/single_fleet_base.sh` with `FLEET_SPEC=.../calibrated_20260424_msa_both.yaml` and
   `FLEET_TAG=0424_msa_both` (job 150010029, H200, launched alongside the base job): `fleet_predict.py
   --n_sample 5 --seeds 101,202,303 --top_n 5 --rank_by plddt --max_per_ckpt 1 --postprocess none`. The
   per-checkpoint JSONs are in `inputs/fleet_variant_json/server/` (paths cut to file names). MSA-on ids get the
   a3m; A2 and A4 ids get the template CSV with `template_max_slots 4`; MSA-off ids run with `--use_msa False`.
   - `--inference_dropout True` (fleet_predict default at the time) was a no-op then. A re-run drops the flag; it
     has been refused since 2026-10-24.
   - Checkpoint ids were passed as `--model_name`, so the runs used 4 recycles, not 10. A matching re-run passes
     `--model.N_cycle 4`.
3. Selection. 150 predictions (10 checkpoint ids x 3 seeds x 5 samples), pooled top 5 by pLDDT with at most one per
   checkpoint id. Two MSA variants of one underlying checkpoint may both be picked: here A1 took ranks 1 (MSA on)
   and 5 (MSA off), A2 took ranks 3 (MSA off) and 4 (MSA on), and neither A3 (non-wildcard) nor A4 was picked.
4. Staging. The top-5 PDBs were copied to `openmm/ahs/rna_only_inputs/` (byte-identical, checked). PARTIAL: the
   copy command is not recorded.
5. Relax. `scripts/run_openmm_submission.sh` (job 150010129, the same job as the base arm): OpenMM amber14-all,
   unrestrained, max_iter 100, through `scripts/run_openmm_variant.py`. All five finished and moved.
6. Restore. 5'-phosphate and pLDDT B-factors put back with `scripts/restore_pdb_atoms_and_bfactors.py` into
   `openmm/ahs_full/`. PARTIAL: the restore command is not recorded.
7. Arbitration. `scripts/run_clash_arbitrate.sh` (job 150010188), `scripts/clash_arbitrate.py`: ship the lower
   Phenix clashscore of raw vs relaxed per rank. The relaxed model won on all five (raw 5.4-26.2, relaxed
   0.00-0.08).
8. Formatting. `scripts/build_casp_submission.py --target R2352 --inputs <the five shipped files> --method-file
   submissions/method.txt.ai_srv`; chain `0`, 8,327 atoms per model. The registration argument is left out here.
   PARTIAL: the exact build command line is not recorded.

## Notes

- The two arms are separate runs. Rank 1 is A1 with MSA, seed 202, in both, but a different sample (base 2,
  server 4); rank 2 is the A3 wildcard in both, from different seeds (base 101/0, server 202/1).
