# R2351 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

CASP holds models 1-5 (`submission/R2351TS859_1..5`). Each one has the same atoms, coordinates and B-factors as
MODEL k of our local bundle `submissions/casp_upload/R2351_DASLAB_AI_HHMI_SRV.pdb` and as the file named for rank k
in `clash/shipped_paths.tsv` (checked again for this record). The local bundle is not copied: it is one
multi-model file, not byte-identical to the per-model files CASP holds, and its header carries our registration
line.

The campaign also built `submissions/casp_upload/R2351_DASLAB_AI_HHMI.pdb` with the same coordinates under the
TS820 header. CASP does not hold it: TS820 is the later expert bundle (see `../expert/`). The download wins.

## Code

Same as the base arm: commit `dev:33` on branch `dev` (tag `casp17-r2351-final` on
`dev:34`, which only backfilled the hash). PARTIAL: the runs used the working tree just before that commit.
Env `nucleo`; Phenix 2.0-5936.

## Checkpoints

The same five `release_data/checkpoints/calibrated_20260424/*.pt` as the base arm, each run twice (MSA on and MSA
off), as set by the fleet spec `fleet_specs/calibrated_20260424_msa_both.yaml` (copy in
`inputs/calibrated_20260424_msa_both.yaml`). Ten effective checkpoint ids; no other checkpoint.

## Steps, in order

1. Inputs. The same RNA-only `bare_input.json`, MSA (`R2351_A.a3m`, 4,531 sequences) and JohnTBM 4-slot template
   CSV as the base arm (steps 1-2 of `../base/RECIPE.md`).
2. Inference. `scripts/single_fleet_base.sh` with `FLEET_SPEC=.../calibrated_20260424_msa_both.yaml` and
   `FLEET_TAG=0424_msa_both` (job 150010026, H200, launched alongside the base job): `fleet_predict.py
   --n_sample 5 --seeds 101,202,303 --top_n 5 --rank_by plddt --max_per_ckpt 1 --postprocess none`. The
   per-checkpoint JSONs are in `inputs/fleet_variant_json/server/` (paths cut to file names). MSA-on ids get the
   a3m; A2 and A4 ids get the template CSV with `template_max_slots 4`; MSA-off ids run with `--use_msa False`.
   - `--inference_dropout True` (fleet_predict default at the time) was a no-op then. A re-run drops the flag; it
     has been refused since 2026-10-24.
   - Checkpoint ids were passed as `--model_name`, so the runs used 4 recycles, not 10. A matching re-run passes
     `--model.N_cycle 4`.
3. Selection. 150 predictions (10 checkpoint ids x 3 seeds x 5 samples), pooled top 5 by pLDDT with at most one per
   checkpoint id. Two MSA variants of one underlying checkpoint may both be picked; here A2 took ranks 3 (MSA off)
   and 4 (MSA on), and A3 (non-wildcard) was not picked.
4. Staging. The top-5 PDBs were copied to `openmm/ahs/rna_only_inputs/` (byte-identical, checked). PARTIAL: the
   copy command is not recorded.
5. Relax. `scripts/run_openmm_submission.sh` (job 150010128, the same job as the base arm): OpenMM amber14-all,
   unrestrained, max_iter 100, through `scripts/run_openmm_variant.py`. All five finished, but rank 2 came out
   with its input coordinates unchanged.
6. Restore. 5'-phosphate and pLDDT B-factors put back with `scripts/restore_pdb_atoms_and_bfactors.py` into
   `openmm/ahs_full/`. PARTIAL: the restore command is not recorded.
7. Arbitration. `scripts/run_clash_arbitrate.sh` (job 150010187), `scripts/clash_arbitrate.py`: ship the lower
   Phenix clashscore of raw vs relaxed per rank.
   - Ranks 1, 3, 4: relaxed (clashscore 0.0-0.08).
   - Rank 2: a tie (25.91 both), so the "relaxed" file shipped; its coordinates equal the raw prediction. TS859_2
     is in effect unrelaxed and keeps clashscore 25.9.
   - Rank 5: relaxation raised the clashscore (17.60 -> 19.59), so the raw model shipped.
8. Formatting. `scripts/build_casp_submission.py --target R2351 --inputs <the five shipped files> --method-file
   submissions/method.txt.ai_srv`; chain `0`, 8,324 atoms per model. The registration argument is left out here.
   PARTIAL: the exact build command line is not recorded.

## Notes

- Ranks 1 and 2 are the same checkpoint, seed and sample as base ranks 1 and 2 (separate runs; coordinates differ
  slightly, e.g. 0.48 A max atom deviation at rank 2 raw).
