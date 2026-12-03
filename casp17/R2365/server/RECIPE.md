# R2365 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

A 150-prediction fleet pool (MSA on and MSA off), gated by DSSR to the expected secondary structure. Three
ligand-free models picked for fold diversity, then two ligand-bound models in which the GTP guanine forms a
Watson-Crick pair with a cytosine (C46, C42). OpenMM relax with per-rank clash arbitration. RNA only. Built
2026-06-02/03 in `projects/CAMPAIGN/`, uploaded 2026-06-03.

The campaign records say this bundle was also the DASLAB_AI_HHMI submission, and later records say the 06-15 expert
bundle went to both groups. CASP holds this 06-03 bundle as TS859 and the expert bundle as TS820 only (see
`../expert/`). The download wins.

## Code

- Same as `../base/RECIPE.md`: branch `dev`, recorded commit `dev:47` (tag `casp17-r2365-final`).
  PARTIAL: no gitstate; the runs follow commit `dev:49`.
- Environment: `nucleo`, site modules `cuda/12.8 gcc/12.3`, bf16; DSSR and USalign for selection; Phenix 2.0.
- Checkpoints: `release_data/checkpoints/calibrated_20260424/{A1_complex_no_tpl,A2_complex_tpl,A3_rnaonly_no_tpl,A3_rnaonly_no_tpl_wildcard,A4_rnaonly_tpl}.pt`.

## Steps

1. **Pool, MSA off (75 predictions).** `scripts/single_fleet_ahs.sh` (LSF job 150451117), fleet spec
   `inputs/fleet_specs/calibrated_20260424_no_msa.yaml`, input `inputs/complex_gtp_input.json`, template
   `inputs/templates_9HRF_apical/A.templates.csv` (A2 and A4 only), seeds 404, 505, 606, `N_sample` 5.
2. **Pool, MSA on (75 predictions).** The same run as base step 1 (job 150452330, spec
   `calibrated_20260424.yaml`, MSA `inputs/msa/R2365_family.a3m`).
   - Both runs passed `--inference_dropout True` (the `fleet_predict.py` default). It was a no-op before
     2026-10-16, so no dropout was applied; a re-run drops the flag.
   - Both ran 4 recycles, not 10 (checkpoint id passed as `--model_name`).
3. **Fold gate and diversity picks.** `scripts/run_select_ahs.sh` runs `scripts/select_ahs_diverse.py`:
   - DSSR on all 150: closing stem 1-7/54-60 (5 or more pairs), apical hairpin 25-28/33-36 (3 or more), no G-tetrad.
     All 150 pass;
   - candidates = the 3 lowest-gPDE predictions of each (checkpoint, MSA state), 30 in all;
   - greedy max-min TM-score (USalign) selection of 5, starting from the lowest gPDE, at most 1 per (checkpoint, MSA
     state). Output `clash/ahs_selected.json`. Pairwise TM among the 5 picks was 0.25-0.33.
   - Ranks 1-3 of that selection are shipped as models 1-3 (A3-wildcard MSA on s404/1, A3-wildcard MSA off s404/1,
     A3 MSA off s404/1).
4. **Mechanism picks for ranks 4-5.** After a literature search found a published abstract on the
   10-10 crystal structures (GTP guanine in a Watson-Crick G-C pair), `scripts/run_gtp_wc_validate.sh` runs
   `scripts/validate_gtp_wc_pair.py` over the 60 holo predictions (A1, A2; both MSA states): 2 or more of the 3 WC
   H-bonds under 3.4 A.
   - 8 of 60 pass: C42 in 6, C46 in 1, C43 in 1. None of the diversity-selected holo ranks pass.
   - Rank 4 = the only C46 hit (A1 MSA off s606/4). Rank 5 = a C42 hit (A2 MSA on s505/3). This hedges the
     recognition cytosine across the two ranks.
   - PARTIAL: the rule that chose s505/3 among the six C42 hits is not recorded; `clash/ahs_selected.json` was
     edited in the agent session to these two picks (the earlier version is `ahs_selected_pre_wc.json`).
5. **Staging.** Ranks 1-3 were copied in the agent session into `openmm/ahs/rna_only_inputs/` (PARTIAL: no script);
   `scripts/run_stage_wc_holo.sh` (job 150456447) staged ranks 4-5 with the GTP HETATM lines removed.
6. **Relax.** `scripts/run_openmm_ahs.sh` (job 150456449): `scripts/run_openmm_variant.py`, amber14-all,
   unrestrained, `--openmm-iter 20`.
7. **Restore and arbitrate.** `scripts/run_restore_arbitrate_ahs.sh` (job 150456455):
   `scripts/restore_pdb_atoms_and_bfactors.py` then `scripts/clash_arbitrate.py`. Ranks 1, 2, 5 take the relaxed
   model (clashscore 26.8 -> 2.6, 3.1 -> 0.0, 14.5 -> 2.6). Ranks 3 and 4 got worse at 20 iterations
   (22.2 -> 32.5, 21.2 -> 25.9).
8. **Ranks 3-4 rescue.** `scripts/run_openmm_ahs_r34_iter500.sh` (job 150456456) re-ran them at 500 iterations and
   restored them. The held TS859_3 and TS859_4 are these files (checked by coordinates).
   - PARTIAL: the staging copy into `openmm/ahs_r34iter500/in/` ran in the agent session; their clashscores (0.0)
     are quoted from the PROVENANCE and `clash/phenix_arbitration.tsv`, patched in the agent session; no log holds them.
9. **Check.** `scripts/run_check_wc_openmm.sh` runs `scripts/check_wc_after_openmm.py`: the cytosine WC edge of
   ranks 4-5 moves less than 0.55 A in the relaxed RNA (per PROVENANCE).
10. **Formatting.** `scripts/build_casp_submission.py`: one CASP TS file, chain `0`, 5 models, no ligand.
    - The local file `projects/CAMPAIGN/submissions/casp_upload/R2365_DASLAB_AI_HHMI_SRV.pdb` equals
      `submission/R2365TS859_1..5` line for line (audit agrees). Not copied: it is a multi-model file with the
      registration code in its header. The sibling `R2365_DASLAB_AI_HHMI.pdb` there has the same coordinates and is
      not what CASP holds as TS820.
    - PARTIAL: the final build command is not saved. The saved `lsf/run_build_ahs.sh` takes all five ranks from
      the 20-iteration directory and names a method file that no longer exists, so it does not reproduce the held
      ranks 3-4.
