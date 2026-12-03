# R2341 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

The final pool combines two template inputs: the base arm's 150-prediction fleet pool (template 8UO6) and 60 new
predictions from the two template checkpoints, given four SL-II conformer structures as templates. The top 5 is taken
by pLDDT, one pick per effective checkpoint, and one rank is swapped for 3D diversity in the RRE insert. Built
2026-05-19 in `projects/CAMPAIGN/`.

The campaign PROVENANCE says this bundle was also shipped as DASLAB_AI_HHMI. CASP holds a different TS820 bundle,
the later expert one (see `../expert/`). The download wins.

## Code

- Run-time code: branch `dev`. The logs carry no hash; the last commit before the runs is `dev:29`.
- Recorded commit: `dev:62` (tag `casp17-r2341-final` = `dev:30`, a note-only backfill). Campaign scripts are
  unchanged since then.
- Environment: `nucleo`, site modules `cuda/12.8 gcc/12.3`, `H100`, bf16.
- Checkpoints: `release_data/checkpoints/calibrated_20260424/{A1_complex_no_tpl,A2_complex_tpl,A3_rnaonly_no_tpl,A3_rnaonly_no_tpl_wildcard,A4_rnaonly_tpl}.pt`.

## Steps

1. **Pool 1 (150 predictions).** This is the same fleet run as the base arm, steps 1-2 of `../base/RECIPE.md`:
   - `scripts/single_fleet.sh`, fleet spec `inputs/fleet_spec/calibrated_20260424_msa_both.yaml`;
   - MSA `inputs/msa/R2341_A.a3m`, template CSV `inputs/templates_8UO6/A.templates_8UO6_only.csv`;
   - seeds 101, 202, 303; `N_sample` 5; job 149873064.
2. **Second template set.** `scripts/build_5pdb_template_csv.py` aligns chain R of each PDB the research agent found
   to R2341 locally (Biopython) and moves the C1' coordinates onto the matched positions, leaving the others empty.
   Outputs: `inputs/templates_4SLII/A.templates.csv` and `manifest.json`.
   - The four PDBs are 9C2K, 9E7G, 9E7D and 9E7E: Fab co-crystals of RRE SL-IIB variants, all 72 nt.
   - Placements on R2341: 9C2K 113-147, 9E7G 32-76, 9E7D 113-144, 9E7E 113-147. Each covers 32-45 positions.
   - 9C75 was dropped as a near-duplicate of 9E7G (C1' RMSD 1.5 A).
   - The manifest notes that all of them are in the v341 training PDB list.
3. **Pool 2 (60 predictions).** `scripts/submit_4fresh.sh` launches `scripts/single_predict_4fresh.sh`: 4
   `predict_rna.py` jobs (A2_complex_tpl and A4_rnaonly_tpl, each with MSA on and off).
   - Inputs: `inputs/templates_4SLII/input_4fresh_tpl_{msaon,msaoff}.json`, `template_max_slots` 4.
   - Flags: `--data.template.enable_3D True`, contact / 2D / 1D / atom template off, `--load_strict False`, torch
     triangle kernels.
   - Seeds 101, 202, 303; `N_sample` 5; LSF jobs 149890680-683.
   - The script passes `--inference_dropout True`. That flag was a no-op before 2026-10-16, so no dropout was
     applied; a re-run drops it.
   - The checkpoint id was passed as `--model_name`, so the jobs used 4 recycles, not 10.
   - In the copied JSON files, the absolute MSA and CSV paths are rewritten to paths relative to `inputs/`. The
     original paths are not included.
   - PARTIAL: PROVENANCE names a fleet spec `calibrated_20260424_tpl_only_msa_both.yaml`. No such file exists; the
     four jobs above are the actual runs.
4. **Combined ranking.** `scripts/combined_pool_rank.py` pools all 210 predictions as 14 effective checkpoints (A2
   and A4 count once per pool), ranks them by pLDDT and keeps one pick per effective checkpoint.
   - Raw top 5: A1 MSA-on s101/0, A3-wildcard MSA-off s101/1, pool-2 A2 MSA-on s303/0, A1 MSA-off s303/4 and pool-2
     A2 MSA-off s303/0.
5. **Diversity swap.** Rank 4 (A1 MSA-off s303/4) lies 9.75 A from rank 1, measured as the C1' Kabsch RMSD over
   residues 31-150. It was replaced by pool-2 A4 MSA-off s101/0 (pLDDT 61.1), which lies 21 A or more from every
   other pick.
   - `scripts/rre_basin_analysis.py` computes the matrices that justify the swap. Every pair in the final 5 differs
     by 20.5 A or more.
   - The file order puts the swapped-in model at 4 and pool-2 A2 MSA-off (pLDDT 61.8) at 5.
   - PARTIAL: the swap was the critic agent's call; it and the staging of the five raw PDBs into
     `submissions/candidate_top5_4fresh_swap/` ran in the agent session. No script applies the 10 A rule.
6. **Relax and arbitration.** `scripts/run_openmm_phenix_candidate.sh` (LSF job 149890718) does three things:
   - OpenMM with `scripts/run_openmm_variant.py` (amber14-all, unrestrained, max_iter 100);
   - `scripts/restore_pdb_atoms_and_bfactors.py`, which restores the 5' phosphate and pLDDT B-factors;
   - `scripts/run_phenix_candidate.py`, for raw and relaxed clashscores.

   `scripts/finalize_candidate.py` then picks the lower clashscore per rank: OpenMM on all 5 (raw 7.0-21.5,
   relaxed 0.00-0.17). It writes `final/rank_0{1..5}_final.pdb`.
7. **Formatting.** `scripts/build_casp_submission.py` writes one CASP TS file, chain `0`, 5 models.
   - The local file is `projects/CAMPAIGN/submissions/casp_upload/R2341_DASLAB_AI_HHMI_SRV.pdb`. Its
     models equal `submission/R2341TS859_1..5` atom line for atom line (checked; the audit agrees).
   - It is not copied: it is a multi-model file with the registration code in its header.
   - The sibling `R2341_DASLAB_AI_HHMI.pdb` in the same folder has the same coordinates. CASP does not hold it as
     TS820.

## Not traced

- PARTIAL: a morning version of this bundle (fleet pool only, `strategy_S1cap_combined_plddt`) is described in older
  notes and may have been uploaded first. CASP shows only the last upload, so this cannot be checked.
