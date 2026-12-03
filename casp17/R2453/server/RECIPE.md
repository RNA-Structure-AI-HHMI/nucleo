# R2453 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

Built 2026-08-01 (server deadline 2026-08-02). The campaign calls this bundle "EXPERT", its name for the target-specific
server arm. CASP holds models 1-5. Every
ATOM record matches MODELs 1-5 of the campaign's `submissions/casp_upload/R2453_DASLAB_AI_HHMI_SRV.pdb` and the files
`picks_v2/R2453/expert_ship/rank_0{1..5}.pdb`. The same coordinates are in the campaign's `R2453_DASLAB_AI_HHMI.pdb`
("interim") and `casp_submission/R2453_expert.pdb`; CASP's TS820 is not that file. The local bundles are not copied:
they carry the group registration line and are not byte-identical to the held per-model files. PARTIAL: the upload
date and time are not recorded.

## Commit and environment

- Fleet predictions (calibrated and exact_balanced): commit `dev:60`, branch
  `dev`, with an uncommitted diff (docs, other campaigns' files, `scripts/rna_predict_select/`,
  `scripts/verify_cxc.py`; none on the prediction path). Env `nucleo`, site modules `cuda/12.8 gcc/12.3`,
  GPU `H200`.
- Atom-template arm: commit `dev:25`, same branch. PARTIAL: its `gitstate.txt`
  records HEAD and checkpoint only, not the uncommitted diff.
- Relax: repo `runner/_postprocess_openmm_worker.py` (last commit before the run `dev:61`), env `nucleo_openmm`.
  Phosphate rebuild: repo `scripts/rebuild_5p_phosphate.py` (last commit `dev:58`). PARTIAL: their working-tree
  state at relax time is not recorded.
- Scoring, selection and formatting ran from the campaign's own scripts, untracked at the time and first committed in
  `dev:28` (2026-09-26). They are copied in `scripts/`.
- Both `fleet_predict.py` (default) and `scripts/single_atomtpl.sh` pass `--inference_dropout True`. The flag was a
  no-op before 2026-10-16 (no dropout applied). A re-run must drop it (refused since 2026-10-24).
- All runs passed the checkpoint id as `--model_name`, so they used 4 recycles (the default then), not 10.

## Checkpoints

- `release_data/checkpoints/calibrated_20260424_re0512/`: `A3_rnaonly_no_tpl_wildcard.pt` (model 1),
  `A3_rnaonly_no_tpl.pt` (2), `A4_rnaonly_tpl.pt` (3).
- `release_data/checkpoints/exact_balanced_20260723/20260723_share_exact_balanced_confidence_ema/crop768_m4_confidence_ema_s6499.pt` (4).
- `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`
  (5), the atom-template / contact conditioning specialist. It is beyond the fleet and is released as the atom template and contacts specialist.

## Steps

1. Inputs (`inputs/README.md`): `bare_input.json`; `R2453_A.a3m` (710 sequences); register-threaded token-3D
   templates (`scripts/build_register_template.py`, twelve core guanines from the 7Q6L / 7Q48 / 7QA2 medoid frames)
   for `R2453_regA`, `R2453_regB`, `R2453_regC14`; and `scripts/build_atom_template.py`, which wrote the three
   core-only atom-template CIFs (273 atoms each) and the conditioning JSON per register. For `regC14` (tract 3 =
   G13, G15, G16, G14 left unpinned) the JSON carries both the atom templates and the token-3D CSV.
2. Pool, 2,100 R2453 predictions:
   - `scripts/submit_all.sh` -> `scripts/single_arm.sh`, spec `calibrated_20260424_re0512_msa_both`, arms regA and
     regB: `fleet_predict.py --n_sample 15 --seeds 101,202,303 --top_n 5 --max_per_ckpt 1 --rank_by plddt
     --postprocess none`, 450 per arm (LSF 153238432, 153238433);
   - the same with `SPEC=exact_balanced_20260723 N_SAMPLE=8`, 20 cells (5 checkpoints x MSA on/off x template
     on/off), 480 per arm (LSF 153238435, 153238436);
   - `scripts/single_atomtpl.sh` with `ARM` = regA, regB, regC14, regC15: `runner/predict_rna.py` on the ITT
     specialist, `--use_msa False --data.template.enable_3D True --data.template.enable_atom_template True
     --data.template.atom_template_inject_mode both`, 20 samples x 3 seeds = 60 per arm (regC14: LSF 153238458; the
     log confirms 273 atoms matched in each of the three slots). PARTIAL: the bsub lines for this arm are not saved.
3. Relax the whole pool: `scripts/relax_whole_pool.py --iters 100,500` (unrestrained OpenMM amber14, `--k 0.0`).
4. Score and pick the variant to ship: `scripts/score_g4_pool.py` on raw and both relaxed sets (detector
   `scripts/g4_metrics.py`), then `scripts/exact_shortlist.py` (exact Phenix clashscore on the top 5 admissible
   predictions per cell) -> `scored_exact.tsv`. Per prediction: among variants with 3 tetrads, 24 Hoogsteen bonds
   (2.4-3.4 A) and 0 inverted ribose centres, those at clashscore <= 2.0, then the least tetrad-III inflation.
   PARTIAL: the scoring calls on the relaxed sets are not logged.
5. Selection, `scripts/select_picks_g4.py --scored scored_exact.tsv --target R2453 --out picks_v2/R2453` (EXPERT):
   - gate: 3 tetrads, 24 bonds, 0 inverted riboses, no tetrad using the siblings' G9-G11 register, exact clashscore
     <= 2.0;
   - hedges reserved: the best register-B model and the best bulged (register C) model, by pLDDT percentile within
     the model's fleet;
   - the other three slots, register A only: two from template-free cells and one from a template-fed cell, by
     within-fleet pLDDT percentile, one per cell, at most three per fleet;
   - hedges appended last, so rank 1 carries register A.
   PARTIAL: the command line is not logged; the table and output names are those on disk.
6. Ship: pLDDT restored to the B-factor column and the 5'-phosphate (P, OP1, OP2) rebuilt onto the relaxed sugar,
   using `finalize()` in `scripts/finalize_bundle.py`; output `picks_v2/R2453/expert_ship/`. Variants: models 1-3
   relax500, 4-5 relax100. No OP3. PARTIAL: the script as saved reads `picks/<T>/<b>_final`; the call that wrote
   `picks_v2/*_ship` is not on disk.
7. Format: `scripts/build_casp_bundle.py --target R2453 --bundle picks_v2/R2453/expert_ship --out
   submissions/casp_upload/R2453_DASLAB_AI_HHMI_SRV.pdb --author <AUTHOR_CODE> --method submissions/method.txt.ai_srv`
   (METHOD text in `scripts/method.txt.ai_srv`). PARTIAL: the exact command is not logged.
8. QC on the built file: repo `scripts/casp_format_check.py` PASS against the campaign's template skeleton (rebuilt
   from the sequence, not downloaded); sequence and coordinate identity to `expert_ship` checked;
   `QC_SHIPPED_picks_v2.tsv`: all five with 3 tetrads, 24 bonds, OST 0/0/0, Phenix 0.00, 0 inverted riboses,
   5'-phosphate vdW overlap -0.47 to -0.50 A.

## Notes

- Model 1 comes from the register-B arm's directory, but its cell is template-free, so the arm only names the run.
- `scripts/build_atom_template.py` is copied as it was, except one comment that cited an internal note was reworded.
- Repo code used and not copied (at the commits above): `fleet_predict.py`, `runner/predict_rna.py`,
  `runner/_postprocess_openmm_worker.py`, `scripts/rebuild_5p_phosphate.py`, `scripts/casp_format_check.py`.
