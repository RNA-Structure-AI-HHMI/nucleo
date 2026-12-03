# R2454 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

Built 2026-08-01 (server deadline 2026-08-02). CASP holds models 1-5. Every ATOM record of each held model equals
the matching MODEL of our local bundle `submissions/casp_upload/R2454_DASLAB_AI_HHMI_SRV.pdb` in the campaign (checked
for this record, 482 atoms per model). That bundle is not copied: it is one multi-model file carrying the group
registration line, so it is not byte-identical to the held per-model files. `casp_submission/R2454_expert.pdb` has
the same coordinates with a placeholder AUTHOR line. Held model 5 is the same model as BASE model 1 (TS488_1),
atom for atom.

## Commit and environment

- `calibrated` and `exact_balanced` pools: commit `dev:60`, branch
  `dev`, uncommitted diff limited to docs, skill files, other campaigns' files,
  `scripts/rna_predict_select/` (function-critical audit and its schema) and `scripts/verify_cxc.py`. No model,
  runner or `fleet_predict.py` change.
- Atom-template arm: commit `dev:25`, same branch (its gitstate records no diff).
  No file under `nucleo/`, `runner/`, `configs/` or `fleet_predict.py` changed between the two commits.
- Env `nucleo`, site modules `cuda/12.8 gcc/12.3`, GPU `H200`, 1 GPU per arm. OpenMM in `nucleo_openmm`,
  OST in `nucleo_ost`, Phenix 2.0-5936, DSSR for the tetrad calls.
- `fleet_predict.py` at this commit passes `--inference_dropout True` by default and `single_atomtpl.sh` passes it
  explicitly. Both ran before 2026-10-16, when the flag was a no-op (no dropout applied). A re-run must drop it (it is
  refused since 2026-10-24).
- The runs passed the checkpoint id as `--model_name`, so they used 4 recycles (the default then), not 10.
- Campaign scripts were untracked at the time and first committed in `dev:28` (2026-09-26); copied in `scripts/`.

## Checkpoints

- `release_data/checkpoints/exact_balanced_20260723/20260723_share_exact_balanced_confidence_ema/`:
  `crop768_m4_confidence_ema_s6499.pt` (model 1), `shape_m2_confidence_ema_s999.pt` (2),
  `scgrid_complex_confidence_ema_s4999.pt` (3).
- `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt` (model
  4): the conditioning specialist used for atom templates. It is beyond the fleet and is released as the atom template and contacts specialist.
- `release_data/checkpoints/calibrated_20260424_re0512/A4_rnaonly_tpl.pt` (model 5).
- The other cells of both fleets (A1-A3 re0512, distill_c5, scgrid_rna) ran and passed models into the candidate set,
  but none was picked.

## Steps

1. Inputs (`inputs/README.md`): `scripts/build_register_template.py --target R2454 --register A --out
   templates/R2454_regA.templates.csv` (copied to `fleet_inputs/R2454_regA/A.templates.csv`), the rMSA as
   `A.a3m`, and `bare_input.json`. `scripts/build_atom_template.py` wrote the three core-only CIFs and
   `atomtpl_input.json`. PARTIAL: the staging commands (MSA copy and check, bare JSON) are not recorded as a script.
2. Pools, each launched by `scripts/submit_all.sh` -> `scripts/single_arm.sh`, i.e. `fleet_predict.py --n_sample N
   --seeds 101,202,303 --top_n 5 --max_per_ckpt 1 --rank_by plddt --postprocess none`:
   - `calibrated_20260424_re0512_msa_both` (10 cells), N = 15, 450 predictions (job 153238431);
   - `exact_balanced_20260723` (20 cells), N = 8 (`N_SAMPLE=8 SPEC=exact_balanced_20260723`), 480 predictions (job
     153238434).
3. Atom-template arm: `scripts/single_atomtpl.sh` with `ARM=R2454_regA`, N = 20, seeds 101,202,303, 60 predictions
   (job 153238448; the first launch, 153238444, failed on the input shape and was relaunched after the fix):
   `runner/predict_rna.py` on the ITT checkpoint, `--use_msa False`, `--data.template.enable_3D True`,
   `--data.template.enable_atom_template True`, `atom_template_inject_mode both`. The log shows all three slots
   matched (273 atoms over 12 residue mappings) and `N_msa 1`. PARTIAL: the bsub line for this arm is not recorded.
4. Relax the whole pool: `scripts/relax_whole_pool.py --iters 100,500` runs `runner/_postprocess_openmm_worker.py
   --k 0.0 --iter N` (OpenMM amber14-all + GBn2 implicit solvent, unrestrained) on every prediction, writing
   `*.relax100.pdb` and `*.relax500.pdb` next to each raw file (6180 runs over both targets, 98.2 % succeeded).
5. Score raw and relaxed: `scripts/score_g4_pool.py` (DSSR tetrads, explicit N1-O6 / N2-N7 cyclic Hoogsteen bonds
   counted in a 2.4-3.4 A window, chi, sugar pucker, ribose chirality at all four stereocentres, register flags)
   -> `scored.tsv`, `research/scored_relax100.tsv`, `research/scored_relax500.tsv`.
6. Shortlist and one variant per prediction: `scripts/exact_shortlist.py` (defaults) reads the three scored tables
   and keeps, per cell, the 5 highest-pLDDT predictions that have at least one admissible variant (3 tetrads, 24
   Hoogsteen bonds, 0 inverted riboses), plus the five BASE members whatever their rank. It runs Phenix clashscore
   on every admissible variant (raw, relax100, relax500) of those and keeps one per prediction: among variants with
   clashscore <= 2.0 the one whose 3'-outer tetrad area moved least from raw, otherwise the lowest clashscore.
   Output `scored_exact.tsv` (121 R2454 rows). Confidence is carried from the raw prediction.
7. Select: `scripts/select_picks_g4.py --scored scored_exact.tsv --target R2454 --out picks_v2/R2454` (PARTIAL: the
   command is not logged; the table is inferred from the picks' clashscores, which equal its `clashscore_exact`).
   Gate: 3 tetrads, 24 Hoogsteen bonds, 0 inverted riboses, no tetrad of the siblings' G9-G10-G11 register, Phenix
   clashscore <= 2.0. Then 3 picks from template-free cells and 2 from template-fed cells, ranked by pLDDT
   percentile within each fleet (the fleets' pLDDT scales differ), one per cell and at most 3 per fleet. All five
   picks are register A (the only register R2454 can form) and all ship the relax100 variant.
8. Finalise: restore per-atom pLDDT from the raw prediction into the B-factor column and rebuild the 5'-phosphate
   (P, OP1, OP2) on the relaxed sugar with `scripts/rebuild_5p_phosphate.py` (repo), via `finalize()` in
   `scripts/finalize_bundle.py` -> `picks_v2/R2454/expert_ship/`. PARTIAL: `finalize_bundle.py` as copied reads
   `picks/<T>/<bundle>_final/`; the call that wrote `picks_v2/*_ship/` is not recorded.
9. QC on the shipped files: `PICKDIR=picks_v2 scripts/qc_ship.py` -> `QC_SHIPPED_picks_v2.tsv`. All five: 3 tetrads,
   24 Hoogsteen bonds, OST 0 bad bonds / 0 bad angles / 0 clashes, Phenix clashscore 0.00-1.39, 0 inverted riboses,
   5'-phosphate vdW overlap -0.41 to -0.51 A (clear).
10. Format: `scripts/build_casp_bundle.py --target R2454 --bundle picks_v2/R2454/expert_ship --out <file> --author
    <AUTHOR_CODE> --method scripts/method.txt.ai_srv`: chain `0`, residues 1-22, 482 atoms per model, `PARENT N/A`,
    residue 1 with P/OP1/OP2 and no OP3. Checked with the repo's `scripts/casp_format_check.py` against the
    reconstructed template skeleton (PASS); model sequences and coordinates checked against the ship files.
    PARTIAL: the exact command line is not logged.

## Notes

- The METHOD text uploaded is `scripts/method.txt.ai_srv` (it describes the R2453 register hedge too, because one
  text served both targets).
- `scripts/build_atom_template.py` is copied as it was except that a note-file reference in its docstring was
  removed.
- Repo-level code used and not copied: `fleet_predict.py`, `runner/predict_rna.py`,
  `runner/_postprocess_openmm_worker.py`, `scripts/rebuild_5p_phosphate.py`, `scripts/casp_format_check.py`.
- The first bundle (`picks/`) selected on raw coordinates and shipped relaxed ones; it was replaced by `picks_v2/`
  before upload and is not part of this record.
