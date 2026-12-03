# M2435 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

The campaign's gated bundle: the RNA pinned to the free 4PLX crystal, the protein steered onto the triple helix
with an atom-level RNA template plus cross-chain contacts on the contact-specialist checkpoint, and selection by
explicit structural gates on relaxed coordinates rather than by confidence. Built 2026-08-01 (the campaign
called it the "expert" bundle, its name for the target-specific server arm). The local file
`submissions/M2435_DASLAB_AI_HHMI_SRV.pdb` equals TS859 1-5 atom for atom.

The bundle was rebuilt on 2026-08-01 after the workflow's adversarial critic agent reviewed the first one. In our
words, the review (`REVIEW_FEEDBACK.md`, 08:19) found two problems: one model's C8-G37 Watson-Crick pair was broken
by the distance-restraint relax, and an audit did not constrain what it claimed. `RESPONSE_TO_REVIEW.md` (13:24)
records the rebuild. The positional `froz200` relax (step 6) and the strict gates (step 7) come from that rebuild.

Corrections the download forces (one line each):
- `submissions/M2435_DASLAB_AI_HHMI.pdb` (the same coordinates under the AI_HHMI code, 08-01) is not what CASP holds
  as TS820; CASP holds the 08-12 grafted bundle (`../expert/`).
- `PROGRESS.md`, and `RESULT.md` before its 2026-10-03 edit (commit `dev:24`), call the SRV file "upload-ready";
  CASP holds it as TS859 (the current `RESULT.md` says so).

## Code

- Branch `dev`, commit `dev:25` (2026-08-01 00:25).
  - Cells `atc_h3` and `atc_h4b` (01:13, 01:23): clean working tree (their `gitstate.txt`).
  - Cells `esc_h4_a` and `esc_af_b` (09:01) and the relax: an uncommitted diff, saved in the campaign
    (not included). It touches only the OpenMM worker and `runner/postprocess.py`
    (positional atom restraints, `restrain_atoms` / `k_atoms`), the audit script and its schema doc
    (`scripts/rna_predict_select/scorer_spec.schema.md`), not inference. A similar
    `restrain_atoms` capability was committed later in `dev:26` (2026-09-13); PARTIAL: not checked line for line.
  - PARTIAL: the relax jobs (08:41, 13:08) and the formatting wrote no gitstate; the patch state is inferred from the
    09:01 gitstate.
- Environment `nucleo` (inference, relax, scoring), `nucleo_ost` and Phenix for QC.

## Checkpoint

- `release_data/checkpoints/RNAnix-contactspecialist-base_MSA_3DT_atomT_contact_fromscratch_p@0.15_step@7999_ema_0.999.pt`
  (contact and atom-template trained; not a fleet member; released as the contact specialist). Fleet spec
  `../inputs/fleet_specs/m2435_atomtpl_contact.yaml` also ran the ITT checkpoint
  `RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999` in the same cells; no pick came
  from it.

## Steps

1. Token-3D template and slots as in `../base/RECIPE.md` steps 1-2 (`scripts/build_template.py`,
   `scripts/build_inputs.py`): 4PLX for the RNA in one shared [B, C] slot, 6DU4 and 6M1U in separate protein slots,
   protein MSA on (6,571 sequences), RNA a3m query-only. The RNA MSA was left off on purpose: a matched test in this
   campaign found the real 1,058-sequence RNA MSA lowered formation of the C+.G-C triple by 22-29 points.
2. Atom templates (`scripts/build_escalation_inputs.py`, from the 4PLX coordinates in the token-3D template):
   `../inputs/templates/atomtpl_roi.cif` (9 residues: B11-13, C7-9, C36-38; log: 188 atoms matched) and
   `atomtpl_full.cif` (all 60 RNA residues; log: 1,265 atoms matched). Identity residue mappings.
3. Contact hypotheses (weight 1.0, residue level), all on the KA-1 arginine-rich region:
   - `h3` (arm `atc_h3_rrr_doublet`): protein 378, 380, 382 to RNA C7, C37, C38 (9 pairs).
   - `h4` (arms `atc_h4_crac_hoogsteen`, `atcfull_h4`): 382-B7, 383-B9, 385-B12, 386-B13, 383-C35 (5 pairs), the
     third-strand positions that UV crosslinking (CRAC) places at the interface.
   - Arms: `atc_h3_rrr_doublet` and `atc_h4_crac_hoogsteen` = ROI atom template + contacts (both built by
     `build_escalation_inputs.py`); `atcfull_h4` = full atom template + h4 contacts. PARTIAL: no builder is saved
     for `atcfull_h4`'s `bare_input.json`; it is the `at_full` cell with the h4 contacts added.
   - Inputs: `../inputs/json/server/*.bare_input.json`; the harness-written inputs that ran are
     `*.cs_p15_atomtpl.run.json`. Log for every cell: `3 slot(s), 469 mapped tokens`, the contact count
     (`9 pairs` or `5 pairs`, all mapped) and the atom count above.
4. Inference: `scripts/run_arm.sh <cell> <seeds> m2435_atomtpl_contact.yaml 15 <tag>` (`fleet_predict.py`,
   `--n_sample 15 --postprocess none`), 2 checkpoints x 3 seeds x 15 samples per job:
   - `atc_h3` seeds 101, 202, 303 (job 153238476, 2026-08-01 01:13);
   - `atc_h4b` seeds 404, 505, 606 (job 153238485, 01:23);
   - escalation after the first selection came up short (jobs 153238779-784, 09:01): `esc_h4_a` seeds 111, 222,
     333 (job 153238781) and `esc_af_b` seeds 777, 888, 999 (job 153238784).
   - `--inference_dropout True` was passed (fleet default then; a no-op before 2026-10-16; a re-run drops it).
     4 recycles, not 10 (checkpoint id as `--model_name`; `num_recycles: 4` in the JSONs).
   - The whole campaign pool was 2,755 predictions over 32 cells (controls, free, MSA-on, ITT, exact_balanced smoke
     test); only the cells above produced picks.
5. Pre-relax screen: `scripts/screen_pool.py` -> `analysis/pool_screen.tsv` (DSSR triple calls, readout, catalytic
   pocket, protein-domain TM). PARTIAL: the candidate supersets that were relaxed (`picks_superset`, `_superset2`,
   `_superset3`, `_superset4`, and their `_chunks` splits) were built in the session; no script is saved.
6. Relax: `scripts/run_relax_frozen.sh <set> <chunk> 200 triple froz200` -> `scripts/relax_picks_frozen.py`:
   OpenMM amber14, 100 iterations, heavy atoms of B.C12, C.G37 and C.C8 held at their input positions with
   k = 200 kcal/mol/A2, everything else free, retry if the model moved < 0.15 A. Jobs: `picks_superset` c02
   (2026-08-01 08:41), `picks_superset2` c03 (08:41), `picks_superset4` c02, c05, c08 (13:08). Drift 0.38-0.43 A.
   Four other recipes (distance restraints, k = 50) were relaxed in parallel for comparison; none produced a pick.
7. Selection (the triple-site gate follows a point from the M1435 feedback, which the workflow read in the M1435
   records; see `../../README.md`): `scripts/select_final_v3.py` over every relaxed candidate of every superset and recipe (uses
   `screen_pool.py`, `check_triple_planarity.py`, `bundle_diversity.py`, the repo's
   `scripts/rna_predict_select/audit_function_critical.py`, `../inputs/selection/scorer_spec.json` and the RNA
   reference `../inputs/templates/M2435_rna_template.pdb`). Gates, on the relaxed coordinates:
   1. DSSR annotates the triple: a Hoogsteen-class B.C12 / C.G37 pair, no B.C12-C.C38 pair, and a multiplet with
      B.C12, C.C8 and C.G37;
   2. all four H-bonds of the triple <= 3.5 A;
   3. a protein contact to a base atom of the Hoogsteen strand B.U7-U16 from one of 19 residues on the KA-1 face;
   4. no RNA base within 6 A of the NPPF catalytic pocket, no approach under 2 A;
   5. planarity: interplanar angle <= 31 deg, DSSR multiplet planarity <= 0.37 A, third-base offset <= 1.30 A. Then
      rank by a quality score (mostly RNA obedience to 4PLX) and pick greedily with >= 5 A protein CA RMSD between
      every pair (in a common RNA frame). Output `picks/expert/` (the target-specific server arm's folder; manifest
      lists the relaxed and raw files).
8. Format: `scripts/build_casp_submissions.py` (SRV bundle), the same steps as the base arm (pLDDT B-factors,
   rebuilt 5'-phosphate without OP3, chains A / 0 / 1, format check exit 0). AUTHOR code withheld in the copy.
9. Uploaded as DASLAB_AI_HHMI_SRV. PARTIAL: upload time not recorded (file 2026-08-01 15:38; server deadline 08-03).

## What the METHOD text said, against the record

- "An atom-level template over the RNA" holds for all five (ROI template for models 1, 2, 4; full template for
  models 3, 5).
- "Sparse cross-chain distance restraints from the arginine-rich loop (382-388) to the third strand": true for the
  h4 models (2-5). Model 1 (h3) used contacts from residues 378, 380 and 382 to C7, C37 and C38 of the
  Watson-Crick strand, not the third strand.

## Outcome on the shipped coordinates (campaign QC)

All five: triple annotated by DSSR with all four H-bonds; a protein base contact through residues 380-386 or 553;
catalytic pocket empty (7.4-18.2 A); OST 0 bad bonds / angles / clashes; Phenix clashscore 0.64-2.11; pairwise
protein CA RMSD 18-51 A (four docking modes). RNA obedience to 4PLX 0.51-0.61, lower than the base arm's 0.60-0.65: in this campaign the relaxed
candidates with the highest obedience (0.78-0.82 in the first superset) mostly placed C12 in the plane of the
adjacent C-G doublet and failed gate 1. The function-critical audit passes (exit 0) on these models and on
their raw parents.
