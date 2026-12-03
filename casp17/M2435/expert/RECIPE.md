# M2435 expert arm (TS820, DASLAB_AI_HHMI): recipe

The held bundle is the "interim" grafted bundle (iteration 2), built 2026-08-07 and uploaded 2026-08-12 per
`RESULT.md` (see step 8): five
already-relaxed models from two earlier bundles, with the C+.G-C triple replaced by 4PLX crystal coordinates and
re-relaxed with those three residues pinned. The local file
`submissions/casp_upload/M2435_DASLAB_AI_HHMI_interim.pdb` (identical copy in `expert_review_iter02_grafting/`)
equals TS820 1-5 atom for atom; it is not copied here (one multi-model file with the registration code in its
header).

Corrections the download forces (one line each):
- `PROGRESS.md` never records this upload and names the 08-01 `M2435_DASLAB_AI_HHMI.pdb` (a copy of the server
  bundle) as the AI_HHMI file; `RESULT.md` recorded it only from its 2026-10-03 edit (commit `dev:24`), with the
  METHOD caveat below. CASP holds the grafted bundle.
- The METHOD text says the RNA was conditioned only by an atom template, with no token template and no contacts.
  All five parents had the token-3D [B, C] RNA slot and contacts; models 1, 4 and 5 had no atom template at all.
- The iteration-2 brief says no contact restraints were used on these arms; all five parents used contacts.

## Sources of the five models

| model | parent (relaxed) | raw prediction | conditioning of the parent |
|---|---|---|---|
| 1 | M1435 expert round 2, model 1 (= M1435 TS820_1) | M1435 grid `g5_rrr_blunt`, seed 202, sample 7 | token-3D 4PLX + 6DU4 + 6M1U (`M1435_v2_template.cif`), 4 contacts (382-B16, 383-C42, 385-C3, 386-C4), no atom template |
| 2 | this campaign's server model 4 | `atc_h4_crac_hoogsteen`, seed 333, sample 7 | token-3D, ROI atom template, 5 h4 contacts |
| 3 | this campaign's server model 1 | `atc_h3_rrr_doublet`, seed 101, sample 3 | token-3D, ROI atom template, 9 h3 contacts |
| 4 | M1435 expert round 2, model 3 (= M1435 TS820_3) | M1435 grid `g2_clamp_ssA`, seed 209, sample 0 | token-3D, 8 contacts (RRR to the triple at 1.0, MTD groove to the A-rich tract at 0.6) |
| 5 | M1435 expert round 2, model 4 (= M1435 TS820_4) | M1435 grid `g8_rrr_P1junction`, seed 208, sample 13 | token-3D, 4 contacts (382-C2, 383-C1, 385-B17, 386-B18) |

Every parent came from the contact specialist
`release_data/checkpoints/RNAnix-contactspecialist-base_MSA_3DT_atomT_contact_fromscratch_p@0.15_step@7999_ema_0.999.pt`,
with the protein MSA (6,571 sequences) and query-only RNA a3m. The M1435 and M2435 sequences are identical.

## Code

- Models 2 and 3: see `../server/RECIPE.md` (commit `dev:25`, branch `dev`).
- Models 1, 4, 5, inference (M1435, 2026-07-17): HEAD `dev:11` plus the then-uncommitted
  `template_slot_groups` change, committed afterwards as `dev:10` (2026-07-20). The cell gitstate files record
  HEAD only, not the diff (PARTIAL).
- Models 1, 4, 5, M1435 round-2 relax (2026-07-29): PARTIAL: no gitstate recorded.
- Graft and re-relax (2026-08-07): PARTIAL: no gitstate; the branch tip was still `dev:25`, and the positional
  restraint code was an uncommitted patch (see `../server/RECIPE.md`; the patch file is not included).
- Environment `nucleo`; DSSR for the triple calls.

## Steps

1. Raw predictions.
   - Models 1, 4, 5: M1435 contact grid, `scripts/m1435_parents/prod_v2_seeds.sh <cell> <seeds> fleet_specs_contact.yaml 20 <tag>`
     (`fleet_predict.py`, `--n_sample 20`, seeds 201-203 for g5 and 207-209 for g2 / g8; fleet spec
     `../inputs/fleet_specs/m1435_fleet_specs_contact.yaml`; inputs `../inputs/json/expert_m1435_parents/`,
     template `../inputs/templates/M1435_v2_template.cif`). PARTIAL: LSF job ids are not in the copied records.
   - Models 2, 3: `../server/RECIPE.md` step 4.
   - All runs passed `--inference_dropout True` (fleet default then; a no-op before 2026-10-16; a re-run drops it)
     and used 4 recycles, not 10.
2. Parent relax.
   - Models 1, 4, 5 (M1435 round 2): `scripts/m1435_parents/relax_picks_cgc_m1435.py` with flat-bottom restraints on
     the C+.G pair (`B:12:N3-C:37:N7`, `B:12:N4-C:37:O6`, `B:12:O2-C:37:N7:3.10:3.70`), 100 iterations, then
     `scripts/m1435_parents/arbitrate_relax.py` chose per model: k = 1e5 kJ/mol/nm2 for models 1 and 5, 2e4 for
     model 4. Output `20260720_CASP17_M1435_expert/final/shipped/`. Selection of those five in M1435 is recorded in
     that campaign (`PROVENANCE_R2.md` there); its scripts are not copied here.
   - Models 2, 3: positional relax `froz200` (`../server/RECIPE.md` step 6).
3. Graft: the 4PLX C+.G-C triple (B.C12, C.G37, C.C8; 63 heavy atoms) was superposed onto each model by that
   model's own C8-G37 Watson-Crick pair and its coordinates written in; nothing else changed (checked here: the
   grafted inputs `interim/graft_in/` and `interim/graft_in_m2435/` differ from their parents only in those 63
   atoms). PARTIAL: the graft script is not saved.
4. Re-relax with arbitration: `scripts/arbitrate_graft_relax.py --picks interim/graft10 --out interim/graft10_arbitrated`
   (inputs: the ten grafted models, the five M1435 round-2 and the five M2435 server models). OpenMM amber14 via
   `runner/postprocess.py::_run_openmm`, the three grafted residues pinned at k = 400 kcal/mol/A2, for 50, 100,
   200 and 400 iterations; per model, keep the variant that first repairs all six phosphodiester bonds at the graft
   junctions (O3'-P 1.40-1.80 A), then has no C12-C38 pair, a DSSR multiplet, all four H-bonds <= 3.5 A, drift
   <= 0.60 A, and the lowest C12 tilt. Iterations chosen for the shipped five: 50, 50, 100, 200, 200 (drift from
   the grafted input 0.20, 0.14, 0.30, 0.52, 0.55 A). Helpers in `scripts/helpers/` (`dssr_cgc_pair.py`,
   `coplanarity.py`, `triple_rmsd.py`, from the M1435 expert campaign). PARTIAL: no log of the exact command; the
   paths are read from `interim/graft10_arbitrated/arbitration.json`.
   - An earlier fixed-setting pass (k = 400, `relax_picks_frozen.py`, `interim/graft_relaxed*`) was superseded by
     the arbitration and fed nothing downstream.
5. Menu and picks: `scripts/compare_grafted_bundles.py` scored and pooled the ten, removed near-duplicate poses
   (protein CA RMSD in a common RNA frame) and proposed a set; eight were kept (`interim/final8/`, models in
   `expert_review_iter02_grafting/models/`), and five were ordered for upload: menu models 01, 07, 04, 02, 03 =
   TS820 1-5. PARTIAL: the staging of `interim/final10`, `final8` and `casp5` and the choice and order of the five
   were done in the session; no script is saved.
6. Expert review of the eight-model menu (see `../README.md`): approved the five and the graft-and-pin approach.
7. Format: `scripts/build_casp_mixed.py --relaxed interim/casp5/relaxed --raw interim/casp5/raw --author <code>
   --method submissions/method_interim.txt --out submissions/casp_upload/M2435_DASLAB_AI_HHMI_interim.pdb`
   (imports `scripts/helpers/build_casp_m1435.py` and `phosphate_geom.py` from the M1435 campaign): pLDDT B-factors
   from the raw parents, 5'-phosphate (P, OP1, OP2) rebuilt, protein `A`, RNA `0` and `1`, no STOICH record. PARTIAL:
   the command is reconstructed from the script's usage and the file names; no log is saved.
8. Uploaded to DASLAB_AI_HHMI (human deadline 2026-08-13), replacing whatever the AI_HHMI slot held. PARTIAL: the
   date 2026-08-12 comes from `RESULT.md`, written on 2026-10-03; no upload log is saved, and the only
   contemporaneous trace is the expert feedback file of the iteration-2 review, dated 2026-08-12 00:26.

## Outcome on the shipped coordinates (`interim/final10/qc.tsv`)

All five: C+.G-C annotated as a multiplet, no C12-C38 pair, all four H-bonds <= 3.5 A, graft junctions intact;
OST 0 bad bonds / angles / clashes; Phenix clashscore 0.09-1.65; protein base contacts to the site from 1-5 face
residues (model 5 the weakest, one residue); RNA obedience to 4PLX 0.51-0.71. The near-zero C12 "tilt" quoted in
the iteration-2 brief follows from the crystal coordinates being pinned, so it is not evidence of prediction
quality.
