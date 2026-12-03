# R2453 expert arm (TS820, DASLAB_AI_HHMI): recipe

We built this bundle ("bundle v11") with Nucleo code, working from the campaign folder as of 2026-08-03, and uploaded
it on 2026-08-14 (human deadline 2026-08-15). It replaced an interim TS820 upload that the campaign built on
2026-08-01 from the server models. CASP holds models 1-5. Every heavy atom of each held file matches MODELs 1-5 of our
upload file `R2453_DASLAB_AI_HHMI_human.pdb` (src:8731953ce796) and the per-model files `ranked/rank_0{1..5}.pdb`
beside it, which are byte-identical to the five bundle slot files (our submission note lists their sha256). We do not
copy the upload file: it carries the group registration line. CASP cancelled R2453 (wrong sequence), so these models
will not be assessed.

| model | bundle slot | hypothesis |
|---|---|---|
| 1 | `slot5_synG16_incore_regC15` | register C15: G15 bulged, G16 syn inside the 3'-outer tetrad (sampled) |
| 2 | `slot4_conf2b_synG16_stacked_regA` | register A, G16 a syn residue stacked on the 3'-outer tetrad (G16 base turned by hand) |
| 3 | `slot1_plain_regA_conf1` | plain register A, G16 at the rim |
| 4 | `slot2_plain_regA_cap16` | plain register A, G16 capping the 3'-outer tetrad in anti (ITT) |
| 5 | `slot3_plain_regB` | plain register B, G13 everted |

## Expert review (summarised)

From 2026-08-03 to 2026-08-14 we reviewed successive bundles (v3 to v11) with an RNA structure expert.
The expert asked for several core guanines with C2'-endo sugars, for a syn guanine in the core, for a hedge against a
whole syn tetrad, for the register with G14 bulged, and for a survey of puckers and syn bases across deposited RNA
and DNA quadruplexes. We answered with ITT and atom-template arms; bundles v5 to v10 added models with
four to seven C2'-endo core sugars and, from v9, an all-syn tetrad. The expert then read R2453 as a lock mutant of a
parent construct in which a bulged residue 16 is syn and stacks on the 3'-outer tetrad ("conformation 2b"). v11
drops the C2'-endo-rich and all-syn models and keeps two models for that reading (ranks 1 and 2) and three plain
all-anti models (ranks 3 to 5).

## Code and environment

- Our checkout of the development repository. PARTIAL: no commit, branch or gitstate is recorded for
  any run.
- Environments `nucleo` (inference, scans), `nucleo_openmm` (relax), `nucleo_ost` (OpenStructure). We set our own
  `$NUCLEO_DATA_ROOT` because the shared CCD pickle needed a newer RDKit than our inference env had.
- `scripts/relax_restrained.py` calls `runner/_postprocess_openmm_worker.py` with `--restrain-pair` and `--k-pair`.
  PARTIAL: the worker version that took those flags is not recorded.
- `scripts/itt_step45_deep.sh` passes `--inference_dropout True`. The flag was a no-op before 2026-10-16 (no dropout
  applied); a re-run drops it.

## Checkpoints

- Model 4: an ITT checkpoint we trained for 60 steps from
  `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt` (the atom
  template and contacts specialist). We do not release the ITT checkpoint.
- Model 1: likely the same base checkpoint, through the server campaign's atom-template arm (step 4).
- Models 2, 3 and 5: PARTIAL: not recorded. Their sources are predictions in the expert-arm pool (8,880 R2453
  predictions: the server campaign's 2,100 plus the later expert arms).

## Steps

1. Interim (2026-08-01): the campaign built a TS820 file with the server models (`../server/RECIPE.md`) to hold the
   slot. Step 12 replaced it.
2. Model 4, ITT (2026-08-04).
   - Training, `scripts/itt_v01b.sh`: `runner/train_rna.py` from the base checkpoint above, lr 3e-4 constant, 60
     steps, a checkpoint every 5 steps, diffusion loss only, EMA off, all conditioning off, dataset
     `rna_overfit_motif` with `itt/v01b/coords_motif.csv`. The target supervises five residues, the 3'-outer tetrad
     G3, G10, G15, G22 and a capping G16; we built it from a model with an intact tetrad ring and
     spliced in a capped G16 pose moved 1.0 A inward. PARTIAL: the script that built `coords_motif.csv` is not saved.
   - Sampling input, `scripts/build_regA_cap16.py --no-g16`: the 12 core guanines of the 7Q6L and 7Q48 signature
     frames as atom templates, mapped for register A, nothing at residue 16, plus the register-A token-3D CSV
     (`../inputs/atom_templates/input_R2453_regA_core12_nog16.json`). PARTIAL: that input names the campaign's
     `templates/R2453_regA.templates.csv`, which the copy does not hold; `../inputs/templates/R2453_regA.templates.csv`
     is the server arm's file of that name.
   - Sampling, `scripts/itt_step45_deep.sh`: `runner/predict_rna.py` with checkpoint `44.pt` (step 45, the best ring
     in the per-step sweep), seeds 101, 202, 303, 404, 505, 606, 20 samples each, MSA off, token-3D and atom template
     on, `atom_template_inject_mode both`, no postprocess.
   - Relax, `scripts/relax_itt.sh`: OpenMM worker at k 0 and k 10000, 20, 100 and 500 iterations.
   - The result entered bundle v3 as `slot2_regA_ITTcap` (OpenMM header dated 2026-08-04, B-factor 0.00 on every
     atom). v11 slot 2 equals it on all 480 heavy atoms. PARTIAL: the source sample, the relax variant and the pick
     rule are not recorded, and the per-step sweep pools (`itt_v01_sample.sh`, not copied) could also hold the source.
3. Model 1 entered bundle v4 as `slot5_regC15_synG16` (OpenMM header dated 2026-08-07, uniform B column). The
   campaign tracker describes the bundle's model 5 of 2026-08-10 with G16 in the core at chi 89 and G15 bulged
   at chi 63; the held model 1 has 89.1 and 62.6. PARTIAL: the relax script and settings are not recorded.
4. Model 1 source. PARTIAL: no file names it. Among the server campaign's 2,100 scored R2453 predictions, one has
   register C15 with G15 and G16 both syn: `atomtpl__R2453_regC15` seed 202 sample 14 (its pLDDT 86.35; the held
   B-factor mean is 86.34, a proxy). That arm ran `../server/scripts/single_atomtpl.sh` on the base checkpoint above
   with MSA off. The copy holds no pool coordinates, so the match is unconfirmed.
5. pLDDT restore, `scripts/build_bundle_v5.py` (2026-08-10): for the v4 models with a uniform B column (slots 2 and
   5, which became v11 models 4 and 1) it found the source prediction by C1' RMSD across the pools and copied its
   per-atom pLDDT into the B-factors. Bundles v5 to v10 kept both models.
6. Pool scans (2026-08-14), over every R2453 prediction in the expert-arm pool, matched on sequence:
   - `scripts/scan_conf2b.py`: register-A models with G16 spare, syn and stacked on the 3'-outer tetrad (height
     2.9-4.3 A, lateral offset at most 5.0 A, the window around 8Q4O's bulged A5): none. It also lists plain
     register-A and register-B models (three closed planar tetrads, no syn core guanine).
   - `scripts/scan_g16_marginals.py`: of 4,159 closed planar register-A models with G16 spare, 567 have G16 syn,
     555 have it stacked, 0 have both.
7. Model 2: `scripts/build_conf2b.py --src <prediction> --out ...` on three stacked register-A predictions
   (`itt/conf2b/cand0`, `cand2`, `cand6`): a rigid 180-degree turn of the G16 base about its C1'-N9 bond, which
   moves no other atom (chi -122.4 to +57.6 on the shipped one). `scripts/relax_conf2b.sh` relaxed all three with
   `scripts/relax_restrained.py --iters 10,25,50,100,250`: OpenMM with flat-bottom restraints on the 24 Hoogsteen
   bonds (window mean +- 2 sd over the 60 NMR frames of 7Q6L, 7Q48, 7QA2, k 100000), no positional restraint and no
   restraint on G16. G16 stayed syn (chi +57 to +68) and stacked (3.5-3.9 A) across the sweep; the held model has
   chi +64.3. The method text calls this relax unrestrained; the restraints held the tetrad bonds and left G16 free.
   PARTIAL: the source predictions of the three candidates, the chosen candidate and the chosen iteration count are
   not recorded.
8. Model 3: `scripts/relax_conf1.sh` relaxed `itt/conf1/conf1_raw.cif` with `scripts/relax_restrained.py --iters
   10,25,50,100,250,500` (its header comment repeats that of the v9 relax launcher). PARTIAL: the source of
   `conf1_raw.cif` (likely a plain register-A model from step 6) and the chosen iteration count are not recorded.
9. Model 5. PARTIAL: the source prediction, its relax and the step that wrote the file are not recorded; the file
   has no OpenMM header.
10. Finish of all five slots in `R2453_bundle_v11`:
    - pLDDT B-factors for models 2, 3 and 5. PARTIAL: the step is not recorded; the held B-factors vary per atom
      (69-95).
    - `scripts/inject_5p.py --donor <raw prediction> --files R2453_bundle_v11/slot*.pdb`: P, OP1, OP2 copied from a
      donor residue 1 superposed on O5', C5', C4' (PDBFixer had stripped them in relax), B-factor = residue-1 mean.
      PARTIAL: the donor file is not recorded.
    - `scripts/fix_5p_bonds.py --files R2453_bundle_v11/slot*.pdb`: P moved along the O5'-P ray to 1.614 A and each
      P-OP bond set to 1.517 A, angles kept. The held files have P-O5' 1.614 A in all five.
11. Checks on the five slot files (2026-08-14, numbers from our submission note):
    `scripts/verify_v11.py --bundle R2453_bundle_v11` (per-slot hypothesis criteria, measurements from
    `scripts/verify_v10.py`); DSSR 3 tetrads in every model, with register, syn or anti and pucker agreeing with the
    in-house measure on all 60 core guanines; `scripts/ost_stereocheck.py` (env `nucleo_ost`, self-test first) 0 bad
    bonds, 0 bad angles, 0 clashes; Phenix clashscore 0.00; 0 of 440 ribose stereocentres inverted; 0 backbone breaks;
    `scripts/base_planarity.py` every base inside the envelope of the reference NMR structures (worst 0.044 A RMS
    against a reference worst of 0.057 A). PARTIAL: `verify_v10.py` imports campaign helpers that are not copied
    (`audit_bundle.py`, `closure.py`, `final_bundle_table.py`; `g4_metrics.py` is in `../server/scripts/`).
12. Ranking and format: we ranked the sampled conformation-2 model first, the built one second and the
    plain models after them, copied the slots to `ranked/rank_01..05.pdb` and wrote the TS file with
    `scripts/build_casp_bundle.py --target R2453 --bundle <ranked dir> --out ... --author <AUTHOR_CODE> --method
    method.txt`, METHOD text `scripts/method.txt` (16 lines). The repo `scripts/casp_format_check.py` passed against
    the organizer template. PARTIAL: the command is not logged; the file's ATOM and MODEL layout is that of
    `build_casp_bundle.py`. We uploaded a build with a 43-line METHOD and replaced it with a rebuild
    carrying the 16-line text, coordinates unchanged; CASP removes METHOD records, so the held files do not show which
    build CASP kept.

## Notes

- `scripts/build_casp_bundle.py` is the copy in `../server/scripts/` (the same file).
- The copies replace site paths with `$NUCLEO_REPO`, `$NUCLEO_DATA_ROOT` and `$NUCLEO_SCRATCH`, the campaign folder
  with `projects/CAMPAIGN`, environment names with `nucleo`, `nucleo_openmm` and `nucleo_ost`, and the cluster module commands with
  `: site_modules`, and drop warning glyphs. `scripts/scan_conf2b.py` names the hypothesis "the expert's" in its
  docstring. Code is unchanged.
- The held models share no atoms with TS859, TS488 or the other files of the campaign folder; they trace to the
  expert arm's own files.
