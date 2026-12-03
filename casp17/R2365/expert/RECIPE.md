# R2365 expert arm (TS820, DASLAB_AI_HHMI): recipe

The 2026-06-15 "v2" bundle, RNA + GTP. Five models, one per candidate recognition cytosine (C43, C46, C19, C42, C17),
each the most tertiary-rich prediction at that site that passes a mechanism screen built from a published abstract.
Model 1 is a MassiveFold AlphaFold3 model; models 2-5 are Nucleo models steered with an atom-level G-C template (plus
contacts or an ITT-overfit checkpoint). Relaxed with OpenMM with the backbone and GTP restrained. CASP also holds a
ligand-pose (LG) file for the same five models. Built 2026-06-09..15 in `projects/CAMPAIGN/`.

## Code

- Run-time: branch `dev`, HEAD `dev:05` (2026-06-11) plus uncommitted changes to `fleet_predict.py`
  (per-checkpoint `use_contact` / `use_atom_template` flags; before them the runner forced contacts and atom
  templates off) and `nucleo/data/infer_data_pipeline_rna.py` (atom-level contact keys `atom_i` / `atom_j`).
  Commit `dev:50` (2026-06-16) holds these changes plus a later change to `nucleo/data/dataset_rna.py` (ITT
  ligand supervision) that was not part of the run-time diff.
  - PARTIAL: a gitstate file exists only for the contact-steered pool (`fleet_outputs/_gitstate/`), which fed no
    shipped model. For the shipped cells the state above is inferred from that file and the commit dates.
- Campaign record: committed in `dev:51` (2026-06-16, after the upload). The submission notes still say
  `<PENDING-COMMIT>`. No tag.
- Environments: `nucleo` (inference, DSSR scoring, CASP build); `nucleo_openmm` (GTP-aware relax:
  amber14-all + GAFF2 via openmmforcefields / OpenFF); an RDKit env for the LG file; Phenix MolProbity clashscore.
- Checkpoints (none of them in the fleet; the ITT_contact specialist is released as the atom template and contacts specialist, the overfit checkpoint is not released):
  - `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`
    (the "ITT_contact" specialist trained to follow MSA, 3D templates, atom templates and contacts): models 2, 3, 5,
    and the starting point of model 4's overfit.
  - The ITT-overfit C42 checkpoint, step 19 (project-local, not released): model 4.

- Copied scripts: `scripts/selection/count_purine_interactions.py` and
  `scripts/relax_and_format/relax_holo_gtp_bb.py` differ from the campaign originals in one docstring line each,
  where a reviewer quote was replaced by a paraphrase.

## Steps

1. **Inputs.**
   - MSA: the same 51-sequence family alignment as the other arms (`inputs/msa/R2365_family.a3m`).
   - Atom templates `inputs/atom_templates/{GC,CG}_pair_baseribose.cif`: one G-C Watson-Crick pair, chain A res 2 =
     cytosine, chain B res 7 = guanine, phosphate atoms removed. Mapped onto the target cytosine and the GTP.
     PARTIAL: the source of the pair geometry and the step that removed the phosphates are not recorded.
   - `inputs/expert_inputs/atomtpl_br_C{19_CG,42_GC}.json`: sequence + `CCD_GTP` + the atom template mapping.
     PARTIAL: no saved script writes these. The saved `build_atomtpl_inputs.py` writes the same JSON with the
     full-pair template (`*_pair_cWW.cif`); the `_br` files differ only in the CIF name.
   - `scripts/inputs/build_v8b_inputs.py` (seed 8888): per cytosine, the `atomtpl_br` input plus 11 stem pin
     contacts (1-7/54-60, 25-28/33-36) plus "engulfment" contacts from GTP atoms N9, C4, C5 to a random subset of
     6-14 loop residues (15 random configs per site, plus one data-driven one). Shipped cells:
     `inputs/expert_inputs/v8b_C46_r02.json` and `v8b_C17_r14.json`.
   - Absolute paths in the copied JSON files are rewritten to relative ones; the MSA is attached at run time from
     `INPUT_MSA_DIR`, so it is not named in the JSON.
2. **Atom-template pool (model 3).** `scripts/runs/single_atomtpl.sh` with `VARIANT=br_`,
   `POOL_DIR=atomtpl_br_outputs`, `C=19`, `TPL=CG` (LSF job 151112484): `fleet_predict.py`, spec
   `inputs/fleet_specs/atomtpl_msaon.yaml` (ITT_contact, MSA on, atom template on, contacts off), seeds 404, 505,
   606, `N_sample` 5. Model 3 = seed 505 sample 4.
   - The v2 PROVENANCE names `atomtpl_contact_msaon.yaml`. The job log shows `atomtpl_msaon.yaml`; the input has
     no contacts, so the two would run the same.
   - PARTIAL: `submit_all.sh` does not pass `VARIANT` / `POOL_DIR`; they were exported by hand before submission.
3. **ITT-overfit checkpoint and pool (model 4).**
   - Motif: `scripts/inputs/build_r2365_motif.py` takes the C42 pick of an earlier bundle (`bundle_v5/raw/M1_C42.pdb`
     = atom-template pool C42 GC, seed 404 sample 0) and writes the RNA residues within 6 A of the GTP base, C42
     itself and their sequence neighbours (20 residues) to `inputs/itt_C42_motif/{seq.csv,coords_motif.csv}`. The
     GTP is not supervised.
   - Train: `scripts/runs/train.sh` with `SITE=42` (via `submit_train.sh`; job 151112541). `runner/train_rna.py`
     from the ITT_contact checkpoint, `itt_motif`, constant lr 3e-4, 20 steps, checkpoint every 5,
     diffusion loss only (weight 4.0), no EMA, MSA / templates / chemical mapping off. Step 19 is used.
   - Inference: `scripts/runs/infer_tpl.sh` with `SITE=42 TPL=GC` (job 151112556). It writes the spec
     `inputs/fleet_specs/itt_tpl_C42.yaml` (MSA on, atom template on, contacts off) and runs `fleet_predict.py` on
     `atomtpl_br_C42_GC.json`, seeds 404, 505, 606, `N_sample` 5. Model 4 = seed 404 sample 2.
4. **Engulfment pool (models 2 and 5).** `scripts/runs/infer_v8b.sh` with `SITE=46` (job 151115543) and `SITE=17`
   (job 151115539): every v8b config of that site, spec `inputs/fleet_specs/v8b_base.yaml` (ITT_contact, MSA on,
   contacts on, atom template on), seeds 404, 505, 606, `N_sample` 5. Model 2 = `C46_r02` seed 505 sample 3;
   model 5 = `C17_r14` seed 505 sample 4.
   - All Nucleo runs passed `--inference_dropout True` (the `fleet_predict.py` default); it was a no-op before
     2026-10-16, so no dropout was applied; a re-run drops it. All ran 4 recycles, not 10.
5. **MassiveFold pool (model 1).** 8,040 AlphaFold3 models from MassiveFold, received as one archive (not
   included). Not run by us. Model 1 = `Model_1503_af3_basic_af3_seed_670076_sample_2_pred_977.cif`.
   AlphaFold3 writes the ligand as `LIG_B` with generic atom names; it was renamed to GTP names by graph
   isomorphism before scoring.
   - PARTIAL: the name map was a temporary file (`/tmp/lig_map.json`, read by `screen_massivefold.py` and
     `build_top5.py`); the code that built it is not saved.
6. **Mechanism screen** (`scripts/selection/`), on holo predictions of all pools: about 3,500 Nucleo predictions
   from the contact, atom-template, ITT and v8b pools, the 1,635-prediction ablation pool without stem pins, and the
   8,040 MassiveFold models:
   - gate: the GTP guanine in a Watson-Crick pair with a cytosine, by DSSR and by geometry
     (`score_pocket_mechanism.py`);
   - benchmark: 3 or more stacking and 2 or more pairing partners on the GTP base, thresholds taken from purines
     bound by RNA in the PDB (`count_purine_interactions.py`, `dssr_stacking.py`, `combined_screen.py`);
   - tertiary: at least one base triplet and one base quartet within 12 A of the GTP (`pocket_multiplets.py`);
   - the same for the unpinned pool (`screen_pool_full.py`) and the MassiveFold pool (`screen_massivefold.py`).
   - PARTIAL: the exact command lines (globs) of the screens are not saved; the outputs are the campaign's
     `analysis/*.tsv`.
7. **v1 selection (06-13).** `scripts/selection/build_top5.py`: among models passing all of step 6 with a G-C
   ring-plane angle under 35 degrees, the best per cytosine by (triplets + quartets, quartets, two-sided stacking,
   clean pair, pLDDT, stacking); top 5 sites, with at least one MassiveFold model. Result: C43 (MassiveFold), C46,
   C19, C42, C14. The v1 bundle was uploaded on 06-13 (an earlier upload that day was rejected for primes in the
   HETATM atom names). CASP no longer holds v1.
8. **v2 swap (06-15).** After the expert reviewed a six-site Nucleo bundle, C14 was replaced by the C17 model of that
   bundle (the same file as model 5 here); the other four picks are unchanged. The five sources were copied to
   `submission_v2/raw/M{1..5}_*.pdb` (model 1 converted from CIF with GTP names).
   - PARTIAL: the swap and the copy were done by hand.
9. **Relax.** `scripts/relax_and_format/relax_holo_gtp_bb.py` (env `nucleo_openmm`) on each raw model: amber14-all
   for the RNA, GAFF2 for the GTP, positional restraints of 10 kcal/mol/A^2 on the RNA sugar-phosphate atoms and on
   every GTP atom, bases free, minimised to convergence (`max_iter 0`). Then `restore_gtp_names.py` (CCD atom
   names) and `restore_triphosphate.py` (puts back the predicted triphosphate, which GAFF compressed).
   Clashscore raw -> relaxed: 27.8 -> 1.5, 37.5 -> 10.2, 23.3 -> 3.0, 40.6 -> 9.1, 27.9 -> 5.1.
10. **Restore and format.**
    - Strip the GTP and run `restore_pdb_atoms_and_bfactors.py` (5'-phosphate, pLDDT B-factors) into
      `casp_staging/restored/`.
    - `build_casp_submission.py` writes the TS file (chain `0`); `add_gtp_to_ts.py` adds the relaxed GTP as HETATM
      residue `l01`, chain `1`, with prime-free atom names (CASP rejects primes in HETATM names).
    - `build_casp_lg.py` (RDKit env) writes the PFRMAT LG file: the TS receptor block plus the GTP as an MDL block
      with bond orders from the GTP SMILES.
    - The held TS820 RNA atoms equal `casp_staging/restored/`, and its GTP atoms equal `submission_v2/relaxed/`
      (checked by coordinates; the audit agrees on the whole bundle).
    - The held LG820 files carry the same coordinates as our `R2365_DASLAB_AI_HHMI_LG.txt`; CASP rewrote the
      `LIGAND` and `TER` records and the bond list.
    - Our local TS and LG files are not copied: they are multi-model files with the registration code in the
      header, so they are not byte-identical to the held files.
