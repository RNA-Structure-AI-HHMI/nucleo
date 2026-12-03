# M2415 expert arm (TS820, DASLAB_AI_HHMI): recipe

Expert iteration 2. Starting from the server arm's grid pool and picks, a new 180-prediction run with the -1A
residue left free gave extrahelical-bulge hedges; all five picks were re-minimized with pocket distance restraints,
the 5'-phosphate was rebuilt, and the file was formatted on the server file's atom layout. Built 2026-07-22/23 in
`projects/CAMPAIGN/iterations/iter02_feedback_hedges/` (pool runs in
`projects/CAMPAIGN/`), uploaded 2026-07-23. The same five models are held as R2415s0 TS820.

The campaign's `PROVENANCE.md`, `STATE.md` and `target.md` in the server project say the expert arm was not
submitted; CASP holds it (the audit agrees).

## Code

- Branch `dev`. PARTIAL: no commit or gitstate was recorded (`submission_5/note.txt` says
  `<PENDING-COMMIT>` and a tag `casp17-m2415-final` that does not exist). The new runs (2026-07-22 22:31) and the
  relax (07-23) follow `dev:01` (2026-07-22 01:58); the working tree is unknown. The expert files were committed
  in `dev:23` (2026-07-23 19:55); the on-disk scripts equal that commit.
- `scripts/rebuild_5p_phosphate.py` is a repo-level script (`scripts/` in Nucleo) that changed after the upload
  (2026-07-29, 07-30). The copy here is the version at `dev:04` (2026-07-20), the last commit before the build.
- Environments: `nucleo` (inference, metrics), `nucleo_openmm` (relax), `nucleo_ost` (OST checks).
- Checkpoint: the same ITT-base checkpoint as the server arm,
  `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`.

## Steps

1. **Reused pool.** Models 1, 2 and 5 are server picks: server ranks 1, 4 and 5 (6QX9_Zn s330/12, 6QX9_Zn s331/10,
   4PJO s105/3), chosen by the server's `select_ahs.py` (see `../server/RECIPE.md` steps 1-8).
2. **Free -1A run (180 predictions).** Two new cells built from 6QX9_Zn: `inputs/grid_inputs/grid_freeA.json`
   drops 5'SS residue 3 (the -1A) from the pocket atom template and drops the R1 contact (R2, R3, scaffold and Zn
   kept); `grid_freeA_N4in.json` adds one contact, U1 C11 to ligand N4 at weight 0.5. Run with
   `scripts/single_predict_grid.sh` (`CELL=freeA|freeA_N4in SEED=771|772 NSAMPLE=45`, H200, 2026-07-22), same
   flags as the server grid (`--use_msa False`, `--inference_dropout False`, 4 recycles).
   - PARTIAL: the two inputs were written by hand; no builder is saved.
3. **Score hedges.** `scripts/score_hedges.py` scores the 180 predictions: -1A extrahelical if its distance from the
   flanking base-pair axis is > 6 A and fewer than 30 atoms lie within 4 A of its base (108 of 180); ligand still
   docked (R2 < 6 A, ligand within 2.5 A of the polymer); ranks by pLDDT, then ligand clashes.
   - Model 3 (freeA s771/12) is the top of that list.
   - Model 4 comes from **freeA_N4in seed 771 sample 32**, found by coordinate match (C1' RMSD 0.14 A to the held
     model; 2.10 A to the recorded source). Every record (`work/picks.json`, PROVENANCE, the builder's model list)
     names freeA_N4in s772/1; the pick file was replaced at 23:35 on 07-22 and re-relaxed, with no record of why.
     PARTIAL: the rule that chose s771/32 is not recorded (it is not the top of `score_hedges.py`'s list).
4. **Picks.** Six candidates (`work/picks/`, copies of the raw predictions): m1, m2, m3 (in-bulged triazine flip,
   later dropped), m4, m5, m6. Zn removed into `work/declashed/` (checked: picks minus the Zn ion, nothing else).
   PARTIAL: the copy and the Zn removal were done inline.
5. **Holo-restrained relax.** `scripts/single_holo.sh` runs `scripts/holo_restrain_relax.py <in> <out> <model>
   3000` per pick (L4, 2026-07-23 16:00-16:05): amber14-all + GBn2 + GAFF ligand, backbone position restraints
   10 kcal/mol/A^2, plus flat-bottom distance restraints at 15 kcal/mol/A^2 that pull only when too far:
   R1 (phenol O1 to -1A N6, 3.0 A), R2 (C12 to U1 C10 and C11 N3, 3.3 A), R3 (N2 to U1 C11 OP2, 3.0 A) and the
   G(-2):C11 Watson-Crick pair (three H-bond distances, 2.9 A). The extrahelical models 3 and 4 (m4, m5) omit R1.
   This replaced an earlier free relax plus ligand graft, which kept 12-32 ligand-RNA clashes per model, and a plain
   free relax, which pulled the drug out of the pocket.
6. **Biological models.** `scripts/build_final_models.py` renames the relaxed ligand atoms back by order, restores
   pLDDT B-factors and relabels chains (review numbering) into `review_package/models/`.
7. **Drop m3.** A re-mine of 809 engaged predictions (`work/remine_m3.py`, not copied: it informed the choice
   but produced no model) found 129 in-bulged ones with the flipped triazine; every docked one has 12 or more
   clashes and the clash-free ones have the drug outside the pocket. m3 was dropped and the other five shipped.
8. **Format.** `scripts/build_casp_ai_hhmi.py`: takes the server TS file as an atom-by-atom layout, puts in the
   relaxed coordinates and B-factors, rebuilds P/OP1/OP2/OP3 of residue 1 of both RNA chains with
   `scripts/rebuild_5p_phosphate.py` (internal geometry from the raw pick placed on the relaxed sugar), and writes
   MODEL 1-5 = m1, m2, m4, m5, m6.
   - For model 4 the phosphate geometry was taken from s772/1, the recorded (wrong) source, not from s771/32. All
     five models still have P-O5' 1.57-1.63 A.
   - The local file `.../iter02_feedback_hedges/submission_5/M2415_DASLAB_AI_HHMI.pdb` equals
     `submission/M2415TS820_1..5` atom for atom; it is not copied (registration code in its header, multi-model).
   - In the copied builder the registration code is replaced by a placeholder.
9. **Checks before upload.** OST stereochemistry, Phenix clashscore 0.70-2.89, and a ligand-specific clash count
   (1-5 ligand-RNA clash pairs per model, MolProbity 0.4 A overlap). The format checker's flag on ligand chain `2`
   is a false positive: the accepted server file uses the same scheme.

## Ligand-pose files

`submission/M2415LG820_1..5` come from the CASP ligand tarball. Each is the TS820 model's protein and RNA block plus
the ligand as an RDKit MDL block, with the same coordinates as `M2415TS820_<k>` (checked). PARTIAL: no record
describes building or uploading them.
