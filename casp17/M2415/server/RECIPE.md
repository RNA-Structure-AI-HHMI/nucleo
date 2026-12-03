# M2415 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

A conditioned specialist on one checkpoint: the U1 snRNP arrangement from a per-residue C1'/token-3D template
(6QX9 or 4PJO), the drug pocket from an 8R63 atom template, and the three pharmacophore anchors as contacts; a
600-prediction grid; gates plus gPDE ranking with one isolated-particle hedge; free-ligand relax, then the docked
ligand grafted back. Built 2026-07-06/07 in `projects/CAMPAIGN/`, uploaded 2026-07-07. The same five
models are held as R2415s0 TS859 (chain `0` only, cut out by CASP).

## Code

- Branch `dev`. PARTIAL: no commit or gitstate was recorded. The grid runs (2026-07-06 21:41-22:28)
  follow `dev:12` (2026-07-06 11:49), the last commit on the branch before them; the working tree at run time is
  unknown. Campaign files were committed later in `dev:22` (2026-07-15).
- Environments: `nucleo` (inference, scoring), `nucleo_openmm` (relax). site modules `cuda/12.8 gcc/12.3`, bf16.
- Checkpoint: `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`.
  This is the conditioning-trained base checkpoint (3D templates, atom templates, contacts), not a fleet member and
  not a per-target overfit. It is released as the atom template and contacts specialist.

## Steps

1. **Input.** `scripts/build_input.py` writes `inputs/complex_input.json` (shared with base).
2. **Donor structures** (all public, before the 2026-07-03 release): 6QX9 (cryo-EM, U1 inside the pre-B
   spliceosome), 4PJO (X-ray, minimal U1 snRNP), 8R63 (solution NMR, branaplam bound to the U1:5'SS duplex). 3PGW
   was also built and run but is not in the selection.
3. **Scaffold templates.** `scripts/build_scaffold_template.py` (6QX9) and `scripts/build_scaffold_4PJO.py` align
   each donor chain to its target chain and write a heavy-atom scaffold: all proteins, U1 snRNA residues 15-165
   only (residues 1-14, which pair with the 5'SS, are left free), the 5'SS never templated. 4PJO has no U1-A.
   `scripts/make_c1_scaffold.py` reduces each to one atom per residue named `C1'` (protein CA renamed), which is
   what the token-3D template reads: `inputs/templates/scaffold_{6QX9,4PJO}_c1.cif`.
4. **Pocket template and contacts.** `scripts/build_atom_templates.py` writes `inputs/templates/pocket_V3_pip_phen.cif`:
   8R63 pocket nucleotides (5'SS 2-6, U1 9-12) plus 17 ligand atoms (tetramethylpiperidine and ortho-phenol, the
   parts shared with branaplam) at the 8R63 ligand coordinates; 10 residue mappings. Four contacts: R1 phenol O1 to
   5'SS A3 (the -1A), R2 triazine C12 to U1 C10 and C11, R3 piperidine N2 to U1 C11.
5. **Grid inputs.** `scripts/build_grid_inputs.py` writes one input per cell, `inputs/grid_inputs/grid_<cell>.json`:
   the same pocket template and contacts everywhere; scaffold cells add the C1' scaffold in a unified slot; `_Zn`
   cells add one Zn ion (seats the U1-C zinc finger). Written after the run; the PROVENANCE says it reproduces the
   on-disk inputs, and the copies here are the on-disk files.
6. **Grid inference (600 predictions).** `scripts/single_predict_grid.sh` with `CELL=<cell> SEED=<s> NSAMPLE=<n>`,
   H200, runs `runner/predict_rna.py`: atom template on (`--max_atom_templates 3`,
   `--atom_template_inject_mode both`), contacts on, `enable_3D` on for scaffold cells and off for `off*`,
   `--use_msa False`, `--inference_dropout False`, `N_step 200`, `gamma0 0.8`, `--postprocess.recipe none`.
   - Cells off, off_Zn, 6QX9, 6QX9_Zn, 4PJO, 4PJO_Zn; each one smoke seed at 10 samples (seeds 101-106, jobs
     152006314-319) plus two seeds at 45 (seeds 300/301, 310/311, 320/321, 330/331, 340/341, 350/351, jobs
     152006371-382): 100 per cell.
   - The run-time script differed only in having `N_sample` and `--use_msa` hard-coded; the saved version reads them
     from `NSAMPLE` and `USEMSA` with the same defaults.
   - The checkpoint id was passed as `--model_name`, so the runs used 4 recycles, not 10.
   - PARTIAL: the per-cell submission loop is not saved.
7. **Score.** `scripts/score_pool.py --donor <donor>` per cell into `scores/<cell>.csv` (confidence, ligand
   validity, anchor distances, backbone breaks, pocket and scaffold RMSD). PARTIAL: the per-cell driver is not
   saved.
8. **Select.** `scripts/select_ahs.py` writes `ahs_shortlist.json`:
   gates `min_lig_dist >= 1.5`, `pocket_rmsd <= 2.0`, `scaffold_rmsd <= 3.0` on scaffold cells; anchor gates on
   heavy atoms R1 < 4, R2 < 4, R3 < 5 A; rank by gPDE, then by |R3 - 3.5 A|; greedy ligand-pose clustering at 2.0 A
   after pocket superposition; if no 4PJO pick is in the top 5, the best one replaces rank 5.
   Result (`ahs_top5/manifest.tsv`, files equal to the raw predictions): ranks 1-4 6QX9_Zn (gPDE 0.487-0.489),
   rank 5 4PJO seed 105 sample 3 (gPDE 0.877, the forced hedge).
9. **Relax inputs.** `scripts/build_declashed.py ahs` copies the picks and removes the Zn ion (amber14 has no
   template for it). Written after the run to capture an inline step.
10. **Relax.** `scripts/single_relax.sh` / `scripts/relax_complex.py <in> <out> 3000`, the same recipe as base
    (backbone restrained at 10 kcal/mol/A^2, ligand free); the shipped round is LSF jobs 152007023-027 (L4,
    2026-07-07 04:02). The free relax pushes the ligand 6-8 A out of the pocket; a ligand tether did not hold it.
11. **Graft.** `scripts/graft_ligand.py <relaxed> <declashed> <out>`: superpose the pre-relax pick onto the relaxed
    complex on protein CA and RNA C1', and put the pre-relax ligand back. The anchors survive; the ligand keeps its
    mild over-insertion. Written after the run to capture an inline step (output 2026-07-07 04:10).
12. **Restore.** `scripts/restore_relaxed.py`: 5'-phosphate (with OP3) and pLDDT B-factors back; ligand B 36.0.
13. **Format.** `scripts/build_bundle.py` (same chain scheme as base) with the METHOD text `method.txt.ai_srv`.
    - The local file `projects/CAMPAIGN/submissions/casp_upload/M2415_DASLAB_AI_HHMI_SRV.pdb` (and its
      copy in the expert project's `iter01_ahs_srv_basis/`) equals `submission/M2415TS859_1..5` atom for atom. It
      is not copied: it carries the registration code and is not byte-identical to the held files.
    - In the copied `scripts/build_bundle.py` the registration codes are replaced by a placeholder.

## Ligand-pose files

CASP also holds `M2415LG859_1..5` (in `submission/`), taken from the CASP ligand tarball. Each is the TS model's
protein and RNA block plus the ligand as an RDKit MDL block, with the same coordinates as `M2415TS859_<k>` (checked).
No local file, script or record describes building or uploading them. PARTIAL: their origin is not recorded.

## Known defects in the held models

- Model 5 (isolated arrangement) has a 0.70 A clash between the 5'SS 5'-phosphate (re-added in step 12) and
  U1-70K Arg203.
- The ligand in models 1-3 is slightly over-inserted into the RNA (the analog is larger than branaplam).
- The METHOD text calls 6QX9, 4PJO and 8R63 crystal structures; they are cryo-EM, X-ray and NMR.
- Diversity is limited: the pocket template fixes one ligand pose, so models 1-4 are near copies.
