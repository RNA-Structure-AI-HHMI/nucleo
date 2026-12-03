# R2390 expert arm (TS820, DASLAB_AI_HHMI): recipe

We built this bundle with Nucleo code in a checkout of the development repository (`projects/CAMPAIGN/`, files
dated 2026-06-30 and 2026-07-01; human deadline 2026-07-01). We hold the campaign files as an extracted copy, and
every held model traces to them by exact coordinates.

CASP holds our v40f bundle, `R2390_DASLAB_human_v40f.pdb` (`src:6d3d2337b209`): `R2390TS820_1..5`
equal its models 1-5 atom line for atom line, B-factors included (checked; CASP removed the AUTHOR and METHOD
records). An earlier trace matched models 1-2 to the v40e bundle file (`src:373c8a538d5a`) and models 3-5 to v40f,
which read as a mix. It is a tie: `scripts/build_r2390_v40f.py` takes v40f models 1-2 from the same two v40e
structures with the same pLDDT donor, so v40e and v40f models 1-2 are line-identical. Slots 3-5 of the v40e file
hold its rank_03, rank_04 and rank_05; CASP holds rank_04 (as model 3) and neither of the others.

The build is engineered toward one binding hypothesis, the 8HB8 crystal (NMN-bound NAD+-II riboswitch): an
inference-time trained (ITT) model, a transplant of the 8HB8 pocket and NMN, sequential closing of the backbone
breaks, an NMN shift, repairs of the G6-C15 pair coplanarity, and declashing. Models 1-3 are this engineered fold;
models 4-5 are the server arm's forced-register models, added to hedge the pseudoknot register.

## Code and checkpoints

- PARTIAL: the commit, branch and environment of these runs are not recorded. The session notes name the older
  inference environment.
- PARTIAL: the ITT launch lines are not in the material. The session notes list the ITT flags that worked for the
  earlier v24 run: `--lr_scheduler constant --lr 3e-4 --max_steps 60 --checkpoint_interval 5
  --loss.weight.alpha_diffusion 4.0 --loss.weight.smooth_lddt 0.0 --loss.weight.alpha_distogram 0.0
  --loss.weight.alpha_confidence 0.0 --data.train_sets rna_overfit_motif --data.template.enable_atom_template false`
  (atom template off in training, on at inference). `build_v38.py` describes v38 as a two-stage run of 20 steps.
- Models 1-2: a v38 ITT checkpoint. PARTIAL: the checkpoint it started from is not recorded (the v38 builder takes
  loop coordinates from a v28 run; the session notes trace v24 back to a v15 ITT checkpoint). Not released.
- Model 3: PARTIAL, see step 6.
- Models 4-5: `RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt` (the atom template
  and contacts specialist, released), as in `../server/RECIPE.md`.

## Steps (models 1-3)

1. **Hand-built motifs.** Two motif files from 8HB8 mapped onto the R2390 sequence: the P1 stem with the NMN
   (`R2390_P1_NMN_from_8HB8.pdb`) and the pseudoknot (`R2390_pk.pdb`). The scripts call them `expert` files.
   PARTIAL: the files and the record of how they were built are not in the material.
2. **v38 supervision and inference input**, `scripts/build_v38.py`: superposes a v28 prediction (step 59, seed 202,
   sample 3) on the motifs, places loops 8-10 and 21-23 on smooth arcs, relaxes those loops in OpenMM with the
   grafts frozen, shifts the NMN 1.2 A toward C29, and writes two supervision stages (s1: residues 2-7, 15-21, 29-30;
   s2: adds 8-13 and 32-34), the atom template `v38_combined.cif` (residues of s2, NMN left out) and `infer_v38.json`
   with 20 contact terms (P1 2-20, 3-19, 4-18, 5-17, 6-15; pseudoknot 11-34, 12-33, 13-32; triplex 24-2, 27-18, 28-5;
   13-15, 30-32, 13-6, 14-5; negatives 13-33 and 14-31; NMN N7 to C29 at weight 1.5; NMN to G5 and to G6). The
   register it encodes, P1 2-6::15-20 with the pseudoknot 11-13::32-34, is the one DSSR finds in models 1-3.
3. **ITT and inference.** Two-stage overfit on s1 then s2, then inference with `infer_v38.json`. PARTIAL: seeds,
   sample count, GPU and what the suffix "c" of the v38c run marks are not recorded.
4. **Pick of the raw model.** `R2390_v38c_best1.pdb` (`src:52e514089f6e`; RNA pLDDT mean 93.3) is the top v38c
   sample. It has the P1, pseudoknot and NMN pocket of the hypothesis and two backbone breaks (U14-C15 O3'-P 10.5 A,
   A31-G32 4.1 A). PARTIAL: the selector is not identified; the campaign holds two that rank by backbone breaks first
   and then by pairs, triplex and NMN contacts (`qc_v38.py`, `rank_samples.py`; not copied).
5. **Engineering of the raw model** (same coordinate frame throughout). The campaign notes give the order:
   crystal-motif transplant, sequential break closing, ligand shift, coplanarity repair, declash.
   1. `scripts/transplant_8hb8_pocket.py IN OUT`: superposes the 8HB8 P1 + NMN motif on stable anchors and replaces
      residues 5, 6, 15, 16, 29 and the NMN with the crystal geometry.
   2. `scripts/close_breaks.py IN OUT`: frees residues 5, 6, 13-16 and 30-32, restrains the rest, and lets the amber14
      bond terms close the two breaks.
   3. `scripts/nudge_nmn_declash.py IN OUT [1.0]`: moves the NMN 1 A away from the C15 base, then runs the holo relax
      `relax_holo_nmn_bb.py` for 1000 iterations (our copy: `../base/scripts/relax_holo_nmn_bb.py`).

   The result is `R2390_v38c_COMBINED.pdb` (`src:dbf9f5f93908`, written by OpenMM, no breaks, 0.8 A heavy-atom RMSD
   from the raw model). PARTIAL: the intermediate files and command lines are not saved; whether the copy of
   `relax_holo_nmn_bb.py` this step ran equals our copy is not known.

   4. `scripts/unbuckle_c15.py IN OUT`: rotates the C15 base about N1 into G6's plane, giving `R2390_v38c_FINAL.pdb`
      (`src:211a6f88586f`). Only the seven C15 base atoms other than N1 moved (checked).
   5. A restrained relax that moved C15 (0.58 A) and A30 (0.65 A) and every other atom by 0.1 A or less gave
      `R2390_v38c_FINAL_v2.pdb` (`src:c76637910142`; 5'-OH, placeholder B-factors). PARTIAL: the script is not
      identified; the pattern fits `scripts/declash_hold_c15.py` with a free set that includes 15 and 30.
6. **v40d bundle (the coplanar-tip fix).**
   - rank_01 (model 1): `scripts/coplanar_c15.py` (superposes the crystal G6 on the current G6 and transplants the
     crystal C15 base) and `scripts/declash_hold_c15.py` (all heavy atoms held at k 100000 except the freed U14) on
     FINAL_v2. C15 moved 2.3 A, U14 0.84 A, A30 and A31 up to 0.5 A, C17 and C18 up to 0.3 A, all others 0.07 A or
     less (checked). PARTIAL: arguments not saved.
   - rank_02 (model 2): `scripts/diversify_bundle.py IN OUT SEED [sigma]` holds the P1, pseudoknot, triplex and
     pocket residues at k 100 kcal/mol/A2, adds noise to the free residues (1, 7-10, 14, 21-23, 25, 26, 30, 31) and
     minimises them unrestrained, with the NMN tethered at k 3. Against rank_01 the free residues moved 0.3-2.1 A,
     the held ones 0.3 A or less (C15 0.45 A), and the NMN centroid 0.2 A (checked). PARTIAL: seed, sigma and input
     file not recorded; the inference that this script made rank_02 rests on that motion pattern.
   - rank_04 (model 3): a different prediction in its own coordinate frame, 0.80 A all-heavy-atom RMSD from FINAL_v2
     after superposition. The formatting script names its pLDDT donor as its own raw prediction
     `R2390_seed_505_sample_1.pdb` from the "track 2" run. PARTIAL: the material does not say which
     run track 2 is. The one run in it that supervises the whole FINAL_v2 fold is the v39 bootstrap ITT
     (`scripts/build_v39.py`: all 34 residues and the NMN at FINAL_v2 coordinates as supervision and atom template,
     14 contact terms); `diversify_bundle.py` notes that its raw samples had broken backbones (25 of 25). The
     checkpoint, the break closing and the C15 repairs of rank_04 are not recorded; the shipped file has no breaks
     and a G6-C15 pair.
7. **v40e bundle.** rank_01, rank_02, rank_04 and rank_05 are the v40d files byte for byte; rank_03 is v40d rank_03
   with a further C15 / U14 fix. The campaign's `build_r2390_human.py` formatted all five into
   `R2390_DASLAB_human.pdb`. CASP does not hold that file, so the script is not copied. PARTIAL: whether it was
   uploaded and then replaced is not recorded.

## Steps (models 4-5)

8. Server models 4 and 5, from the contact specialist run with five contacts forcing the pseudoknot 7-11::30-34, MSA
   off; inputs, seeds, selection, relax and stereochemistry fixes in `../server/RECIPE.md` and `../server/models.tsv`.
   `build_r2390_v40f.py` reads them from the campaign copy of the server picks (`ahs_best5/rank_4.pdb`,
   `rank_5.pdb`).

## Formatting (all five)

9. `scripts/build_r2390_v40f.py` writes `R2390_DASLAB_human_v40f.pdb` (2026-07-01):
   - models 1-3 = v40e rank_01, rank_02, rank_04. Each is 5'-OH, so the script builds P, OP1 and OP2 on residue 1 by
     NeRF (O5'-P 1.60 A, C5'-O5'-P 120.5 degrees, the C4'-C5'-O5'-P dihedral of the donor) and leaves out OP3. It
     copies B-factors from the donor raw prediction: `R2390_seed_202_sample_2.pdb` for models 1-2 (a prediction of
     the same fold, a different structure from the model) and `R2390_seed_505_sample_1.pdb` for model 3; RNA atoms by
     residue and name, NMN atoms by position.
   - models 4-5 keep their coordinates and B-factors; the script drops OP3.
   - all five: RNA on chain `0` in the atom order of the official CASP RNA template, NMN as `l01` on chain `1` with
     prime-free names (element + counter), one shared layout (asserted). Header: PFRMAT, TARGET, AUTHOR (the human
     group's code, replaced by `<AUTHOR_CODE>` in the copy) and three METHOD lines that the script holds.
   - The METHOD text names a fleet pool ranked by a mechanism score and pLDDT, OpenMM minimisation, and the
     three-to-two register hedge. It does not mention the ITT, the crystal transplant or the hand repairs.
   - PARTIAL: no QC result on the final file (OpenStructure, Phenix) is in the material, and the upload date is not
     recorded.

## Ligand-pose files

10. `submission/R2390LG820_1..5` come from the CASP ligand tarball. Each holds the TS820 model's RNA block plus the
    NMN as an RDKit MDL block, with the same coordinates as `R2390TS820_<k>` (checked). We made them as a
    format conversion of the v40f models. PARTIAL: no script in the material builds them and no record describes
    the upload.

## Notes

- Register: the campaign notes call models 1-3 the crystal-consistent register and models 4-5 the shifted one.
  In this folder's terms (DSSR on the held files), models 1-3 are in the model-preferred register and models 4-5 in
  the research agent's forced register.
- The B-factors of models 1-2 are a donor's pLDDT. They say nothing about the confidence of the shipped coordinates.
- Scripts are copied as they were, with the campaign path replaced by `$NUCLEO_REPO/projects/CAMPAIGN`, the
  registration code by `<AUTHOR_CODE>`, the environment name in a usage line by `nucleo`, and one dash in a
  docstring of `build_v38.py` by a colon. They read files that are not in this release (the motif files, the v38
  and v39 run outputs, the v40e bundle, the donor predictions).
- The campaign holds many more builders (v2-v37 scaffolds, earlier relax and QC scripts, planarisation and pocket
  variants). They belong to superseded attempts and are not copied.
