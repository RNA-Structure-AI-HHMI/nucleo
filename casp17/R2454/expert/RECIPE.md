# R2454 expert arm (TS820, DASLAB_AI_HHMI): recipe

We built the five models from 2026-08-12 to 2026-08-14, after the server deadline, and uploaded them on
2026-08-14 as one five-model file (human deadline 2026-08-15). CASP holds models 1-5. For this record we compared the
held files with our bundle: every heavy atom and B-factor of held models 1-5 equals
`bundle/slot1_m012.pdb`, `slot2_m002.pdb`, `slot3_m008.pdb`, `slot4_m134.pdb` and `slot5_syngraft.pdb`, and models
1-5 of the uploaded file `casp/R2454_DASLAB_AI_HHMI.pdb` (src:0e71d97da424), 482 atoms per model. The bundle's
`MANIFEST.json` names each slot's hypothesis, source prediction, relaxed intermediate and post-processing; the file
paths below are relative to the expert-arm folder `projects/CAMPAIGN/R2454_human/`. The campaign's interim file
`submissions/casp_upload/R2454_DASLAB_AI_HHMI.pdb` (2026-08-01) carries the server bundle; this upload replaced it.

## Commits and environment

- Pool predictions (the sources of models 1-4 and of model 5's scaffold): `../server/RECIPE.md` steps 2 and 4,
  commit `dev:60`, branch `dev`, env `nucleo`, GPU `H200`, 4 recycles. `fleet_predict.py` passed
  `--inference_dropout True`, a no-op before 2026-10-16; a re-run must drop it. The launchers and the whole-pool
  relax script are in `../server/scripts/` (`submit_all.sh`, `single_arm.sh`, `relax_whole_pool.py`).
- Expert-arm scripts (`scripts/R2454_*.py`): untracked files in the expert-arm folder. The two loop-relax runs
  record a HEAD on branch `dev` (2026-08-13) with uncommitted edits to model, data and config code; the scripts
  import none of that code (they import OpenMM, gemmi and numpy). PARTIAL: this record has no `dev:NN` label for
  that HEAD.
- OpenMM 8.5.1 (the REMARK of the relaxed files), amber14-all with implicit/gbn2, CPU platform. Phenix 2.0-5936 for
  clashscore, OpenStructure for stereochemistry, DSSR in the detector validation. PARTIAL: the conda environment of
  these runs is not recorded.

## Checkpoints

- `release_data/checkpoints/calibrated_20260424_re0512/A3_rnaonly_no_tpl_wildcard.pt` (models 1 and 2; MSA on for 1,
  off for 2; no template).
- `release_data/checkpoints/exact_balanced_20260723/20260723_share_exact_balanced_confidence_ema/`:
  `distill_c5_confidence_ema_s3499.pt` (Distilled-3; model 3 and the scaffold of model 5) and
  `shape_m2_confidence_ema_s999.pt` (Distilled-2; model 4). Both MSA off, no template.
- No ITT or specialist checkpoint produced a held coordinate.

## Inputs

- `../inputs/bare_input.json` and `../inputs/msa/A.a3m` (model 1). All four source cells are template-free.
- Model 5 donor: PDB 6XRQ, chains A and B, residues 1 and 6 (the all-syn tetrad, chi +44 to +81), read from the
  local PDB bioassembly mirror (`$NUCLEO_DATA_ROOT/mmcif_bioassembly`).
- Gate thresholds: `research/R2454_reference_envelope.json`, measured on the 60 NMR frames of 7Q6L, 7Q48 and 7QA2
  (tetrad areas 52.9 / 50.2 / 42.2 A^2; taper, the 5'-outer minus 3'-outer area, 10.63 +- 0.80 A^2, range 8.77-12.55).

## Steps

1. Detectors and envelope (2026-08-12): `python3 scripts/R2454_validate_detectors.py` checks every detector of
   `scripts/R2454_g4.py` (register, Hoogsteen bonds, syn/anti, pucker, ribose chirality, planarity) against the
   deposited frames, published assignments and DSSR, and writes the envelope that `scripts/R2454_score.py` reads.
2. Pool scan (2026-08-12): `scripts/R2454_scan_pool.py research/R2454_pool_files.txt research/R2454_pool_scan.json`
   scores 2,960 pool files (raw, relax100 and relax500 variants) on geometry, without Phenix. PARTIAL: the log keeps
   the progress lines and not the command; the arguments follow from the script and the file names.
3. Candidate lists. PARTIAL: the commands that wrote them are not saved. This record re-derived both rules from
   `research/R2454_pool_scan.json`, and they reproduce the two lists file for file.
   - `research/lists/slot1.txt`: the 28 files that pass every gate of the scan (sequence; register with 24/24
     Hoogsteen bonds; planarity; chirality; continuity; taper inside the envelope). All 28 come from the calibrated
     fleet. `scripts/R2454_score.py` with Phenix gave their raw files clashscores of 12.5-61.1, so all 28 fail the
     clash gate (`research/R2454_slot1_scored.json`, `logs/slot1_phenix.log`).
   - `research/lists/multic2.txt`: the 179 files with at least 5 strict C2'-endo core guanines that pass the
     sequence, register, planarity, chirality and continuity gates. They fail the taper gate, which encodes the
     siblings' tapered stack.
4. Core-frozen loop relax (2026-08-13): `scripts/R2454_loop_relax.py <files of slot1.txt> --outdir
   research/loopfix_slot1 --iters 500` and `scripts/R2454_loop_relax.py <files of multic2.txt> --outdir
   research/loopfix_multic2 --iters 500 --no-whole`. The script strips the 5'-phosphate, freezes the 12 core guanines
   (zero mass), minimises the 10 loop residues with OpenMM (amber14-all + GBn2, cutoff 1.0 nm, at most 500
   iterations) under a chiral-volume guard on every mobile ribose (retried at a softer guard if the minimiser fails),
   and puts the phosphate back by superposing residue 1 (the relax100 and relax500 sources of models 3 and 4 had
   lost theirs in the pool relax, so their outputs have none). The outputs carry B-factor 0. The first run also wrote a
   whole-molecule relax for contrast; in it the tapered core flattened (`logs/slot1_batch.log`), which is why we
   froze the core. PARTIAL: `gitstate.txt` in each output folder records the list and `iters 500`;
   `--no-whole` for the second run is inferred from the missing whole-molecule files.
5. Picks. The MANIFEST records the hypothesis of each slot:
   - Model 1, `loopfix_slot1/m012_...seed_202_sample_9.loopfix.pdb`: the siblings' conformation with G10 C2'-endo,
     as in all 60 deposited frames (taper 9.21, clashscore 0).
   - Model 2, `loopfix_slot1/m002_...seed_101_sample_1.loopfix.pdb`: the siblings' conformation with G10 and the
     whole core C3'-endo (taper 10.33, 3'-outer area 42.3 A^2, clashscore 1.39).
   - Model 3, `loopfix_multic2/m008_...seed_303_sample_7.relax100.loopfix.pdb`: the second conformation with 7 of 12
     core C2'-endo and a flat stack (taper 0.14, clashscore 0), from the 10 loop-relaxed candidates in
     `research/slot3_scored.json`.
   - Model 4, `loopfix_multic2/m134_...seed_303_sample_7.relax500.loopfix.pdb`: the second conformation at the low
     end, 5 of 12 core C2'-endo (taper 0.40, clashscore 0), with loops distinct from model 3.
   - Slot 5 first held a loop-breadth model (A4_rnaonly_tpl_msaoff, seed 202, sample 12, loop-relaxed;
     `retired/slot5_PROVENANCE.json`). On 2026-08-14 the expert review reinstated the syn-tetrad hedge in its place.
   PARTIAL: no script or rule records how we chose models 1 and 2 among the 28 loop-relaxed
   candidates, or how the 12-file shortlist behind models 3 and 4 (`research/slot3_shortlist.json`) was built.
6. Model 5 graft (2026-08-13): `scripts/R2454_build_syn_graft.py --scaffold
   research/loopfix_multic2/m008_...relax100.loopfix.pdb --out slot4/graft_L1_raw.pdb` superposes the 6XRQ tetrad
   on layer 1 by base-ring atoms (best of 8 cyclic correspondences; ring RMSD 0.19 A per the MANIFEST) and replaces
   base and sugar of G1, G8, G13 and G20, keeping the scaffold's phosphates. We checked that `graft_L1_raw.pdb`
   differs from the scaffold at residues 1, 8, 13 and 20 alone. PARTIAL: the command is inferred from the file names.
7. Junction repair: `R2454_relax.minimise(..., iters=1000, freeze_atoms=<base, C1' and O4' of G1, G8, G13, G20>)`
   wrote `slot4/graft_L1_repair1000.pdb`; the 52 frozen atoms hold chi and the tetrad while the bond force closes the
   four backbone breaks (the other 427 heavy atoms moved). PARTIAL: we ran it as an inline call; the
   freeze set follows from the MANIFEST and the count of moved atoms. An ITT run that tried to reach a syn layer from
   the model's own prior gave no syn guanine at steps 2, 5 and 11, and we stopped it; model 5 holds no
   ITT output.
8. Finishing, 2026-08-14 (the MANIFEST's three review passes). PARTIAL: the order of sub-steps a-f is reconstructed
   from the MANIFEST notes and file times.
   a. pLDDT: `scripts/R2454_restore_plddt.py --manifest bundle/MANIFEST.json` writes the per-atom pLDDT of the raw
      prediction (the un-relaxed parent of a `.relax*` source) into the B-factor column, keyed on residue number and
      atom name, and re-injects P/OP1/OP2 by superposing the donor's residue 1 where they are missing (no OP3). Model
      3 keeps this phosphate. Model 5 carries the B-factors of model 3's raw prediction on all 482 atoms. PARTIAL: the
      final MANIFEST has no source path for slot 5, so its pLDDT step ran by a call that is not recorded.
   b. Phosphate of models 4 and 5: `scripts/R2454_add_terminal_phosphate.py <in> --out <out>` builds P/OP1/OP2 from
      the residue's O5', C5' and C4' at ideal geometry (P-O5' 1.593 A, O5'-P-OP 108.2 deg, OP1-P-OP2 119.6 deg) and
      picks the torsions that clear the sugar ring. A first version gave OP1-P-OP2 143.6 deg; OpenStructure flagged
      it and we rebuilt both phosphates with the fixed builder copied here. Held model 4 measures 1.593
      A, 108.2 / 108.2 / 119.6 deg.
   c. Model 5 strain, all with `scripts/R2454_spot_relax.py <in> --free <res:atom ...> --out <out>` (every other atom
      frozen): OpenStructure flagged G13's sugar (13-19 sigma angles), and a relax of G13's C1', C2', C3', C4' and O4'
      cleared it while G13 chi moved from +43.7 to +7 deg. At OpenStructure tolerance 3 a second relax freed the sugar
      rings of G2, G13 and G20, the backbone of U12, and C4'/C5' of G1 (to clear a new G1 H5''-G2 H2' contact). A last
      relax of the G2 base ring brought its planarity RMS from 0.0636 to 0.0431 A. Held model 5 chi: G1 +58.0, G8 +80.7,
      G13 +7.3, G20 +76.6 deg (measured for this record). PARTIAL: the MANIFEST describes the free-atom lists and
      iteration counts; no command was saved.
   d. Adenine N6, all five: the amber relax had pulled N1-C6-N6 of A6, A11 and A16 to about 113 deg (raw predictions
      118.4-119.3). We reset it to 118.8 deg (the OpenStructure ideal) with `fix_exocyclic_angle` in
      `scripts/R2454_add_terminal_phosphate.py`, moving N6 alone by 0.10-0.14 A. All five held models measure 118.8
      deg. PARTIAL: the function has no command line, and the calling code is not saved.
   e. Models 1 and 2: we removed OP3 of residue 1, which the raw predictions carry, so all five models
      share the 482-atom layout. PARTIAL: inline step, not saved.
   f. Base planarity, all five: `scripts/base_planarity.py --files <bundle files>` against the envelope of the
      deposited references (RMS <= 0.0574 A, max deviation <= 0.1092 A, 1,550 bases of 7Q6L, 7Q48, 7QA2 and 8Q4O).
      G2 of model 5 fell outside, and step c fixed it.
9. QC: `scripts/R2454_score.py <bundle files> --json-out research/FINAL_scored.json` (2026-08-14 16:45; the gates of
   step 3 plus central-quartet North and the syn mechanism): models 1-4 pass every gate; model 5 fails
   `g_syn_mechanism` (a syn core guanine with no bulge to explain it), which the hedge accepts. Phenix clashscore 0.00,
   1.39, 0.00, 0.00, 1.39. OpenStructure (`research/OST_final.tsv`, before steps 8b-8d) gave 0/0/0 bad bonds / angles
   / clashes on models 1-3, 0/1/0 on model 4 and 0/3/0 on model 5; the MANIFEST records 0/0/0 on all five after the
   fixes. PARTIAL: the OpenStructure script and the last QC run on the final files are not saved, and the MANIFEST
   leaves `clashscore_final` empty.
10. Format: `casp/R2454_DASLAB_AI_HHMI.pdb` (2026-08-14 17:34), models 1-5 = slots 1-5, METHOD from
    `scripts/method.txt.ai_hhmi` (32 lines, copied without the AUTHOR line), chain `0`, `PARENT N/A`, atoms in the
    order of the bundle files (residue 1 lists P/OP1/OP2 after its base atoms because steps 8a and 8b appended them).
    This layout is what `write_ts` in the campaign's `build_casp_bundle.py` writes (copy in `../base/scripts/`).
    PARTIAL: the formatting command is not saved.

## Notes

- The uploaded METHOD says the syn hedge was refined by inference-time training. The records show an OpenMM junction
  repair and spot relaxes; the ITT attempt stopped without a usable model. The METHOD also names register-threaded
  templates; models 1-4 come from template-free cells, and the deposited siblings entered through the gate envelope.
- Script copies: site paths became placeholders, and literature author names in comments became "the 8Q4O paper"; an
  unused constant named after an author was renamed. No other code changed.
