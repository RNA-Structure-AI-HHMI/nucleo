# M1435 expert arm (TS820, DASLAB_AI_HHMI): recipe

Round 2 of the expert arm: a re-selection from the server arm's 2,175-prediction pool under a new hard requirement
from the expert (the central C+.G-C triple must be formed and read by the protein), with a relax that keeps that
protonated pair intact, and all gates re-measured on the relaxed coordinates. No new predictions were generated
for the held models. Built and uploaded 2026-07-29 in `projects/CAMPAIGN/` (human deadline
2026-07-30). CASP holds models 1-5; they match `submissions/casp_upload/M1435_DASLAB_AI_HHMI_R2.pdb` atom for atom,
in order (audit: reproduced). That bundle is not copied (multi-model file with an AUTHOR line).

What CASP does not hold: the round-1 AI_HHMI upload of 2026-07-17 (same coordinates as TS859, replaced by this
one), and the round-3 file `M1435_DASLAB_AI_HHMI_R3.pdb`, which was built and never uploaded. The campaign's
round-1 records say AI_HHMI was never revised; the download shows it was.

## Code

- Predictions: the server arm's pool (`../server/RECIPE.md`, steps 1-4): branch `dev`, HEAD
  `dev:11` plus the uncommitted `template_slot_groups` change (later `dev:10`).
- Relax: the flat-bottom pair restraint (`--restrain-pair`, `--k-pair` in `runner/_postprocess_openmm_worker.py`,
  threaded through `runner/postprocess.py::_run_openmm`) was committed as `dev:03` on 2026-07-29 at 14:28, while
  the shortlist relax was running.
  - PARTIAL: no git state was stamped for the relax or selection runs. The working tree was at or near
    `dev:03`; `dev:02` (14:58 the same day) is recorded only by the unshipped round-3 atom-template and ITT runs.
- Environments: `nucleo` (selection, relax); Phenix 2.0 (clashscore); `nucleo_ost` (OST stereochemistry);
  DSSR.
- Checkpoint (all five models): `release_data/checkpoints/RNAnix-contactspecialist-base_MSA_3DT_atomT_contact_fromscratch_p@0.15_step@7999_ema_0.999.pt`,
  beyond the fleet; released as the contact specialist.
- Not used by any held model: the 2:1 stoichiometry pool, the round-3 atom-template pool (contact specialist and
  `RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999`), and the round-3 per-target
  ITT checkpoints (20 steps on a 4PLX motif; deleted at close-out).

## Steps

1. **Triple identity.** DSSR on 4PLX and a fresh fetch (all three copies): the protonated triple is C12 (chain B)
   with G37-C8 (chain C), Hoogsteen N3...N7 2.74 A and N4...O6 2.92 A. G7-C38 is the adjacent C-G doublet with no
   third base. The Mut3 competitor of Brown et al. 2016 mutates all five nucleotides (B12, C37, C8, C7, C38).
   `scripts/cgc_triple.py` holds the exact geometry.
2. **Pool screen.** `scripts/screen_pool_cgc.py` over the 2,175 server-pool predictions -> `analysis/out/cgc_v2.tsv`
   (the two H-bond distances, protein-to-base distances and polar contacts per Mut3 nucleotide).
   - PARTIAL: the join with the server tables (`scored_all_conf.tsv`, `modes_km5/file2mode.tsv`) into
     `analysis/out/cgc_v2_joined.tsv` was done inline; the column set is recorded in the file itself.
3. **Raw gate and shortlist.** `scripts/build_shortlist.py --joined analysis/out/cgc_v2_joined.tsv --pool-root
   <server pool> --out shortlist2` (gate and constants from `scripts/select_cgc.py`), on top of the server gate:
   - both C+.G Hoogsteen H-bonds at most 3.3 A;
   - at least one polar protein atom within 3.5 A of a polar base atom of a Mut3 nucleotide;
   - that contact from a structured RNA-binding region (RRR 382-390, VCR1 310-381, VCR2/KA-1 509-562), not only
     from the disordered 407-508 insert.
   59 predictions passed; they were ordered by readout and by the worst Watson-Crick pair distance (a proxy for
   which duplexes survive minimisation) and the top per docking mode kept: 28 candidates.
   - PARTIAL: the exact command line (including `--per-mode`) is not recorded.
   - The unsteered core checkpoints form the C+.G-C in 0 of 672 predictions, so the two free-core slots of the
     server arm could not be kept.
4. **Restrained relax.** `scripts/relax_picks_cgc.py --picks shortlist2 --out shortlist2_relaxed`: amber14 over the
   full complex, 100 iterations, with a flat-bottom restraint (2.7-3.2 A) on `B:12:N3-C:37:N7` and
   `B:12:N4-C:37:O6`. amber14 has no protonated cytosine, so an unrestrained relax opens this one pair (+0.60 A in
   10 of 10 models) while the U.A-U triples tighten. A relax that left the model unchanged (drift below 0.25 A) was
   retried.
   - PARTIAL: the run was split across serial and parallel workers and wrote no report. The arbitration labels it
     `k1e5_iter100` (k = 1e5 kJ/mol/nm2), which is the only record of the force constant used.
   - PARTIAL: the copied `scripts/relax_picks_cgc.py` was last modified 2026-07-29 15:12, after every relax that
     fed the held models (this step about 14:28, `final_relaxed_k20/` 14:50, `final/relaxed_v3/` 15:01, the
     arbitration and `final/shipped/` 15:10). Its defaults are now three pairs (`CGC_PAIRS`, adding
     `B:12:O2-C:37:N7:3.10:3.70`) at `--k-pair 2e4`, so the command above does not reproduce this step as
     written. To re-run each variant, pass the pairs and k explicitly:
     - `k1e5_iter100` (this step): `--pairs B:12:N3-C:37:N7 B:12:N4-C:37:O6 --k-pair 1e5 --max-iter 100`;
     - `k2e4_iter100` (`final_relaxed_k20/`): `--pairs B:12:N3-C:37:N7 B:12:N4-C:37:O6 --k-pair 2e4 --max-iter
       100` (pairs and k confirmed by its `relax_report.json`);
     - three-pair variant (`final/relaxed_v3/`): the three default pairs, `--k-pair 2e4` (from its
       `relax_report.json`), `--max-iter 1000`.
5. **QC.** `scripts/qc_bundle.py --models shortlist2_relaxed --out analysis/out/qc_shortlist2.tsv` (from the round-1
   campaign): Phenix clashscore, OST stereochemistry, exact full-base base-triple coplanarity.
6. **Post-relax choice.** `scripts/choose_final.py --relaxed shortlist2_relaxed --shortlist shortlist2/shortlist.tsv
   --qc analysis/out/qc_shortlist2.tsv --raw shortlist2 --out final`: every gate re-measured on the relaxed file
   (Watson-Crick at least 16/18, U.A-U at least 7/9, the C+.G-C made, the readout present, worst triple plane at
   most 35 degrees, clashscore at most 10), then one model per docking mode. This rejected the top raw candidate,
   whose marginal A36-U9 pair opened to 7.0 A on relax. -> `final/{raw,relaxed}/`, `final/manifest.tsv`.
7. **Per-model relax arbitration.** `scripts/arbitrate_relax.py` over three relax variants of the five picks:
   `k1e5_iter100` (= step 4), `k2e4_iter100` (two pairs, k 2e4, 100 iterations, `final_relaxed_k20/`) and a
   three-pair 1,000-iteration variant (`final/relaxed_v3/`). Rules: drift from the raw prediction at most 0.60 A
   (every 1,000-iteration variant failed this), structural gates pass, then fewest OST problems, then worst triple
   plane, then clashscore. Chosen: `k1e5_iter100` for models 1, 4, 5 and `k2e4_iter100` for models 2, 3 ->
   `final/shipped/`. Model 4 ships with one OST bad angle (U9-U10 phosphodiester) that the longer relax would have
   cleared at 0.81 A drift.
   - PARTIAL: the exact `--variant` arguments (directory, QC and OST tables per variant) are not recorded.
8. **CASP format.** `scripts/build_casp_mixed.py --relaxed final/shipped --raw final/raw --author <AUTHOR> --method
   submissions/method.txt.ai_hhmi_r2 --out submissions/casp_upload/M1435_DASLAB_AI_HHMI_R2.pdb`, all five models
   1:1:1 (no `STOICH` lines). It imports the ATOM writer from `scripts/build_casp_m1435.py` and the 5'-phosphate
   rebuild from `scripts/phosphate_geom.py`, and reproduced the round-1 AI_HHMI ATOM records byte for byte as a
   check. Chains A/0/1, pLDDT B-factors, OP3 dropped. `casp_format_check.py` PASS; a pre-upload check
   (`preflight_submission.py`, not copied because it holds registration codes) re-measured the gates on the file.

## QC as shipped

C+.G-C both H-bonds formed in 5/5 (3.08-3.21 / 2.92-3.22 A; crystal 2.74 / 2.92); polar readout of the Mut3 site
from a structured region in 5/5; five docking modes; drift from raw 0.35-0.46 A; Phenix 0.55-4.41 on the
submitted file (`analysis/out/qc_submission.tsv`, after the 5'-phosphate rebuild; 0.55-3.86 on the relaxed PDBs in
the arbitration table, the values in `models.tsv`; model 1 is 3.86 relaxed and 4.41 submitted); OST clean on 4
of 5. Known defects: in 4 of 5 models C12 lies closer to the plane of the neighbouring doublet than of its own pair
(base tilt 12.6-29.4 degrees; DSSR calls the crystal's exact pair only in model 4), and model 5 has a broken
terminal U.A-U layer (U16...A42 4.6 A).

## Edits to copied scripts

`scripts/select_cgc.py` and `scripts/screen_pool_cgc.py`: the verbatim expert quotes in their docstrings are
replaced by a one-line summary. No code changed.
