# M1439 expert arm (TS820, DASLAB_AI_HHMI): recipe

The server bundle went to an RNA-structure expert for two rounds of feedback. After the second round, the feedback
was written down as scorable criteria, about 2,000 new samples were generated on the ITT contact checkpoint, and
five models were hand-picked against those criteria: two new contact-steered models, one new model with a
1GID-derived atom template for the CRIT-B A-minor, one model mined from an earlier pool, and one
model kept from the server bundle. Built 2026-07-23..27 in `projects/CAMPAIGN/`, uploaded
2026-07-27. CASP holds models 1-5; they match `iterations/iter04_expert_r2/submission/M1439_DASLAB_AI_HHMI_r2.pdb`
atom for atom (audit: reproduced, same order).

Record corrections, from the audit and the campaign's own later corrections:
- An interim bundle (`iterations/iter03_interim_top5/`) was uploaded on 2026-07-24 and accepted on 2026-07-26,
  then replaced by this one. CASP holds only this one for TS820. `iter03_interim_top5/NOTES.md` still says the
  loop closed with the interim; the download wins.
- Model 5 here is the same coordinates as server model 3 (TS859_3).
- The METHOD text (below) says the RNA was conditioned by a core-pinned token-3D template. For models 1, 2, 4
  and 5 no RNA template reached the model; only model 3 had one (see step 3).

## Code

- Branch `dev`, HEAD `dev:17` (2026-07-23) for all iter04 runs (2026-07-27) and for the
  iter02 run behind model 4 (2026-07-23 21:10). The log line numbers of `nucleo/data/infer_data_pipeline_rna.py`
  match `dev:17` in both. An uncommitted multi-slot template patch existed in the tree on 2026-07-23/24; it was
  reverted on 2026-07-24 and the tree was recorded clean. PARTIAL: no git state was stamped at launch.
- The campaign record was committed in `dev:18` (2026-07-27); the CRIT-B template CIFs were added in `dev:19`
  (2026-09-26).
- Environments: `nucleo` (inference, scoring), `nucleo_openmm` (target construction, relax). DSSR for the
  scorer.
- Checkpoints (beyond the fleet; released as the atom template and contacts specialist and the contact specialist):
  - models 1-3: `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`
    (atom-template channel present, T = 3 slots; model 3 ran it with `use_atom_template: true`);
  - models 4, 5: `release_data/checkpoints/RNAnix-contactspecialist-base_MSA_3DT_atomT_contact_fromscratch_p@0.15_step@7999_ema_0.999.pt`.

## Steps

1. **Basis and round 1.** The basis was the server bundle (`../server/`). Round 1 asked for more RNA
   conformational diversity (P9.1, the 5'/3' helix, other A-rich-bulge docking sites) and for a protein pose that
   reaches more of the elements implicated by binding studies. Round 1 produced an 8-model review
   set and the interim bundle; of that work only one run feeds the shipped bundle:
   - iter02 `arm0_baseline`: the same input as server `hedge_reg4` (`inputs/json/server/M1439_hedge_reg4.json`,
     byte-identical), contact-specialist checkpoint, seed 7001, `N_sample 30`, LSF job 153166430 (H100).
     It was the control arm of an intra-RNA contact test. PARTIAL: its input was staged inline.
2. **Round 2 to criteria.** After round 2, the feedback and our analysis of public structures were written into
   `CRITERIA.md` as scored criteria before any generation:
   - CRIT-A: an H-bond between the P9.1 internal loop (nt 296-299 or 324-326) and P7 (264-268);
   - CRIT-B (a structural criterion modelled on the 1GID double A-minor): A152 and A153 stacked, one making an
     A-minor into P4; preferably A153 into the G83-C180 pair;
   - CRIT-C: core (P3-P7-P8, J8/7, P9) and P1 near-invariant (core C1' RMSD to server model 1 <= 2.5 A, P1 pairs
     incl. the U30-G41 wobble intact); P9.1, P5a/P5b and the 5'/3' helix freer;
   - CRIT-D: protein contact to P9.1 (300-323) or P6.1 (118-147), extra credit for R239.
   - Numbering: one residue number did not match the target; the 1P8K offset +22 (unique over 0-59) gives
     conventional R239 = our R261, which the expert confirmed. Two element names disagreed with our secondary
     structure; the literal residue ranges were scored.
   - The scorer's contact booleans use 4.0 A; the criteria text says 5.0 A. Counts at 5.0 A were derived by hand.
3. **Generation (2,040 samples, 15 arms).** `scripts/build_inputs.py` writes the `cp_*` arm inputs (9 of the 15
   arms); ITT checkpoint, fleet spec `inputs/fleet_specs/m1439_expert3_itt.yaml` (MSA on, templates on,
   contacts on), `scripts/single_fleet_cond.sh`, `N_sample 40`, one seed per job. Two arms produced shipped
   models:
   - `cp_ab` (`inputs/json/expert/iter04_cp_ab.json`): protein pin + contacts A153-A83, A297-A264 (intra-RNA,
     to choose the motif registers, not to force a pair) and A312-B261, weights 0.8. Model 2 = seed 5013 (LSF job
     153175889, A100); model 1 = seed 9006 (job 153175935, H100).
     - The arm's intended RNA core pin (`core_pin.templates.csv`, 200 rows, nt 25-101 and 166-288) was dropped
       because `template_cif` was also set (log: `scaffold_prot_c1.cif: 1 slot(s), 254 mapped tokens`). The core
       held anyway (median 2.1 A to server model 1). The CSV is not in `inputs/` because no shipped model used it.
     - PARTIAL: the 5000- and 9000-seed jobs were launched by inline `bsub` loops; no launcher was saved. The
       saved `fanout.sh` covers only the 4000-seed arms, so it is not copied.
   - `cb_p61` (`inputs/json/expert/iter04_cb_p61.json`), the atom-template route for CRIT-B (model 3):
     - `scripts/scan_scaffold.py` picked the scaffold: the lowest-core-RMSD pool sample on which the donor graft
       closes (`cp_b153` seed 5001 sample 4, core 1.16 A).
     - `scripts/graft.py`: superpose the 1GID chain B receptor pair C109-G212 onto our G83-C180 (14
       type-independent atoms: ribose, glycosidic N, minor-groove acceptor; RMSD 0.456 A) and carry donor
       A183 / A184 onto our A152 / A153 (a one-base-pair register shift along P4).
     - `scripts/close_chain.py` via `scripts/run_min.sh`: restrained OpenMM closing of the 151-156 backbone;
       every other atom fixed.
     - `scripts/build_inputs_critB.py` writes `inputs/templates/critB_core_bulge_prot_c1.cif` (one CIF: chain A =
       206 RNA C1' rows, nt 25-101, 151-156, 166-288; chain B = the 254-residue protein pin) and
       `inputs/templates/critB_atom_tight.cif` (atom template for nt 83, 84, 152, 153, 179, 180).
       `scripts/build_launch_arms.py` writes the arm inputs; contact A132-B261 (0.8); 6 identity
       `atom_template_mappings`.
     - `scripts/fanout_critB.sh`, fleet spec `inputs/fleet_specs/fleet_spec_atomtpl.yaml` (the ITT spec with
       `use_atom_template: true`), seeds 6001-6008; model 3 = seed 6004 (LSF job 153175973, A100). Log:
       `2 slot(s), 460 mapped tokens`; atom template `130 atoms matched across 6 residue mappings`.
   - All runs: 4 recycles, not 10 (`num_recycles 4`). `fleet_predict.py` passed `--inference_dropout True`, a
     no-op before 2026-10-16; a re-run drops it.
4. **Scoring.** `scripts/score_expert_r2.py` (65 columns; base contacts judged by DSSR calls plus donor-acceptor
   H-bond typing; a failed DSSR run raises instead of scoring as absent). Pool mining over 1,169 core-passing
   models from round 1 and iter02: `scripts/run_pool.py` (fast triage, then exact), `scripts/add_sanity.py`
   (clash column), `scripts/make_shortlist.py` -> `work/score/pool_shortlist.tsv`. This found model 4.
5. **Selection.** By hand against the criteria, recorded in `work/picks.json` and the campaign `PROVENANCE.md`:
   - every slot gated on core C1' RMSD <= 2.5 A and P1 intact;
   - slots 1 and 2: CRIT-A and the CRIT-B stack together, with P9.1 contact;
   - slot 3: the CRIT-B A153 / G83-C180 A-minor plus the stack. Candidates were chosen at low interplanar
     angle (1.8-11.4 degrees before relax); two earlier edge-on (about 60 degrees) candidates lost the A-minor
     in relax;
   - slot 4: contacts to both P9.1 and P6.1 at 5 A, from the mined pool;
   - slot 5: server model 3 (P6.1 contact, P4/P5-junction register).
   - PARTIAL: no script applies these choices; the candidate superset staging into `work/select/raw/` was
     done inline.
6. **Relax.** `scripts/single_relax.sh` -> `scripts/relax_complex.py` (K_BB 10, 3000 iterations, CPU) and
   `scripts/restore_pdb_atoms_and_bfactors.py`, on the raw candidates, then re-scored after relax. LSF jobs
   153175947 (model 1), 153175916 (model 2), 153175964 (model 4). Model 5 was relaxed in round 1 (job 153099569).
   - PARTIAL: no relax log was kept for model 3; the record says the standard setting.
7. **Assembly and CASP format.** `scripts/assemble.py` relabels chains to A = RNA, B = protein (slot 5 came as
   R / P), stages `work/casp_in/rank_0N.pdb` and recomputes the metrics on those files.
   `scripts/build_casp_m1439.py` as in the other arms; format check against the accepted server file: pass.
   METHOD text sent (its template sentence is wrong for 4 of 5 models, and "~2300 samples" counts the earlier
   pools; the iter04 generation was 2,040):

   ```
   Nucleo (AlphaFold3-style diffusion) with expert-curated conditioning.
   I-AniI maturase (277 aa) + AnCOB group IB intron (372 nt), 1:1 RNP.
   Protein fold pinned by a token-3D template; RNA conditioned by a
   core-pinned token-3D template built from our prior submission: the
   catalytic core (P1/P3/P7/P8/J8-7/P9, res 25-101 + 166-288) is held
   invariant while P5a/P5b, P9.1 and the 5'/3' helix are left free to
   sample. Intra-RNA token contacts were used only to select the
   REGISTER of two tertiary motifs (which nucleotide occupies a
   receptor pocket), never to force base-pair geometry; the motifs
   themselves were allowed to form freely and were then selected by
   DSSR base-pair / A-minor calls plus donor-acceptor H-bond geometry.
   Cross-chain contacts steered the maturase basic patch (K258/R261/
   R265; R261 = conventional R239, Bolduc 2003) onto the RNA.
   Checkpoint: ITT contact-specialist, MSA on. ~2300 samples generated;
   models ranked on an explicit expert-criteria scorer (P9.1-loop/P7
   H-bond; A152-A153 stacking + A-minor into P4; core RMSD and P1
   integrity; protein contacts to P9.1 300-323 and P6.1 118-147).
   Bundle spans both A-rich-bulge registers (A153|C84.G179 with the
   A152/A153 stack formed, and A153|G83.C180 without it - the two are
   mutually exclusive in 0/451 samples) and both docking sites.
   Final models OpenMM amber14 backbone-restrained relaxed; pLDDT
   retained in the B-factor column.
   ```

   The "mutually exclusive" sentence was later withdrawn: model 3 has both.

## QC recorded at submission

- Phenix clashscore 1.82 / 1.03 / 2.00 / 1.09 / 2.91. OST: no clashes, no bad bonds; one bad angle (model 2),
  two (model 5).
- CRIT-A 3/5; CRIT-B stack plus an A-minor into P4 3/5; the exact A153 / G83-C180 pair 1/5 (model 3); core and
  P1 5/5. Protein contact at 4.0 A: P9.1 3/5, P6.1 1/5, R261 3/5; both sites 1/5 (model 4).
- Bundle flex (core-superposed): P9.1 about 20 A, 5'/3' helix about 28 A, P5a/P5b 7.9 A (below the 20-30 A of
  CRIT-C: docking the A-rich bulge on P4 holds P5a in place), core 1.8 A. Minimum pairwise RNA C1'
  RMSD 9.2 A.
- Unrecoverable from saved files: the 168-sample core-pin gate, the 0/574 stacking baseline, and the offset scan.
  The conclusions are supported elsewhere in the record.
