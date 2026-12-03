# M2439 expert arm (TS820, DASLAB_AI_HHMI): recipe

The held bundle is "round 3", built 2026-08-10: models 1-4 are the M1439 expert round-2 bundle (iter04, uploaded
for M1439 on 2026-07-27), and model 5 is a new prediction (`cand_cb`, made 2026-08-05) that the expert chose from a
ten-model menu. R2439 TS820 is CASP's extraction of RNA chain `0`, including the new model 5; we uploaded nothing
for R2439.

Corrections the download forces (one line each):
- The campaign README says round 3 was "ready to upload" and that the interim was still the held bundle; CASP holds
  round 3 (5/5). The interim's model 5 (= server model 3) is not held as TS820.
- `PROVENANCE_ROUND3_FINAL.md` says `cand_cb` came from the contact-specialist checkpoint; its job ran the ITT
  checkpoint (`cb_cspec` is only the input-folder name).

History: on 2026-07-29 the M1439 round-2 bundle was re-headered to M2439 and uploaded as an interim
(`M2439_DASLAB_AI_HHMI.pdb`). Round 3 replaced it.

## Code

- Branch `dev`. PARTIAL: no commit or gitstate was recorded for any run.
  - Models 1-4 (runs 2026-07-23 to 07-27): branch tip `dev:17` (2026-07-23); the campaign's analysis notes record
    an uncommitted working-tree patch (template slot handling) on top of it at that time. The expert project was
    committed afterwards in `dev:18` (2026-07-27).
  - Model 5 (run 2026-08-05): branch tip `dev:25` (2026-08-01); working tree unknown. The M2439 project was first
    committed in `dev:28` (2026-09-26).
- Environments: `nucleo` (inference, scoring, formatting), `nucleo_openmm` (relax, CRIT-B model closure).

## Checkpoints (none is a fleet member; both are released as the specialists, see the glossary in `../../README.md`)

- Models 1, 2, 3, 5: `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`
  (the inference-time-trained contact checkpoint; it has a working atom-template channel, `max_atom_templates` 3).
- Model 4: `release_data/checkpoints/RNAnix-contactspecialist-base_MSA_3DT_atomT_contact_fromscratch_p@0.15_step@7999_ema_0.999.pt`.

## Shared input (all five models)

RNA chain A (372 nt) + protein chain B (277 aa); RNA rMSA `../inputs/msa/M1439_A.a3m` (3,007 sequences); the 1P8K
token-3D protein pin `../inputs/templates/scaffold_prot_c1.cif` (`scripts/build_protein_pin.py`, see
`../base/RECIPE.md` step 3), `template_unified_slot: false`. Protein MSA: query only for models 1-4; 7,812
sequences for model 5 (below).

## Criteria (from the round-1 and round-2 feedback and our analysis of public structures, turned into scored definitions before generation)

- CRIT-A: a hydrogen bond between the P9.1 internal loop (296-299 or 324-326) and helix P7 (264-268, 307-311).
- CRIT-B (a structural criterion modelled on the 1GID double A-minor): A152 and A153 of the A-rich bulge stacked,
  with one making an A-minor into P4; ideally A153 on the sugar edge of the G83:C180 pair.
- CRIT-C: catalytic core and P1 (with the U30:G41 wobble) close to the first-round models (core C1' RMSD <= 2.5 A).
- CRIT-D: protein contacts to P9.1 (300-323) and to 118-147, with credit for R261 (conventional R239; the
  numbering was checked with the expert).

Scorer: `scripts/score_expert_r2.py` (DSSR calls plus typed donor-acceptor H-bonds; CRIT-D booleans at 4.0 A).

## Models 1 and 2 (arm `cp_ab`)

1. Input `../inputs/json/expert/iter04_cp_ab.json` (built by `scripts/build_inputs.py`): the protein pin plus three
   contacts at weight 0.8: RNA A153 to A83 and A297 to A264 (intra-RNA, to set the CRIT-B and CRIT-A registers) and
   RNA A312 to protein R261.
   - The arm also staged a core-pin RNA template as `A.templates.csv`; it never reached the model (`template_cif`
     takes precedence; log: `scaffold_prot_c1.cif: 1 slot(s), 254 mapped tokens`). Models 1 and 2 had no RNA
     template. The round-2 METHOD text claims a core pin; it is wrong for them.
2. Inference: `scripts/single_fleet_cond.sh` with `../inputs/fleet_specs/m1439_expert3_itt.yaml` (MSA, template and
   contacts on, atom template off), `N_SAMPLE=40`, one seed per job. Model 1: seed 9006, LSF job 153175935
   (`jobx_6`, H100). Model 2: seed 5013, job 153175889 (`job_1`, A100). 2026-07-27.
   - `--inference_dropout True` (fleet default) was passed; a no-op then; a re-run drops it. 4 recycles.
   - PARTIAL: the 5000- and 9000-series `cp_ab` jobs were launched by inline `bsub` loops; no launcher is saved.

## Model 3 (arm `cb_p61`, atom template)

1. CRIT-B model: `scripts/graft.py` superposes the 1GID P4 receptor pair C109:G212 (chain B) onto our G83:C180
   (14 atoms, RMSD 0.46 A) and carries 1GID A183/A184 over to our A152/A153, on the scaffold
   `cp_b153` seed 5001 sample 4 (the lowest core-RMSD pool sample with P1 intact, 1.16 A; scaffold scans
   `scan_scaffold.py` / `scan2.py` not copied);
   `scripts/run_min.sh` + `scripts/close_chain.py` close the 151-156 backbone by restrained OpenMM minimisation with
   everything else frozen.
2. Templates: `scripts/build_inputs_critB.py` writes `../inputs/templates/critB_core_bulge_prot_c1.cif` (token-3D:
   206 RNA C1' rows at 25-101, 151-156, 166-288 as chain A, plus the 254-row protein pin as chain B, in one CIF) and
   `../inputs/templates/critB_atom_tight.cif` (atom template: residues 83, 84, 152, 153, 179, 180; 130 atoms).
3. Input `../inputs/json/expert/iter04_cb_p61.json` (`scripts/build_launch_arms.py`): both templates, identity atom
   mappings for the six residues, one contact RNA 132 to protein R261 at weight 0.8.
4. Inference: `scripts/fanout_critB.sh` (seeds 6001-6008) through `scripts/single_fleet_cond.sh` with
   `../inputs/fleet_specs/fleet_spec_atomtpl.yaml` (as above plus atom template on), `N_SAMPLE=40`. Model 3: seed
   6004, job 153175973 (A100, 2026-07-27). Log: `critB_core_bulge_prot_c1.cif: 2 slot(s), 460 mapped tokens`,
   `130 atoms matched across 6 residue mappings`. `fleet_predict.py` cannot set
   `atom_template_inject_mode`, so the default (`input`, position channel only) applied.
   `--inference_dropout True` (no-op then); 4 recycles.

## Model 4 (iter02 pool, arm `arm0_baseline`)

1. Input `../inputs/json/expert/iter02_arm0_baseline.json`: identical to the server arm's `M1439_hedge_reg4`
   (protein pin, contacts RNA 152 / 177 / 152 to protein R261 / K258 / R265 at 1.0 / 0.6 / 0.6). PARTIAL: copied in
   the session; no builder or launcher is saved.
2. Inference: `scripts/single_fleet_cond.sh` with `../inputs/fleet_specs/m1439_contactspec.yaml`, `N_SAMPLE=30`,
   seed 7001, job 153166430 (H100, 2026-07-23). `--inference_dropout True` (no-op then); 4 recycles.
3. Found by mining 1,169 earlier core-passing predictions for models that contact both P9.1 and 118-147.

## Selection and assembly of models 1-4 (round 2)

1. Score the 2,040 round-2 samples and the earlier pools with `scripts/score_expert_r2.py`; gate on core RMSD
   <= 2.5 A and an intact P1. For the A152/A153 stack, pre-select on interplanar angle (low angle), not on centroid
   distance: edge-on "stacks" lost the A-minor in relaxation.
2. Relax every candidate with `scripts/single_relax.sh` (`K_BB=10`, `ITER=3000`): `scripts/relax_complex.py` +
   `scripts/restore_pdb_atoms_and_bfactors.py` (logs for models 1, 2, 4 show the settings; CPU). PARTIAL: no relax
   log is saved for model 3 (`cand_51`); the records state the same settings.
3. Re-score after relax and pick by hand against the criteria: model 1 `cand_20`, model 2 `cand_02`, model 3
   `cand_51`, model 4 `cand_32`, model 5 server model 3 (`work/picks.json`). PARTIAL: the choice of the five was made
   in the session, not by a script.
4. `scripts/assemble.py` stages the picks and recomputes the metrics; `scripts/build_casp_m1439.py <casp_in>
   <registration code> method_r2.txt M1439_DASLAB_AI_HHMI_r2.pdb` formats it (protein `A`, RNA `0`).
5. The expert approved models 1-4 and, after looking again, the whole round-2 set.

## Model 5 (`cand_cb`, round 3)

1. Input: `scripts/build_cb_cspec.py` copies the CRIT-B conditioning of model 3 (the same two template CIFs and six
   atom mappings) with one contact RNA 312 (P9.1) to protein R261 at weight 0.8, and adds a protein MSA
   (`../inputs/msa/M2439_prot_unpaired.a3m`, 7,812 sequences from the public ColabFold MSA server, environmental and
   unfiltered sets merged). `scripts/verify_cb_cspec.py` writes the harness-rewritten input that the run consumed:
   `../inputs/json/expert/gen2_cb_cspec__CB_ITT.json`.
2. Inference: `scripts/single_cb_direct.sh` (launched by `scripts/fanout_cb.sh` with `MODE=direct`), which calls
   `runner/predict_rna.py` directly so that `--data.template.atom_template_inject_mode both` can be set. Model name
   from `../inputs/fleet_specs/m2439_gen2_cb_itt.yaml` (ITT checkpoint). Flags: `--use_msa True`, 3D template,
   contacts and atom template on, 2D/1D templates off, `--max_atom_templates 3`, `--inference_dropout False`,
   `--load_strict False`, `--postprocess.recipe none`, `N_SAMPLE=40`, seed 20202. LSF job 153284157 (H100,
   2026-08-05). Log: `2 slot(s), 460 mapped tokens`, `130 atoms matched`, `N_msa 7771`. 4 recycles.
3. Pre-relax triage: the gen2 pool has 1,440 predictions (16 steering cells, half with the protein MSA off, on
   each of the ITT and contact-specialist checkpoints, 40 samples each; plus four 40-sample CRIT-B cells, this one
   included). `scripts/triage.py` (gate on CRIT-C and the
   fold network; rank by breadth of literature elements contacted, by the basic patch, and DSSR motifs) chose 71 for
   relaxation.
4. Relax: `scripts/relax_shard.sh` (`relax_complex.py`, `K_BB=10`, 3,000 iterations, then the B-factor restore).
5. Post-relax gate and picks: `scripts/final_select.py` and `scripts/pick12.py`; `cand_cb` is pick 11 (tag `B-1`,
   best CRIT-B: A152/A153 interplanar angle 8.8 degrees, 6 of 9 footprint elements).
6. Menu: the five banked models plus five new candidates, one per steering axis, were staged for the expert.
   PARTIAL: the staging step that wrote `cand_cb.pdb` (chains A = RNA, B = protein) is not saved; `cand_cb.pdb` is
   coordinate-identical to the relaxed file.
7. The expert replaced model 5 with `cand_cb` (see `../README.md`).
8. Build: `scripts/build_final_r3.py` keeps models 1-4 of the interim verbatim, re-chains `cand_cb` (protein B to A,
   RNA A to 0, protein first, atoms renumbered) as model 5, and rewrites the METHOD block. Format check against the
   official M2439 template passed. PARTIAL: the upload time is not recorded (file built 2026-08-10 00:41; human
   deadline 2026-08-10).

## Check against CASP

`submission/M2439TS820_1..4` equal the relaxed `cand_20`, `cand_02`, `cand_51`, `cand_32` atom for atom, and
`M2439TS820_5` equals the relaxed `cand_cb`; the raw predictions of models 1-4 are byte-identical to their pool
files. `submission/R2439TS820_1..5` equal chain `0` of these. The local file `M2439_DASLAB_AI_HHMI_r3.pdb` is not
copied (one multi-model file with the registration code in its header).
