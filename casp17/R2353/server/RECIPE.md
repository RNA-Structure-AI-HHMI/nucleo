# R2353 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

The base pipeline on the "MSA both" fleet (each calibrated checkpoint run with and without the MSA: 10 cells,
150 predictions), then two of the five Nucleo picks swapped for external predictions to cover the mobile ends.

**Models 1-3 are Nucleo. Model 4 is the AlphaFold3 server. Model 5 is Protenix v1.** Both external models were
relaxed and reformatted by us onto the Nucleo atom layout.

CASP holds models 1-5 (`submission/R2353TS859_1..5`). Their ATOM records are identical to MODEL 1-5 of our local
bundle `submissions/casp_upload/R2353_DASLAB_AI_HHMI_SRV.pdb` and to the shipped files in `models.tsv` (checked
again for this record). The local bundle is not copied: it is not byte-identical to the per-model files CASP
holds, and its header carries our registration line.

## Code

- Commit `dev:42` (branch `dev`), tag `casp17-r2353-final` (on the hash back-fill `dev:43`).
  The fleet ran before that commit from its parent `dev:44` (`dev:42` adds only project files). PARTIAL:
  uncommitted changes at run time are not recorded.
- The tagged commit holds an earlier server bundle: the plain fleet top 5. The AF3 / Protenix swap was made
  after the tag; the held bundle was rebuilt on 2026-05-29 00:51 and committed in `dev:46` (2026-05-31,
  "Update submission", same branch). Held models 1-3 equal models 1, 3 and 4 of the tagged bundle.
- PARTIAL: `scripts/build_af3_swap_rank.py` and the relaxed external-model files (`openmm/ahs_swap/`,
  `openmm/protenix_v1/`) were never committed; they exist only on disk.
- Env `nucleo`; OpenMM through the `nucleo_openmm` worker env.

## Checkpoints

`release_data/checkpoints/calibrated_20260424/` (the same 5 files as the base arm). Fleet spec
`inputs/fleet_spec/calibrated_20260424_msa_both.yaml`.

## Steps

1. **Inputs.** The same as the base arm: `inputs/bare_input.json`, `inputs/R2353_A.a3m`, `inputs/A.templates.csv`
   (JohnTBM, 4 slots: 7YC8, 7YCI_N, 7YCI, 7XD7). See `../base/RECIPE.md` steps 1-2.
2. **Fleet.** `scripts/single_fleet_base.sh` with `FLEET_SPEC=.../calibrated_20260424_msa_both.yaml` and
   `FLEET_TAG=0424_msa_both` (job 150044272, `H100`, 2026-05-28): 5 samples, seeds 101,202,303, `--top_n 5
   --rank_by plddt --max_per_ckpt 1`. 150 predictions; per-cell inputs in `inputs/fleet_variant_json/server/`.
   - `--inference_dropout True` was passed by default. It was a no-op before 2026-10-16; a re-run must drop it.
   - The checkpoint id as `--model_name` gave 4 recycles, not 10.
3. **Fleet top 5.** By pLDDT, one per cell: rank 1 A1 MSA on (91.66), rank 2 A2 MSA off (86.72), rank 3 A2 MSA on
   (86.59), rank 4 A3 wildcard MSA on (86.43), rank 5 A1 MSA off (86.24).
4. **Relax and arbitration of the fleet ranks.** As the base arm: staged to `openmm/ahs/rna_only_inputs/`,
   `scripts/run_openmm_ahs_only.sh` (job 150044456, `L4`; openmm_only, v1, 100 iterations), restore into
   `openmm/ahs_full/`, `scripts/run_clash_ahs.sh` (job 150044462). Relaxed won on all five. On rank 3 (held model 2)
   OpenMM barely moved the model (0.03 A all-atom RMSD; clashscore 17.60 -> 17.53), so that model ships with its
   raw clashes. PARTIAL: the staging and restore commands are not saved.
5. **External models.** We ran the AlphaFold Server and Protenix v1 and supplied their models as an extra pool for
   the workflow. Both predict the identical 394-nt sequence, so residues map 1:1.
   - AlphaFold3 server, job `inputs/external/af3_server_job_request.json` (seed 855554927), model_0 (pTM 0.68).
     `scripts/build_af3_swap_rank.py` wrote its coordinates and per-atom pLDDT onto the Nucleo atom layout
     (`openmm/ahs_swap/af3_model0_rank05.pdb`).
   - Protenix v1: a single CASP-format model (`protenix-v1.pdb`, 8,432 atoms in the Nucleo layout, per-atom pLDDT
     as B-factor), copied unchanged to `protenix_v1_r2353/protenix_v1_model_0.pdb`. PARTIAL: where (server or local
     install) and with which settings it was run is not recorded.
   - Both were relaxed with `run_openmm_variant.py` (openmm_only, v1, 100 iterations) and restored with
     `restore_pdb_atoms_and_bfactors.py`. Phenix clashscore AF3 11.37 -> 0.0, Protenix 12.56 -> 0.47. PARTIAL: the
     relax and restore commands are not saved (the results JSONs are).
6. **Composition.** Keep fleet ranks 1, 3, 4 as models 1-3; AF3 as model 4; Protenix as model 5. Dropped: rank 2
   (A2 MSA off, TM 0.995 to its MSA-on twin) and rank 5 (A1 MSA off, the lowest pLDDT). The reason recorded: AF3
   puts the 3'-proximal region (res ~353-382) 7-11 A from the Nucleo pool, and Protenix places the 5' end
   differently; both add cover where the pool is tight. The workflow chose this composition in the agent session.
   PARTIAL: no script records it.
7. **Format.** `scripts/build_casp_submission.py` with `submissions/method.txt.ai_srv`, gated on one shared atom
   layout across the five inputs: chain `0`, 5 models, 8,432 atoms each. The METHOD text discloses models 4 and 5.
   PARTIAL: the exact command is not saved; the registration argument is left out here.

## Checks and corrections

- The campaign also built `R2353_DASLAB_AI_HHMI.pdb` with these same coordinates for the expert group, and its
  PROVENANCE says the expert arm shipped it. CASP holds it as neither group: TS820 is the later expert bundle
  (see `../expert/RECIPE.md`).
- The comparison notes (`af3_vs_nucleo_comparison.md`, `protenix_v1_vs_nucleo_comparison.md`) say the external
  models are in both AHS bundles; they are held only here, as TS859 models 4 and 5.
