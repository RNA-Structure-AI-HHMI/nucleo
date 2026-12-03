# R2387 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

A two-axis hedge over a pool of 375 predictions (360 from 2026-06-16 plus 15 from the 06-17 quartet run; the base
pool was not part of it). Models 1-3 share the NAD+-II fold with the core quartet U8-G15-A19-A38 and differ in the
NAD+ pose; models 4-5 are two alternative global folds. Model 1 comes from the run added on the last day, in which
the atom template covered both the NAD+ pocket and the quartet. Models 1-4 are RNA + NAD+ (967 atoms), model 5 is
RNA only (923 atoms). This is the third version of the bundle (v3, 2026-06-17);
CASP holds v3. Built in `projects/CAMPAIGN/`.

## Code

- Inference commit `dev:52` (branch `dev`) for the 2026-06-16 pools, from their `gitstate.txt`.
- The model 1 run (job 151327188, 2026-06-17) recorded HEAD `dev:54`. The v3 PROVENANCE names `dev:52` for it;
  the gitstate wins. Between the two commits only docs, Claude command files and the repo copy of
  `scripts/restore_pdb_atoms_and_bfactors.py` changed, so the model code is the same.
- Campaign commit `dev:53` (same branch): scripts, inputs and bundles. The v3 bundle was built on `dev:54` with
  the campaign files uncommitted; they went into `dev:53`.
- Environments: `nucleo` (inference, scoring, OpenMM, formatting), `nucleo_openmm` (GAFF holo relax), DSSR for
  the quartet and pairing detectors, USalign (`-mol RNA`) for TM-scores. site modules `cuda/12.8 gcc/12.3`,
  `A100`, bf16.
- Checkpoints:
  - `release_data/checkpoints/calibrated_20260424/{A1_complex_no_tpl,A2_complex_tpl,A3_rnaonly_no_tpl}.pt` (models 2,
    3, 5);
  - `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`
    (models 1 and 4): an atom-template and contact conditioning specialist, not part of the fleet. It is released
    as the atom template and contacts specialist.

## Steps

1. **Inputs.** MSA and C1' template CSV as in `../base/RECIPE.md` step 1.
   - `scripts/build_specialist_inputs.py` built the NAD+ pocket atom template from the 8HBA entry of the v341 training
     set (`inputs/atom_templates/nad_pocket_8hba.cif`) and `inputs/specialist/atomtpl_contact_nad.json`.
   - `scripts/build_specialist_inputs_quartet.py` (2026-06-17) added the quartet residues and three quartet contacts:
     `inputs/atom_templates/nad_pocket_quartet_8hba.cif`, `inputs/specialist/atomtpl_contact_nad_quartet.json`.
2. **Pools.** `scripts/submit_all.sh` submits `scripts/single_fleet.sh` (`fleet_predict.py`) once per pool, all with
   seeds 101, 202, 303, `N_sample` 5, `--top_n 5 --rank_by plddt --max_per_ckpt 1 --postprocess none`:
   - `ahs2tpl` (job 151289293): `inputs/fleet_specs/calibrated_20260424_msa_both.yaml`, input
     `inputs/bare_input_holo.json`, the 2-template CSV; 150 predictions. Source of models 2, 3, 5.
   - `spec_atomtplcon` (job 151289296): `inputs/fleet_specs/specialist_atomT_contact.yaml`, input
     `inputs/specialist/atomtpl_contact_nad.json`; 15 predictions. The log confirms 237 atom-template atoms over 10
     residue mappings and 13 of 13 contacts mapped. Source of model 4.
   - `spec_quartet` (job 151327188): the same spec with `inputs/specialist/atomtpl_contact_nad_quartet.json`;
     15 predictions; 324 atoms over 14 mappings, 16 of 16 contacts mapped. Source of model 1.
     PARTIAL: the `bsub` line for this job is not saved; its log shows `single_fleet.sh` with the spec, input and
     output above.
   - Also in the selection pool, but the source of no held model: `ahs1tpl` (150, 8HBA-only template) and the
     atom-template-only and contact-only specialist runs (15 each).
   - `fleet_predict.py` passed `--inference_dropout True` to `predict_rna.py` by default. That flag was a no-op
     before 2026-10-16, so no dropout was applied; a re-run drops it.
   - The checkpoint id was passed as `--model_name`, so all runs used 4 recycles, not 10 (`num_recycles: 4` in the
     confidence summaries).
3. **Scoring.**
   - `scripts/mechanism_score.py`: pseudoknot pairs 11-42, 12-41, 13-40, 14-39; A29-A33 minor-groove triplex; P1;
     NAD+ nicotinamide pocket bonus; chain breaks (validity). Written to `analysis/mechanism_score.tsv` for the 420
     predictions of 06-16. It was checked on 8HBA first (pseudoknot 3/4, triplex 5/5).
   - `scripts/analyze_quadruplex.py`: DSSR multiplet U8-G15-A19-A38 plus base coplanarity and inter-base H-bonds,
     written to `analysis/quartet_pool.tsv` (420) and `analysis/quartet_specquartet.tsv` (the 15 quartet-run
     predictions). It fires on 8HBA, 8GXB and 8HB3.
4. **Models 2 and 3.** `scripts/select_top5.py --ahs-only`: all pools except base; valid (no chain breaks) and
   quartet formed; sorted by mechanism score, then holo, then pLDDT; greedy, keeping a pick only if its TM-score to
   every earlier pick is at most 0.85, at most one per pool and checkpoint. Its picks 1 and 3 (A2 MSA-on s202/0,
   A1 MSA-on s101/0) are server models 2 and 3. Its other picks were not kept.
5. **Models 4 and 5.** Chosen by the critic agent as the most divergent valid non-quartet folds (TM-score 0.40-0.48
   to the quartet models), one with NAD+ and one without, and different from each other (TM-score 0.36): specialist
   `spec_atomtplcon` s101/3 (NAD+ in the 8HBA pose) and A3 MSA-off s101/2. PARTIAL: no script records this search;
   the numbers are from the v2 PROVENANCE.
6. **Model 1.** All 15 `spec_quartet` predictions form the quartet. s303/0 was picked as the one meeting every
   requirement: quartet, pseudoknot 3/4, triplex 5/5, NAD+ 1.6 A from the 8HBA pose after pocket superposition,
   pLDDT 94.0. It replaced v2's A2 MSA-off pick. PARTIAL: the pick was the critic agent's call, run in the agent
   session; the pseudoknot, triplex and pose numbers are quoted from the v3 PROVENANCE and are not in a saved table.
7. **Relax.**
   - Models 1-3: the critic agent's restrained relax, `scripts/relax_quartet_restrained.py` (env `nucleo_openmm`) on
     the raw prediction with its NAD+: quartet residues restrained at 200 kcal/mol/A^2, other backbone at 10, other
     bases free, NAD+ (GAFF) at 3; amber14 + GBN2; the script's default is 3000 iterations. Outputs
     `holo_relax_v3/r1_holo.pdb` and `holo_relax_v2/quartet/rank_0{1,3}.pdb`. An unrestrained relax kept the quartet
     in 1 of 5 models; this one in 5 of 5.
   - Model 4: `scripts/relax_holo_nad_bb.py` (backbone 10, bases free, NAD+ 3) on the raw prediction, output
     `holo_relax_v2/altfold/r4_holo.pdb`; TM-score 0.997 to the raw fold.
   - Model 5: `scripts/run_openmm_variant.py --variant openmm_only --openmm-k 10` (OpenMM all-atom restrained at
     10, 100 iterations), output `openmm_v2/altfold/r5_in.openmm.pdb`.
   - The holo relax replaces the workflow's OpenMM step, which relaxed the RNA alone and re-attached the ligand; we
     fixed it to relax RNA and ligand together and re-ran it. PARTIAL: the commands for these relax runs (iteration
     counts, input staging) are not saved. The RMSD between each relaxed RNA and its raw prediction (0.2-0.5 A)
     shows the raw picks were the inputs.
8. **Restore.** `scripts/restore_pdb_atoms_and_bfactors.py` against each raw prediction restored the 5'-phosphate
   and RNA pLDDT B-factors, into `openmm_v3/final/rank_0{1..5}_pdb.pdb`.
   PARTIAL: no script.
9. **Formatting.**
   - `scripts/build_casp_submission.py` (METHOD from `scripts/method_ahs.txt`), then `scripts/add_nad_to_ts.py`
     with the relaxed NAD+ of models 1-4 (chain `1`, `l01`, prime-free names), then
     `scripts/restore_nad_plddt.py --tag ahs_v3` for the NAD+ B-factors.
   - The local file `projects/CAMPAIGN/submissions_v3/casp_upload/R2387_ahs.pdb` equals
     `submission/R2387TS859_1..5` atom line for atom line (checked; the audit agrees). It is not copied: it is a
     multi-model file with the registration code in its header.
   - After the build, NAD+ was a single fragment with no broken bonds and RDKit-valid in all four holo models, and
     NAD+-RNA heavy-atom overlaps below 2.0 A were 0.

## Ligand-pose files

CASP also holds `R2387LG859_1..5` (in `submission/`), taken from the CASP ligand tarball. Each is the TS model's RNA
block plus the NAD+ as an RDKit MDL block, with the same coordinates as `R2387TS859_<k>` (checked); model 5 has no
ligand block, as its TS model has no NAD+. No local file, script or record describes building or uploading them; the
campaign log says no LG file was built. PARTIAL: their origin is not recorded.

## Earlier versions (not held)

- v1 (06-16, `submissions/casp_upload/R2387_ahs.pdb`): five holo models chosen by mechanism score; none formed
  the quartet. Its model 1 became expert model 2 (`R2387TS820_2`, 0.01 A C1' RMSD).
- v2 (06-16, `submissions_v2/casp_upload/R2387_ahs.pdb`): the two-axis design with A2 MSA-off as model 2; its
  models 1, 3, 4, 5 are held models 2-5.
- PARTIAL: whether v1 or v2 was uploaded before v3 cannot be seen in the download, which keeps only the last upload.
