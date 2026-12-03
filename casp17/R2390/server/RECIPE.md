# R2390 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

A hedge over the two least certain features: the pseudoknot register and the NMN pose. Models 1-3 are unconditioned
predictions chosen for their fit to the homologous crystal fold and for distinct NMN poses; models 4-5 come from a
contact-conditioned specialist run that forces the pseudoknot into the register the research agent's brief proposed
(7-11 with 30-34). All five carry NMN (751 atoms). Built 2026-06-18 in `projects/CAMPAIGN/`; CASP holds
this bundle (the `dev:56` version).

## Code

- Inference commit `dev:06` (branch `dev`) for every pool, from their `gitstate.txt`.
  PARTIAL: the gitstate holds only HEAD, branch and date; an uncommitted diff at launch would not be recorded.
- Campaign commits `dev:55` (first build) and `dev:56` (the stereochemistry fix that produced the held bundle),
  same branch. The scripts in `scripts/` are as of `dev:56`.
- Environments as in `../base/RECIPE.md`. Pools on `H200` (base pool, specialist pools) and `L4` (the two
  10-checkpoint pools), bf16.
- Checkpoints:
  - `release_data/checkpoints/calibrated_20260424/A1_complex_no_tpl.pt` (models 1-3);
  - `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`
    (models 4-5): an atom-template and contact conditioning specialist, not part of the fleet. It is released as
    the atom template and contacts specialist.

## Steps

1. **Inputs.** MSA, template CSVs and the holo input JSON as in `../base/RECIPE.md` step 1, plus
   `scripts/build_specialist_pk_inputs.py`, which wrote `inputs/specialist/contact_pkonly_nmn.json` (5 pseudoknot
   contact pairs 7-34 ... 11-30, with NMN) and the unused 11-pair variant.
2. **Pools.** `scripts/single_fleet.sh` (`fleet_predict.py`), one job per pool, all with seeds 101, 202, 303,
   `N_sample` 5, `--top_n 5 --rank_by plddt --max_per_ckpt 1 --postprocess none`:
   - `base` (job 151398580, the base arm's pool, 75 predictions): source of model 1.
   - `ahs_1tpl` (job 151398590): `inputs/fleet_specs/calibrated_20260424_msa_both.yaml`, `inputs/bare_input_holo.json`,
     the 1-template CSV; 150 predictions. Source of model 2.
   - `ahs_2tpl` (job 151398589): the same spec with the 2-template CSV; 150 predictions. Source of model 3.
   - `spec_pkonly` (job 151398595): `inputs/fleet_specs/specialist_contact_msaoff.yaml`,
     `inputs/specialist/contact_pkonly_nmn.json`; 15 predictions. The log confirms 5 of 5 contacts mapped. Source of
     models 4-5.
   - Also scored but the source of no held model: `spec_pk` (job 151398593, 11 contacts: P1 and pseudoknot), and,
     added later the same day, `spec_pose` (job 151428757, an NMN pose atom template from 8HB8; it made the pocket
     worse and was dropped).
   - PARTIAL: the `bsub` lines are not saved (the campaign's `submit_all.sh` is a stale R2387 copy). The job logs
     show the spec, input and output of each pool.
   - `fleet_predict.py` passed `--inference_dropout True` to `predict_rna.py` by default. That flag was a no-op
     before 2026-10-16, so no dropout was applied; a re-run drops it.
   - The checkpoint id was passed as `--model_name`, so all runs used 4 recycles, not 10.
3. **Scoring.**
   - `scripts/mechanism_score.py`: pseudoknot pairs 7-34 ... 11-30 (`pk_formed`), A24-A28 minor-groove triplex, P1,
     NMN nicotinamide pocket (H-bonds and stacking), chain breaks. Written to `analysis/mechanism_score.tsv` (405
     predictions). The unconditioned pools almost never formed this register (base 0 of 75); the forced runs did
     (spec_pkonly 14 of 15 with all 5 pairs).
   - `analysis/holo_rbs_pk.json` (150 holo predictions): a register-free check that the 3' ribosome-binding site is
     paired (`rbs_pk`), a flag for the forced register (`expert_reg`, the research agent's register), and the
     TM-score to the insert-free core of the NMN-bound crystal 8HB8 (`tmnat`; reference
     `analysis/refs/8HB8_core.pdb`, a public PDB entry). PARTIAL: no saved script produced this file.
   - The `valid` flag is not used: it fires on a stretched C1'-C1' distance at the P1/pseudoknot junction in the
     forced models, while every O3'-P bond is intact.
4. **Selection.** `scripts/select_ahs_final.py`:
   - models 1-2: holo predictions with the forced-register flag off and at least 3 NMN pocket H-bonds, sorted by
     `tmnat` then pLDDT, kept greedily if the NMN centroid is at least 2.0 A from every earlier pick after RNA
     superposition;
   - model 3: the next such prediction with an NMN centroid at least 2.5 A from all picks;
   - models 4-5: forced-register holo predictions (`pk_formed` at least 4), sorted by mechanism score, then pocket
     H-bonds, then pLDDT, with the same pose rule.
   - The first run took models 4-5 from `spec_pk` (11 contacts). Those stayed clashy after relax, so models 4-5 were
     re-picked from `spec_pkonly` (relaxed clashscores 0.9 and 0.0). PARTIAL: how the re-pick was run is not saved
     (the script as copied still accepts both pools); `picks/ahs_picks.tsv` records the result.
   - An earlier selector, `select_ahs` in `select_top5_r2390.py` (four forced-register models plus one unforced
     model), was superseded and is not part of this arm.
5. **RNA relax and clash arbitration.** As in `../base/RECIPE.md` steps 5-6, on `openmm/ahs/`. The PROVENANCE gives 500
   iterations for model 1, 20 for models 2-3 and 300 for models 4-5. The relaxed model won all five ranks (raw
   17-40, relaxed 0.0-3.7). PARTIAL: the relax runs were started in the agent session; see the base
   recipe.
6. **Holo relax (all five).** `scripts/relax_holo_nmn_bb.py` as in base step 7, on `holo_relax/in/ahs_rank0N.pdb`,
   then `restore_pdb_atoms_and_bfactors.py` on each output RNA (`holo_relax/rna_restored/`). The free bases bent one
   exocyclic atom (A30 N6 on model 1); the base planarisation below replaced that base.
7. **Stereochemistry fixes (all five; the fix we made after the first build).** `scripts/idealize_5p_phosphate.py`
   and `scripts/planarize_bases.py` as in base step 8, into `submissions/casp_upload/ship/ahs/rank_0N_pdb.pdb`.
8. **Formatting.** `scripts/build_casp_submission.py` (METHOD from `scripts/method_ahs.txt`), then
   `scripts/add_nmn_to_ts.py` with the relaxed NMN of all five models (`holo_relax/out/ahs_rank0N.pdb`; chain `1`,
   `l01`, prime-free names), then `scripts/restore_nmn_plddt.py`. PARTIAL: command lines not saved.
   - The local file `projects/CAMPAIGN/submissions/casp_upload/R2390_ahs.pdb` equals
     `submission/R2390TS859_1..5` atom line for atom line (checked; the audit agrees). It is not copied: it is a
     multi-model file with the registration code in its header.
9. **Checks on the final files** (PROVENANCE numbers): OpenStructure sterics check 0 atoms removed in all five; no
   base at 0.05 A plane RMSD or more; Phenix clashscore of the RNA 4.6, 5.5, 4.6, 0.0, 2.7; NMN-RNA overlaps 0; NMN
   pose centroids 2.5-7.0 A apart; TM-score between picks 0.24-0.56.

## Ligand-pose files

CASP also holds `R2390LG859_1..5` (in `submission/`), taken from the CASP ligand tarball. Each is the TS model's RNA
block plus the NMN as an RDKit MDL block, with the same coordinates as `R2390TS859_<k>` (checked). We built them as a
format conversion (same coordinates as the TS models; no modelling change); no local script records it.

## Register of the held models (DSSR on the held files)

- Models 1 and 2: P1 2-5::17-20 with the pseudoknot 11-14::31-34 (model 2 has only 11-13::32-34). This is the
  register the unconditioned checkpoints prefer.
- Model 3: P1 1-6::13-18 with the pseudoknot 8-11::30-33, four of the five forced-register pairs. The selection
  labelled it "natural register" because its forced-register flag was off; by DSSR it is the research agent's
  register less its terminal pair. So the bundle is two model-preferred and three research-agent-register models,
  not three and two as the PROVENANCE says.
- Models 4 and 5: P1 1-6::13-18 with the full pseudoknot 7-11::30-34.
