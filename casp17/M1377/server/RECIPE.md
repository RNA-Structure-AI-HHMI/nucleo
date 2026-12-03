# M1377 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

One checkpoint conditioned three ways (protein atom template, protein token template, interface contacts), a 150
prediction pool, a validity and anchor gate, top 5 by gPDE with one interface-diversity swap, OpenMM, and a
restrained base-stack steer on four of the five models. Built 2026-06-11..13 in `projects/CAMPAIGN/`.

Two record corrections, from the audit:
- The 2026-06-13 upload of this bundle used chains `0`/`1`/`2` and was rejected. CASP holds the chain-relabelled
  copy (`A`, `B`, `0`) built on 2026-06-18. The coordinates are the same.
- The campaign also uploaded these coordinates as DASLAB_AI_HHMI. That upload was rejected too; CASP's TS820 is the
  later expert bundle (`../expert/`). The download wins.

## Code

- Branch `dev`, HEAD `dev:05` throughout 2026-06-11..15 (no commit in between), with an
  uncommitted diff in `fleet_predict.py`, `nucleo/data/dataset_rna.py`, `nucleo/data/infer_data_pipeline_rna.py`
  and some docs (listed in `submissions/casp_upload/GITSTATE_ahs.txt`, captured 2026-06-15).
- PARTIAL: the diff itself was not saved, and the pool jobs (2026-06-12) did not stamp a git state. The campaign was
  committed afterwards in `dev:08` (2026-06-16).
- Environments: `nucleo` for inference and scoring (site modules `cuda/12.8 gcc/12.3`, `A100`, bf16);
  `nucleo_openmm` for relax and steer; Phenix 2.0 for clashscores.
- Checkpoint: `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`
  (the inference-time-trained base checkpoint, the only one trained on atom templates, token templates and contacts
  together). It is beyond the fleet and is released as the atom template and contacts specialist.

## Steps

1. **Conditioning inputs.** `scripts/build_cond_diagnostics.py` writes:
   - `inputs/templates/vegf_dimer_2VPF_AB.cif`: 2VPF chains A+B, residues 13-108, 1546 atoms (RBD atom template);
   - `inputs/templates/hbd_1VGH_CAasC1.cif`: 1VGH chain A, residues 1-55, CA renamed C1' (HBD token template);
   - `inputs/json/server_pool/M1377_cond_a.json` and `M1377_cond_b.json`.
   - Mode a: RBD atom template + contacts `C:67-A:137` and `C:204-B:137` (weight 1.0); HBD free.
   - Mode b: mode a + the 1VGH token template on both protomers (chain map A->A, B->A, residue offset 110).
   - PARTIAL: the `_msa` JSONs were made in the agent session; they differ only by `unpairedMsaPath` ->
     `inputs/msa/M1377_C.a3m` (rMSA, LSF job 151092099, about 40 shallow hits). No protein MSA; no RNA template.
2. **Pool (150 predictions).** `scripts/submit_ahs_prod.sh` launches `scripts/single_ahs_prod.sh` four times (LSF jobs
   151146377-380, 2026-06-12):
   - mode a, MSA off and on, seeds 101-1010 (10 seeds); mode b, MSA off and on, seeds 101-505 (5 seeds); `N_sample` 5;
   - `runner/predict_rna.py` with `--data.template.enable_atom_template True --max_atom_templates 3
     --data.template.atom_template_inject_mode both --data.template.enable_contact True`, `enable_3D` True for mode b
     only, 2D / 1D off, `--inference_dropout False`, `--postprocess.recipe none`, `--ranking.top_n 0`;
   - the checkpoint id was passed as `--model_name`, so the jobs ran 4 recycles, not 10;
   - `submit_ahs_prod.sh` is a driver reconstructed after the runs from the four job logs.
3. **Selection.** `scripts/select_ahs.py` (defaults: anchor 5 A, at most 2 per seed, at least 1 mode-a pick):
   - gates: no backbone break (protein C-N or RNA O3'-P over 2.5 A), C2 symmetry (A->B angle 165-195 degrees and arm
     dock-symmetry RMSD at most 15 A), both cognate anchors U67-A:Cys137 and U204-B:Cys137 within 5 A (heavy atoms);
   - 16 of 150 survive; rank by gPDE (ascending). The `chain_pair_iptm` tie-break is inert here (0.208 for every
     prediction). Output `submissions/ahs_staging/selection_manifest.tsv`.
4. **Interface-diversity swap.** `scripts/interface_redundancy.py` (aptamer-HBD contact Jaccard and arm pose RMSD
   after HBD superposition) showed picks b MSA-on s505/4 and s202/1 bind the same way (Jaccard 0.41, 6.1 A).
   s202/1 was replaced by b MSA-off s303/0 (Jaccard at most 0.19 with the others). The shipped order is in
   `submissions/ahs_staging/selection_manifest_SHIPPED.tsv` and in `models.tsv`.
   - PARTIAL: the swap was the critic agent's call; no script applies it.
5. **Relax.** `scripts/run_openmm_variant.py --variant openmm_only --openmm-iter 100` (amber14-all, unrestrained, full
   protein + RNA system) on the five raw picks, then `scripts/restore_pdb_atoms_and_bfactors.py` (5' phosphate and
   pLDDT B-factors back). `scripts/phenix_interface_clashes.py` counts protein-RNA clashes from `phenix.clashscore`
   (raw 206-340, mostly resolved by OpenMM).
6. **Base-stack steer.** `scripts/steer_all.sh` runs `scripts/restrained_stack_refine.py --k-stack 8000 --d0 0.37
   --k-global 0 --iter 500` (a centroid restraint pulling each U67/U204 ring onto its Cys137 SG, then free
   minimisation) and the restore step on ranks 1-5.
   - Ships steered for models 1, 2 and 4 (`openmm/ahs_stack/rank_0{1,2,4}_stack.fixed.pdb`) and model 3
     (`openmm/ahs_cand303/c303_stack.fixed.pdb`); model 5 ships un-steered (its steer raised clashscore to 55.8).
     Checked by md5 against `submissions/ahs_final_steered/`.
   - `steer_all.sh` is reconstructed from the steer log; it predates the swap, so its rank 3 is the dropped s202/1.
   - PARTIAL: the s303/0 OpenMM and steer runs (`openmm/ahs_cand303/`) ran in the agent session; their flags are not
     recorded beyond PROVENANCE ("steers to a clean bilateral stack", clashscore 0.0).
   - PARTIAL: PROVENANCE says model 1 needed 300 OpenMM iterations; that file was used only in the unshipped
     un-steered bundle. The steered model 1 starts from the 100-iteration relax (per `steer_all.sh`).
   - PARTIAL: per-rank Phenix arbitration (raw vs relaxed vs steered) is described but has no saved table for this arm.
7. **Formatting.** `scripts/build_casp_submission_complex.py` wrote the 5-model file with chains `0`/`1`/`2`
   (`submissions/casp_upload/steered/M1377_DASLAB_AI_HHMI_SRV.pdb`). CASP rejected it. The verifier output kept on
   disk (`server_prediction_bundles/error.txt`, from the AI_HHMI upload of the same coordinates) says protein chain
   ids must be alphabetic; the RNA chain `2` then matched nothing in the template.
   - PARTIAL: on 2026-06-18 the file was relabelled to `A`, `B` (protein) and `0` (RNA), keeping OP3 and OXT and
     trimming lines to 80 columns, giving
     `projects/CAMPAIGN/server_prediction_bundles/corrected/M1377_DASLAB_AI_HHMI_SRV.pdb`.
     No script for the relabel is saved.
   - That file equals `submission/M1377TS859_1..5` atom line for atom line (checked; the audit agrees). It is not
     copied: it is a multi-model file with the registration code in its header.
   - The METHOD line says every model used the 1VGH template. Model 1 is a mode-a model and had none.
   - The copied `build_casp_submission_complex.py` has its example registration code replaced by a placeholder. Its
     chain mapping (A,B,C -> 0,1,2) is the bug that caused the rejection; it is kept as the record of what ran.
