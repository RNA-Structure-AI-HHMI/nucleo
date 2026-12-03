# M2415 base arm (TS488, DASLAB_HHMI_BASE): recipe

The frozen checkpoints and selection rule, on the joint run's inputs: the two complex checkpoints of the
`calibrated_20260424` fleet with a deep U1 snRNA MSA and four ligand-pocket contacts, no structural templates; top 5
by pLDDT behind one ligand-burial gate (the contacts and the gate came from the joint run with the server workflow);
a backbone-restrained full-complex OpenMM minimization. Built 2026-07-06/07 in `projects/CAMPAIGN/`,
uploaded 2026-07-07. The same five models are held as R2415s0 TS488 (chain `0` only, cut out by CASP).

## Code

- Branch `dev`. PARTIAL: no commit or gitstate was recorded for these runs (the note names a tag
  `casp17-m2415-final` and `<PENDING-COMMIT>`; the tag does not exist). The fleet runs (2026-07-07 00:23-04:00)
  follow `dev:12` (2026-07-06 11:49), the last commit on the branch before them; the working tree at run time is
  unknown. The campaign files were committed later in `dev:22` (2026-07-15).
- Environments: `nucleo` for inference and scoring, `nucleo_openmm` for the relax (the campaign PROVENANCE says
  `nucleo`; `single_relax.sh` activates `nucleo_openmm`). site modules `cuda/12.8 gcc/12.3`, bf16.
- Checkpoints: `release_data/checkpoints/calibrated_20260424/A1_complex_no_tpl.pt` and `A2_complex_tpl.pt`.

## Steps

1. **Input.** `scripts/build_input.py` writes `inputs/complex_input.json`: 2 RNA + 10 protein chains + the ligand
   SMILES, chains A-M in CASP subunit order. The contact version `inputs/base_contact_input.json` adds four
   ligand-pocket `contact_pairs` (weight 1.0): 5'SS A3 to ligand O1, U1 C10 and C11 to C12, U1 C11 to N2.
   - PARTIAL: the contact input was written in the agent session for the joint run; no script records it.
2. **MSA.** rMSA on the U1 snRNA only: `inputs/msa/M2415_A.a3m` (6,129 sequences). The 5'SS gets a single-sequence
   file (`inputs/msa/M2415_B.a3m`). Proteins run from single sequence.
3. **Pool (200 predictions).** `scripts/single_fleet_base.sh` runs `fleet_predict.py` five times (LSF jobs
   152006762-766, H200), one per seed 101, 202, 303, 404, 505:
   - `TARGET=M2415_smoke_contact FLEET_SPEC=fleet_specs/smoke_fleet_contact.yaml FLEET_TAG=fleet_pool_s<S>
     SEEDS=<S> N_SAMPLE=20 RANK_BY=plddt INPUT_MSA_DIR=fleet_inputs/M2415`;
   - spec `inputs/fleet_specs/smoke_fleet_contact.yaml`: A1 and A2, `use_msa: true`, `use_contact: true`,
     `use_template: false`, `use_atom_template: false` (the logs confirm no template was read);
   - `predict_rna.py` with `N_step 200`, `N_sample 20`, `gamma0 0.8`; 2 checkpoints x 5 seeds x 20 samples.
   - `fleet_predict.py` passed `--inference_dropout True` by default (the logs say "Inference dropout ENABLED"). That
     flag was a no-op before 2026-10-16, so no dropout was applied; a re-run drops it.
   - The checkpoint id was passed as `--model_name`, so the runs used 4 recycles, not 10 (`num_recycles: 4` in the
     summaries).
   - PARTIAL: the per-seed `bsub` loop is quoted in the PROVENANCE but not saved as a script.
4. **Score.** `scripts/score_pool.py --dir fleet_outputs_fleet_pool_s<S> --tag fleet_s<S>` per seed, concatenated
   into `scores/fleet.csv` (200 rows). PARTIAL: the concatenation is not scripted.
5. **Select.** `scripts/select_base.py`: drop predictions with `min_lig_dist < 1.5` A (ligand buried in the
   polymer), rank by pLDDT, take the top 5. All five are A2 (A2 pLDDT 68-70 vs A1 49-55). The script was written
   after the run to capture the inline selection; it reproduces `base_top5/manifest.tsv`, whose five files equal the
   raw predictions (checked by coordinates).
6. **Relax inputs.** `scripts/build_declashed.py base` copies the picks to `declashed/BASE_rank0N.pdb` (no Zn in
   these picks, so a plain copy). Also written after the run to capture an inline step.
7. **Relax.** `scripts/single_relax.sh` runs `scripts/relax_complex.py <in> <out> 3000` per model (the shipped round
   is LSF jobs 152006908-912, L4, 2026-07-07 02:41; earlier rounds wrote the same files): amber14-all + GBn2
   implicit solvent, GAFF ligand built from the SMILES, protein N/CA/C/O/OXT and RNA sugar-phosphate backbone
   restrained at 10 kcal/mol/A^2, side chains, bases and ligand free, 5'-phosphates stripped, 3000 iterations.
8. **Restore.** `scripts/restore_relaxed.py` puts back OP3/P/OP1/OP2 of residue 1 of both RNA chains and the
   per-atom pLDDT B-factors from the pick; ligand B-factor 36.0.
9. **Format.** `scripts/build_bundle.py` relabels chains to the M-target scheme (U1 snRNA `0`, 5'SS `1`, proteins
   `A`-`J`, ligand HETATM chain `2` resname `l01`) and writes one 5-model TS file with the METHOD text.
   - The local file `projects/CAMPAIGN/submissions/casp_upload/M2415_DASLAB_BASE.pdb` equals
     `submission/M2415TS488_1..5` atom for atom (checked here and by the audit). It is not copied: it is a
     multi-model file with the registration code in its header, so it is not byte-identical to the held files.
   - In the copied `scripts/build_bundle.py` the registration codes are replaced by a placeholder; nothing else
     was changed in any copied script.

## Known defects in the held models

- Model 1 has a distorted G140 base and a bad Asn37 side chain (OST stereochemistry after submission).
- The ligand sits about 38 A from its pocket anchor in all five models: the frozen fleet did not follow the ligand
  contacts. The BASE policy accepts this.
- The METHOD text says "at most three per checkpoint"; no cap was applied (all five are A2).
- CASP holds no ligand-pose (LG) file for TS488 on M2415. It holds LG files for the server and expert groups (see
  their recipes).
