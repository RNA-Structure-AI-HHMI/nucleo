# M1439 base arm (TS488, DASLAB_HHMI_BASE): recipe

The frozen `calibrated_20260424` fleet, with a target-specific addition that BASE took through the joint run with
the other arms: the I-AniI protein fold pinned to a token-3D template made from PDB 1P8K. Top 5 by pLDDT with an
RNA-fold diversity filter, backbone-restrained OpenMM, CASP formatting. Built 2026-07-13..14 in
`projects/CAMPAIGN/`, uploaded 2026-07-15. CASP holds models 1-5; they match
`submission/M1439_DASLAB_BASE.pdb` of the campaign atom for atom (audit: reproduced, same order).

## Code

- Branch `dev`. No git state was stamped at launch.
- PARTIAL: the branch HEAD on 2026-07-13 was `dev:12` (2026-07-06), with an uncommitted working tree. The run
  logs' line numbers in `nucleo/data/infer_data_pipeline_rna.py` match the version committed later in `dev:13`
  (2026-07-15 19:58). `runner/predict_rna.py` and `fleet_predict.py` did not change between `dev:12` and
  `dev:14`, so `dev:14` is the closest committed code. The campaign record itself was committed in `dev:15`
  / `dev:16` (parent `dev:14`).
- Environments: `nucleo` (inference, selection; site modules `cuda/12.8 gcc/12.3`, bf16), `nucleo_openmm`
  (relax).
- Checkpoint: `release_data/checkpoints/calibrated_20260424/A2_complex_tpl.pt` (all five picks). The pool also
  held `calibrated_20260424_re0512/A2_complex_tpl.pt`; none of its predictions was picked. Both are fleet members.

## Steps

1. **Sequences.** `inputs/sequences/rna.seq` (372 nt, our chain A) and `prot.seq` (277 aa, our chain B), from the
   CASP target page. Stoichiometry assumed 1:1 (CASP later confirmed A1B1 in the re-issue M2439).
2. **RNA MSA.** rMSA (shared install `rmsa_job.sh`, LSF job 153076420) on the RNA: 3007 sequences, canonicalised
   (T to U, inserts stripped, query first) to `inputs/msa/M1439_A.a3m`. The protein ran single-sequence
   (`inputs/msa/M1439_B_query_only.a3m`).
   - PARTIAL: the canonicalisation was done inline; no script was saved.
3. **Protein fold pin.** `scripts/build_protein_pin.py` aligns 1P8K chain Z (I-AniI bound to DNA, 2003) to the
   query, maps 254 of 277 residues (query 23-276), and writes one pseudo-atom per residue named `C1'` (protein CA
   renamed) to `inputs/templates/scaffold_prot_c1.cif`. Without it the model misfolds the protein (TM 0.33 to
   1P8K); with it, 0.87 (smoke job 153083804).
4. **Input JSON.** `scripts/setup_expert2.py` writes `inputs/json/base/M1439_expert2_free.json`: RNA + protein,
   `template_cif` = the protein pin, chain map B to B, `template_unified_slot: false` (pins the fold, leaves the
   docking free). No contacts.
   - The fleet harness also injected the arm's `A.templates.csv` (JohnTBM RNA templates); the featurizer keeps
     `template_cif` and drops the CSV (log: `1 slot(s), 254 mapped tokens`). No RNA template reached the model.
5. **Inference.** Fleet spec `inputs/fleet_specs/m1439_expert2.yaml` (A2_complex_tpl base and re0512; MSA on,
   templates on, contacts off). `scripts/single_fleet_cond.sh` runs `fleet_predict.py` -> `runner/predict_rna.py`:
   `N_step 200`, `N_sample 5`, `gamma0 0.8`, seeds 101 / 202 / 303, LSF job 153083810 (H100). 30 predictions.
   - The checkpoint id was passed as `--model_name`, so the runs used 4 recycles, not 10 (`num_recycles 4` in the
     confidence JSONs).
   - `fleet_predict.py` passed `--inference_dropout True`. Before 2026-10-16 this was a no-op (no dropout was
     applied). A re-run drops the flag (refused since 2026-10-24).
   - A second pool with a JohnTBM RNA template (input `M1439_base2_tpl`, RNA and protein in one CIF, job
     153083825, 30 predictions) joined the selection pool; it scored lower pLDDT (48-53 against 58-62) and gave no
     pick.
6. **Selection.** `scripts/select_m1439_v2.py`, `diverse_pick`: sort the 60-prediction pool by pLDDT, accept a
   candidate unless its RNA C1' TM-score (USalign) to an earlier pick is >= 0.85, stop at 5. `selection.py`
   (`base_policy_top5`) is only a fallback for fewer than 5 picks; it was not needed. All five picks are
   A2_complex_tpl, seeds 101 and 202, pLDDT 62.06 to 61.00 (`models.tsv`).
   - Record correction: `PROVENANCE_BASE.md` describes this step as `base_policy_top5(max_per_ckpt=2)` with a
     diversity filter; the code is the greedy diversity pick above.
   - `scripts/selection.py` is the library as of commit `dev:14`; `base_policy_top5` is identical in the
     earlier version.
7. **Relax.** `scripts/relax_bundle.sh` -> `scripts/relax_complex.py` (amber14-all + implicit gbn2; protein N / CA
   / C / O / OXT and RNA sugar-phosphate backbone restrained at 10 kcal/mol/A^2; bases and side chains free; RNA
   5'-phosphate stripped; 3000 iterations; CUDA, L4), job 153083831. Then
   `scripts/restore_pdb_atoms_and_bfactors.py` restores the 5'-phosphate and per-atom pLDDT as B-factors.
   - PARTIAL: `relax_complex.py` was edited on 2026-07-14 (backbone constant made an environment variable, default
     still 10), after this relax ran; the copy here is the later file.
   - PARTIAL: the METHOD text mentions "per-model Phenix clashscore arbitration"; the record shows only the
     relaxed models and their clashscores (0.24-1.52), no raw-versus-relaxed choice.
8. **CASP format.** `scripts/build_casp_m1439.py <relaxed_dir> <AUTHOR> <method.txt> <out>`: protein to chain `A`,
   RNA to chain `0`, protein first, all heavy atoms (RNA 5'-OP3, protein OXT), element column, pLDDT B-factors,
   `PARENT N/A`. METHOD text sent:

   ```
   DASLAB Nucleo frozen fleet 0424: top-5 by pLDDT among complex A2
   (template) predictions. The I-AniI protein fold was pinned to a
   token-3D template of the LAGLIDADG homing endonuclease (PDB 1P8K
   chain Z, CA->C1'); the 372-nt group I intron core folded from a
   deep rMSA. OpenMM amber14-all backbone-restrained relaxation;
   per-model Phenix clashscore arbitration.
   ```

## QC recorded at submission

- Format check (`scripts/casp_format_check.py` against a self-made atom template; no official template): pass.
- Protein vs 1P8K chain Z (pre-relax): TM 0.81-0.88, RMSD 2.3-3.0 A.
- RNA secondary structure vs the comparative (CRW) model of this intron: 51 of 51 core pairs.
- Phenix clashscore 1.52 / 0.30 / 0.36 / 0.24 / 0.67. OST: models 1, 2, 4, 5 clean; model 3 one bad bond and one
  bad angle at the re-added 5'-phosphate.
- Known weakness: the docking is unsteered; the maturase sits on its DNA-binding face, 42-59 A from the P4-P6
  domain the literature implicates.
