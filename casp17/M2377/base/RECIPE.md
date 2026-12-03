# M2377 base arm (TS488, DASLAB_HHMI_BASE): recipe

The frozen-policy baseline: one frozen checkpoint, the VEGF receptor-binding domain (RBD) pinned by a protein token
template, no MSA, no RNA template, no contacts. The ten best predictions by pLDDT among those that pass a validity
gate, ranks 1-5 as v1 and ranks 6-10 as v2, with no conformer-specific choice. Then OpenMM and formatting. The
predictions were made for M1377 on 2026-06-12; no new inference was run for M2377. Selected and built 2026-06-27 in
`projects/CAMPAIGN/` and uploaded the same day (server deadline). CASP holds it for M2377v1 and
M2377v2, and holds chain `0` (the RNA) of each model as R2377v1 / R2377v2.

Record corrections (the download wins):
- The METHOD text says "max 2 per seed". The held set has three models from seed 404 and three from seed 303. It is
  simply the top ten by pLDDT among the gate-passing predictions (recomputed here: a cap of 2 per seed would have
  dropped s404/4 and s303/3).
- `results/frozen_base_top10_paths.json` is stale (an earlier pass with a cap of 2 per seed). Its first five match
  v1, but its last five list s505/3 and s202/2 where CASP holds s404/4 and s303/3. models.tsv gives the held list,
  traced by coordinates.
- A first BASE built from the conditioned pool (`_superseded/`, `strategy_armarr/BASE_v{1,2}/`) was replaced before
  upload and is not held.

## Code

- Inference (2026-06-12, LSF job 151146016, `A100`): PARTIAL: no git state was stamped. HEAD was `dev:05` on
  branch `dev` from 2026-06-11 to 06-15, with an uncommitted diff in `fleet_predict.py`,
  `nucleo/data/dataset_rna.py` and `nucleo/data/infer_data_pipeline_rna.py` (diff not saved).
- Selection and build (2026-06-27, CPU only): PARTIAL: HEAD most likely `dev:20` (saved 2026-06-26 for an unshipped
  probe; no commit on 06-27). The M2377 scripts were committed on 2026-07-16 in `dev:21`; the M1377 ones on
  2026-06-16 in `dev:08` and 2026-06-21 in `dev:07`.
- Environments: `nucleo` (site modules `cuda/12.8 gcc/12.3`, bf16), `nucleo_openmm` (OpenMM 8.5.1).
- Checkpoint: `release_data/checkpoints/calibrated_20260424/A2_complex_tpl.pt` (fleet member; the only frozen
  checkpoint that follows a protein 3D template, per the M1377 template matrix).
- `--model_name A2_complex_tpl` with a checkpoint id: 4 recycles, not 10 (`num_recycles` 4 in the summary JSONs).
  `--inference_dropout False`.

## Steps

1. **Inputs.** `scripts/build_base_inputs.py` wrote `inputs/templates/vegf_dimer_CAasC1_2VPF_AB.cif` (PDB 2VPF chains
   A+B, the RBD dimer, CA renamed C1' so it can fill the token-template slot) and `inputs/json/M1377_base_tok.json`
   (2 VEGF chains + the RNA; `template_unified_slot` true; chain map A->A, B->B). HBD free.
2. **Pool (25 predictions used).** `scripts/submit_base_prod.sh` -> `scripts/single_base_matrix.sh` with
   `CKPT=A2_complex_tpl TPLMODE=tok`, seeds 101, 202, 303, 404, 505, `N_sample` 5:
   `runner/predict_rna.py --use_msa False --data.template.enable_3D True --data.template.enable_atom_template False
   --data.template.enable_contact False --data.template.enable_2D False --data.template.enable_1D False
   --postprocess.recipe none --ranking.top_n 0`. The atom-template cell of the same sweep (frozen checkpoints ignore
   atom templates) supplied no model.
3. **Gate.** The gate of `scripts/select_base_filtered.py` (`analyze()`): no backbone break (protein C-N or RNA
   O3'-P over 2.5 A), A->B rotation 165-195 degrees, and the same transform maps aptamer arm 1 (nt 57-79) onto arm 2
   (nt 194-216) within 15 A. Plus a threading screen (`scripts/screen_pool.py`, `scripts/threadlib.py`) from the
   M1377 campaign, which BASE took through the joint run. Recomputed here: 13 of 25 pass the geometric gate; the
   record says 12 after threading. The highest-pLDDT predictions fail on arm asymmetry (s202/1, s303/4: dock
   symmetry 63 and 135 A) or a break (s202/0).
   - PARTIAL: the final selection ran in the agent session, not with the script as written (its defaults are top 5
     and at most 2 per seed). No selection table for the held ten is saved.
4. **Selection.** Top ten survivors by pLDDT (52-54; the pool is low-confidence). Ranks 1-5 -> v1, ranks 6-10 -> v2.
   Bundle order = pLDDT order.
5. **Relax.** `scripts/run_openmm_variant.py` on `strategy_armarr/FROZEN_v{1,2}/staging/rank_0N_raw.pdb` (copies of
   the raw predictions, checked by coordinates): amber14-all unrestrained minimisation of the full protein + RNA
   system. PARTIAL: the command line is not logged; output names and defaults point to `--variant openmm_only`,
   100 iterations.
6. **Formatting.** `scripts/build_casp_armarr.py FROZEN_v{1,2} <code> HHMI_BASE M2377v{1,2} methods/base_frozen_v{1,2}.txt`
   (same builder as the server arm): topology guard per model (all ten used the relaxed file; each held model matches
   `strategy_armarr/FROZEN_v{1,2}/openmm/rank_0N_raw.openmm.pdb`), pLDDT B-factors and atoms missing after relax from
   the raw, chains `A`, `B`, `0`. Output `submissions/v{1,2}/M2377v{1,2}_DASLAB_HHMI_BASE.pdb`; its atom and TER lines
   equal `submission/M2377v{1,2}TS488_1..5` line for line (checked). Not copied: multi-model, registration code in the
   header. In the copied script the code and the template path are placeholders.
7. **QC.** `casp_format_check.py` passed. One advisory was accepted: a clash under 1.5 A in v1 model 4 from the
   restored 5' phosphate.
