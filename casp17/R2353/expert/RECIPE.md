# R2353 expert arm (TS820, DASLAB_AI_HHMI): recipe

Built by hand between 2026-06-08 and 2026-06-09, with an expert reviewer. All five models are Nucleo predictions;
four come from checkpoints outside the fleet (inference-time-trained, ITT), which are not released.

CASP holds models 1-5 (`submission/R2353TS820_1..5`). Their ATOM records are identical to MODEL 1-5 of our local
bundle `submission_with_altreg/R2353_DASLAB_with_altreg.pdb` (2026-06-09) and to the shipped files in
`models.tsv` (checked again for this record). The local bundle is not copied: it is not byte-identical to the
per-model files CASP holds, and its header carries our registration line.

The conservative bundle built the same day, `submission_safe/R2353_DASLAB_safe.pdb`, is not held; it shares
models 1, 2 and 5 with the held bundle. The first-day TS820 copy of the server bundle and the bundles of the
earlier expert campaign (2026-06-02 and 06-05) are not held either.

| model | what it is | TL/TR register RMSD to 3MXH | kissing loop | TM to 7EZ0 |
|---|---|---|---|---|
| 1 | ITT on the fleet checkpoint A1, the closest to the Vc2 crystal receptor | 0.50 A | 4/5 | 0.942 |
| 2 | plain fleet model (A3), the most displaced 5' end | 0.77 A | 4/5 | 0.926 |
| 3 | forced alternative register: the wild-type 11-nt receptor (11ntR) geometry | 2.19 A | 4/5 | 0.951 |
| 4 | forced alternative register: IC3-like, a subtler shift | 1.19 A | 4/5 | 0.945 |
| 5 | ITT on the atom-template checkpoint, high confidence | 0.66 A | 4/5 | 0.950 |

(Values as recorded in `submission_with_altreg/PROVENANCE.md`; not recomputed here.)

## Code

- No single commit produced this arm. The bundle and its scripts were committed afterwards in `dev:37`
  (2026-06-11, branch `dev`; docs in `dev:45`).
- ITT, forcing and the permutation sweep ran 2026-06-08 / 06-09 at HEAD `dev:41` (the sweep's GITSTATE line).
  `dev:41..dev:37` changes nothing outside `projects/` and docs. PARTIAL: uncommitted changes at run time are not
  recorded.
- The diverse native pool (model 2) ran 2026-06-04 at `dev:40` (its GITSTATE line).
- Envs: `nucleo` for inference and ITT; OpenMM through the `nucleo_openmm` worker env.

## Checkpoints

- Fleet: `release_data/checkpoints/calibrated_20260424/A1_complex_no_tpl.pt` (ITT start for model 1) and
  `A3_rnaonly_no_tpl.pt` (model 2, used directly).
- Atom-template / contact checkpoint (beyond the fleet; released as the atom template and contacts specialist):
  `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`.
  ITT start for models 3, 4 and 5; no atom-template input was used in any held model.
- ITT checkpoints (target-specific; not released; 4.2 GB each):
  `itt_A_fleet_lr3e-4_20260608_143118/checkpoints/9.pt` (model 1),
  `itt_B_atomckpt_lr3e-4_20260608_143119/checkpoints/19.pt` (model 5),
  `itt_11ntR_Batom_s40_20260609_170147/checkpoints/39.pt` (model 3),
  `itt_IC3_Batom_s40_20260609_170452/checkpoints/39.pt` (model 4).

## Steps, in order

### A. Diverse native pool (model 2)

1. `scripts/fleet/single_diverse.sh` -> `scripts/fleet/single_fleet_expert.sh` (job 150479852, `H200`,
   2026-06-04), in the earlier expert campaign folder: `fleet_predict.py --fleet_spec f0424_msaon_notpl.yaml
   --n_sample 8 --seeds 404,505,606 --top_n 8 --max_per_ckpt 8 --rank_by plddt --postprocess none`. The spec
   (`inputs/fleet_spec/f0424_msaon_notpl.yaml`) runs the 5 calibrated checkpoints with the MSA on
   (`inputs/R2353_A.a3m`, the same file) and templates off for all. 120 predictions. The A3 input is
   `inputs/fleet_variant_json/expert/diverse_msaon_A3_rnaonly_no_tpl.json`.
   - `--inference_dropout True` was passed by default (logged). It was a no-op before 2026-10-16; a re-run must
     drop it. The checkpoint id as `--model_name` gave 4 recycles.
   - PARTIAL: the bsub line that submitted the job is not saved.

### B. Reference and ITT supervision (models 1 and 5)

2. Reference: the crystal structure 3MXH (Vibrio cholerae c-di-GMP riboswitch Vc2, RNA chain R), which carries
   the Vc2 GAAA tetraloop / receptor natively. `scripts/itt/crop_motif_cif.py` cropped it to
   `inputs/expert/itt/3MXH_motif.cif`.
3. `scripts/itt/build_corrected_motif.py` wrote `inputs/expert/itt/seq.csv` and `coords_motif_3MXH.csv`: 16
   residues, all heavy atoms, map checked by base identity (16/16): loop 134-137 -> 32-35, receptor strand 1
   206-212 -> 58-64, strand 2 232-236 -> 76-80. `scripts/itt/make_infer_jsons.py` wrote
   `inputs/expert/itt/infer.json` (sequence only).
4. Training: `scripts/itt/submit_itt.sh` -> `scripts/itt/train_itt.sh`, six jobs (150885640-150885645,
   `A100` via a `QUEUE` override, 2026-06-08): candidates A (start A1), B (start p@0.95, no atom input) and C
   (start p@0.95, motif fed as atom template), each at lr 3e-4 and 1e-4. `runner/train_rna.py --model_name
   protenix_base_default_v1.0.0 --load_params_only true --lr_scheduler constant --warmup_steps 1 --max_steps 20
   --checkpoint_interval 5 --loss.weight.alpha_diffusion 4.0` (smooth lDDT, distogram, confidence weights 0),
   train set `itt_motif` only, crop 1024, EMA off, MSA / token template / chemical mapping off.
   Checkpoints at steps 4, 9, 14, 19. Held: A lr 3e-4 step 9 (model 1), B lr 3e-4 step 19 (model 5).
5. Inference: `scripts/itt/submit_infer.sh` -> `scripts/itt/infer_itt.sh`: steps 9, 14, 19; `--seeds 101,202
   --sample_diffusion.N_sample 3 --inference_dropout False --use_msa False`, all templates off, input
   `infer.json`. 144 predictions. The step number as `--model_name` gave 4 recycles.

### C. Scoring, review set and relax (models 1, 2, 5)

6. `scripts/selection/score_pool.py` (with `screen_register.py`) scored 456 predictions (144 ITT, 192 from an
   8-cell atom-template permutation sweep, 120 native) against 3MXH: TL/TR docking-register RMSD after receptor
   superposition, receptor RMSD, recall of the 8 DSSR receptor pairs. The metric was checked first: 3MXH against
   itself reads 0, a one-base-pair shift reads about 6 A. Every prediction was below 1.4 A.
7. `scripts/selection/make_candidate_table.py` and `select_candidates.py` chose 10 diverse candidates
   (3 ITT, 4 native, 3 permutation; `picks.tsv`). They were relaxed (OpenMM openmm_only, v1, 100 iterations) and
   restored into `review/restored/`; `build_review_metrics.py` wrote `review/REVIEW_METRICS.tsv`. PARTIAL: the
   staging, relax and restore commands are not saved; the copies of `run_openmm_variant.py` and
   `restore_pdb_atoms_and_bfactors.py` in `scripts/relax_and_build/` are the base campaign's, assumed (not shown)
   to be the ones used.
8. The 10 candidates and three MassiveFold (AlphaFold3) picks went to the expert. Models 1 (ITT_1), 2 (NATIVE_3)
   and 5 (ITT_3) come from this set. No MassiveFold model was kept.

### D. Forced alternative registers (models 3 and 4)

9. `scripts/forcing/build_registers.py` superposed two other receptors, backbone only, onto the receptor frame of
   model 1: the wild-type 11ntR from 9CBU (map: loop 134-137 -> 150-153, strands 206-211 -> 222-227 and 233-236 ->
   247, 248, 250, 251; 212 and 232 have no counterpart) and the IC3 receptor from 9K9G (1:1 map). The supervision files are
   `inputs/expert/forcing/{11ntR,IC3}_{seq,coords_motif}.csv`. PARTIAL: the step that turned the template PDBs
   into these CSVs is not saved.
10. Forcing ITT: `scripts/forcing/train_force.sh` (the same trainer with a `DATADIR` switch; its header comment
    still names the IC3 motif of a sibling target), `STEPS=40`, lr 3e-4, from A1 and from p@0.95 for each
    register (jobs 150933956 / 150933968 for the held p@0.95 runs, 2026-06-09). A first submission of each hit a CUDA
    OOM on an L4 GPU and was resubmitted to `A100`. PARTIAL: the submit lines are not saved.
11. Inference with `scripts/itt/infer_itt.sh`: steps 29 and 39, seeds 101,202,303, 4 samples, sequence only, no
    MSA, `--inference_dropout False`. PARTIAL: the environment it was given is read from the logs, not a script.
12. Selection, recorded in `alt_register_hedge_11ntR/LOG.md`: keep predictions at least 2 A in register from the
    Vc2 crystal that still form the kissing loop; relax (OpenMM, 100 iterations) and restore. Six 11ntR candidates
    passed and were within 0.2 A of each other; h0 (p@0.95 step 39, seed 303 sample 3) is model 3. IC3 forcing
    never reached 2 A (at most 1.30 A); ic0 (p@0.95 step 39, seed 101 sample 1) is model 4. PARTIAL: the
    selection, relax and restore commands are not saved.

### E. Composition and format

13. Choice between two bundles: `submission_safe` (5 models in the confident register, spread over the 5' end)
    and `submission_with_altreg` (3 confident + 2 forced registers). The user chose the second after the expert
    explained that scoring may treat the 5' domain and the receptor domain separately, so both can be hedged at
    once. Every model passed a global-fold gate: kissing loop 61-65 / 331-335 formed and TM-score to the apo
    wild-type ribozyme 7EZ0 checked. PARTIAL: the gate commands are not saved.
14. Format: `build_casp_submission.py` with `submission_with_altreg/method.txt`: chain `0`, 5 models, 8,432 atoms
    each, 5'-phosphate, pLDDT in the B-factor column. PARTIAL: the command line and the copy of the script used
    are not saved; the registration argument is left out here. No Phenix clashscore of the final five is
    recorded; the record says 0 breaks and 0 clashes.

## Corrections to the campaign records (the download wins)

- The server campaign's PROVENANCE says the expert group shipped the same five models as the server group,
  including the AlphaFold3 and Protenix models. CASP holds this bundle as TS820, which has no external model.
- The expert campaign's README and PROVENANCE call this bundle final but never say it was uploaded. CASP holds it.
