# M1377 expert arm (TS820, DASLAB_AI_HHMI): recipe

The held bundle is iteration 2 of the expert loop ("crosslink rebalance", built 2026-06-21) in
`projects/CAMPAIGN/`. It is a pose hedge: the protein domains stay pinned by templates,
the aptamer-HBD interface is sampled under four contact hypotheses, and the five models span those hypotheses.

Record corrections, from the audit:
- Several records (the automated campaign's SUBMIT / REPRODUCE, the expert README) say the automated steered bundle
  was the AI_HHMI submission. That 2026-06-13 upload was rejected for chain labels.
- The iteration-1 notes say iteration 1 is the accepted record. It was accepted on 2026-06-18, but CASP holds
  iteration 2 (models 1, 2, 4, 5 are the same; model 3 differs). No record documents the iteration-2 upload; the
  file (2026-06-21 18:34) equals the held TS820 models. The download wins.
- The iteration-1 `manifest.tsv` mislabels its model 3 and carries stale gPDE values. `models.tsv` here follows the
  selection record (`strategy_posehedge/results/final_picks.tsv`) and the iteration-2 manifest, and each source was
  checked against the held coordinates (C1' RMSD 0.19-0.40 A, the relax shift).

## Code

- Pose-hedge pool (2026-06-18): branch `dev`, HEAD `dev:06`, with an uncommitted change to
  `runner/train_rna.py` only (`strategy_posehedge/results/gitstate.txt`; training code, not on the inference path).
- The 150-prediction pool reused from the server arm ran at `dev:05` with an uncommitted diff (see
  `../server/RECIPE.md`).
- Iteration-2 build (2026-06-21, CPU only): the scripts were committed with the campaign in `dev:07` the same
  evening.
- Environments: `nucleo` (inference, scoring, gemmi, USalign), `nucleo_openmm` (relax, steer).
- Checkpoint: `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`
  for every model. Beyond the fleet; released as the atom template and contacts specialist.

## Steps

1. **Pool part 1 (150 predictions).** The server arm's pool, steps 1-2 of `../server/RECIPE.md`
   (`scripts/single_ahs_prod.sh` there; inputs `inputs/json/server_pool/`).
2. **Pool part 2 (160 predictions).** `scripts/build_posehedge_inputs.py` clones the mode-b input and changes only
   the contacts (RBD atom template and HBD token template stay pinned), writing `inputs/json/expert_pool/`:
   - `epitope_d`: aptamer loop nt 65/69 (202/206) to basic-patch R123/K125, U14 free;
   - `epitope_b`: the same plus a soft U67/U204-Cys137 contact (weight 0.3);
   - `shifted_reg`: the neighbour nt 69/206 to Cys137 instead of U67/U204;
   - `contact_free`: no contacts (diversity feeder).

   `scripts/posehedge_submit.sh` runs `scripts/run_predict.sh` per arm (LSF jobs 151398584-587, `A100`): seeds
   6001-6008, `N_sample` 5, MSA off, `enable_3D` True, atom template and contacts on, `--inference_dropout False`,
   `--postprocess.recipe none`. The checkpoint id was passed as `--model_name`, so 4 recycles, not 10.
3. **Topology screen.** `scripts/threadlib.py` (Gauss linking number between the protein backbone and every closed
   RNA base-pair ring, checked by surface piercing; self-test on Hopf link and unlink) via `scripts/screen_pool.py`
   and `scripts/screen_posehedge_threading.py`. A model fails if either protein chain threads an RNA ring.
4. **Scoring.** `scripts/score_posehedge.py` scores all 310 with one code path: geometry from `scripts/select_ahs.py`
   (breaks, C2, anchors), confidence (gPDE, pLDDT) and `scripts/affinity_score.py` (E_biv: salt bridges from RNA
   phosphate oxygens to the HBD basic patch R123/R124/K125/H126/K140/R145/R149/R156 of both protomers, plus burial
   and bivalency; checked on 1BFC FGF2-heparin and 1URN U1A-RNA). Output `strategy_posehedge/results/master_scores.tsv`.
5. **Hedged top 5.** `scripts/posehedge_rerank.py`: gates are threading-free, break-free and C2 only (no anchor
   gate; 231 of 310 pass). Pose families: A stack (crosslink cells, anchor under 5 A), B near (5-8 A), D epitope,
   C shifted register. Best of each family by gPDE - 0.1 E_biv, then backfill. `scripts/stage_posehedge.py` copies
   the raw picks to `strategy_posehedge/staging/`.
6. **Arm-catenane fix (iteration 1).** A visual check found the two aptamer arms of model 3 linked through each other.
   `scripts/repick_rank03.py` adds an arm-arm linking gate, and `scripts/repick_final.py` replaces models 3 and 5
   with the best arm-unlinked picks of the same family on unused seeds (`strategy_posehedge/results/final_picks.tsv`).
7. **Expert rebalance (iteration 2).** Model 3 (epitope_b s6006/0, 11.4 A arm RMSD from model 4) was replaced by
   cond_b_msa s101/0, a crosslink-region pose at least 18.6 A from every other model.
   - PARTIAL: the search that chose s101/0 is not saved as a script; the reasoning is in
     `iterations/iter02_crosslink_rebalance/review_package/README.md`.
8. **Relax.** `scripts/run_openmm_variant.py --variant openmm_only` on each raw pick (PARTIAL: the command line is
   not logged; the default is 100 iterations, the value used elsewhere in this campaign): `strategy_posehedge/openmm/` (models 2, 4), `openmm2/` (model 5), `iter02/openmm/` (model 3).
   Model 1 is steered instead: `scripts/restrained_stack_refine.py` -> `strategy_posehedge/steered/rank_01_steered.pdb`
   (U14-Cys137 about 3.3-3.6 A).
   - PARTIAL: the steer flags for model 1 are not recorded (the script defaults are k_stack 2000, d0 0.37,
     k_global 50, 500 iterations), nor whether it started from the raw or the relaxed model.
   - Each relaxed model was re-screened for threading and arm links after relax (the relax step can create them).
9. **Formatting.** `scripts/build_casp_iter02.py` writes the 5-model file: chains `A`, `B` (VEGF) and `0` (RNA),
   coordinates from the relaxed or steered file, B-factors (pLDDT) and the 5' OP3 from the raw prediction, OXT on
   each protein C-terminus, element column filled, full TER records.
   - Output `iterations/iter02_crosslink_rebalance/M1377_DASLAB_AI_HHMI_posehedge_iter02.pdb` (same file in
     `strategy_posehedge/iter02/`). It equals `submission/M1377TS820_1..5` atom line for atom line (checked; the
     audit agrees). Not copied: multi-model, with the registration code in its header.
   - In the copied script, the registration code and the path of the CASP template file (a local paste cache that
     no longer exists) are replaced by placeholders. The template was the official M1377 skeleton; only its atom
     order and residue names are read.
