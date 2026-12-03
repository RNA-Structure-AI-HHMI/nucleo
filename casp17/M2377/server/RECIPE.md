# M2377 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

Ten models, five per conformer, picked from predictions already made for M1377 (same protein and RNA). No new
inference was run for M2377. The pool was split by the RNA scaffold's global fold (native triangle vs deviated),
v1 took the top five native models and v2 the top five deviated ones, ranked by the M1377 campaign's affinity
score (E_biv) for the aptamer-heparin-binding-domain interface. Then OpenMM and formatting. Built 2026-06-26..27 in
`projects/CAMPAIGN/`, uploaded 2026-06-27 (server deadline). CASP holds it for M2377v1 and
M2377v2, and holds chain `0` (the RNA) of each model as R2377v1 / R2377v2. CASP also holds the same ten models as
TS820 (DASLAB_AI_HHMI), re-partitioned between v1 and v2 with coordinates unchanged; see "Also held as TS820" below.

Record corrections, from the audit (the download wins):
- The METHOD text says every model has the heparin-binding domain (HBD) guided by a 1VGH token template. Four of the
  ten are mode-a predictions with no 1VGH template: v1 model 5 and v2 models 3-5.
- The campaign README says the server build is documented in `target.md`. That file holds only the CASP target page.
  The build is reconstructed here from the scripts, the path lists in `results/` and a coordinate match of every
  held model.
- The same coordinates were uploaded as DASLAB_AI_HHMI on 2026-06-27. That TS820 upload was replaced on 2026-07-08 by
  the expert recut ("Also held as TS820" below).
- The recut PROVENANCE says no R counterpart exists. R2377v1 and R2377v2 do exist; CASP made them from these uploads.

## Code

- PARTIAL: no git state was stamped at any step. Inference reused the M1377 pools:
  - pool part 1 (150 predictions, 2026-06-12): branch `dev`, HEAD `dev:05`, with an uncommitted
    diff in `fleet_predict.py`, `nucleo/data/dataset_rna.py`, `nucleo/data/infer_data_pipeline_rna.py` (listed,
    not saved, in the M1377 campaign's `submissions/casp_upload/GITSTATE_ahs.txt`, captured 2026-06-15);
  - pool part 2 (160 predictions, 2026-06-18): HEAD `dev:06`, uncommitted change to `runner/train_rna.py` only
    (training code, not on the inference path).
- The M2377 selection and build (2026-06-26..27, CPU only) ran from project scripts plus `runner/postprocess.py` for
  OpenMM. PARTIAL: HEAD was most likely `dev:20` (the git state saved on 2026-06-26 for a probe that was not
  shipped; no commit was made on 2026-06-27). The M2377 scripts were committed on 2026-07-16 in `dev:21`.
- Environments: `nucleo` (inference, scoring, gemmi, USalign; site modules `cuda/12.8 gcc/12.3`, `A100`, bf16),
  `nucleo_openmm` (relax; OpenMM 8.5.1).
- Checkpoint for all ten models: `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`
  (the inference-time-trained base checkpoint, trained on atom templates, token templates and contacts). It is
  beyond the fleet and is released as the atom template and contacts specialist.
- The checkpoint id was passed as `--model_name`, so every prediction ran 4 recycles, not 10 (the summary JSONs
  record `num_recycles` 4). `--inference_dropout False` throughout.

## Steps

1. **Inputs** (`inputs/`, see `inputs/README.md`). `scripts/build_cond_diagnostics.py` cut the two protein templates
   from PDB 2VPF (receptor-binding domain dimer, atom template) and 1VGH (HBD, CA renamed C1', token template) and
   wrote the mode-a and mode-b JSONs. Mode a: RBD atom template + contacts U67-A:Cys137 and U204-B:Cys137 (the
   pegaptanib U14 photo-crosslink), HBD free. Mode b: mode a + the 1VGH token template on both protomers. PARTIAL:
   the `_msa` JSONs were made in the agent session; they differ only by `unpairedMsaPath` (rMSA of the RNA, about 40
   shallow hits). `scripts/build_posehedge_inputs.py` cloned mode b and changed only the contacts: `contact_free`
   (none) and `shifted_reg` (nt 69/206 to Cys137); two other variants were made but supplied no model here.
2. **Pool part 1.** `scripts/submit_ahs_prod.sh` -> `scripts/single_ahs_prod.sh` (LSF 151146377-380):
   `runner/predict_rna.py`, mode a with 10 seeds (101-1010) and mode b with 5 seeds (101-505), MSA off and on,
   `N_sample` 5, `--data.template.enable_atom_template True --max_atom_templates 3
   --data.template.atom_template_inject_mode both --data.template.enable_contact True`, `enable_3D` True for mode b
   only, 2D / 1D off, `--postprocess.recipe none`. `submit_ahs_prod.sh` was reconstructed from the job logs after
   the runs.
3. **Pool part 2** (the M1377 campaign's `strategy_posehedge/` pool, made for M1377 and reused here; the source of
   v2 models 1-2). `scripts/posehedge_submit.sh` -> `scripts/run_predict.sh` (LSF 151398584-587): mode-b templates
   with the changed contacts, seeds 6001-6008, `N_sample` 5, MSA off, same flags.
4. **Scoring.** `scripts/score_posehedge.py` scored all 310 predictions into `master_scores.tsv`: breaks, C2 symmetry
   (`scripts/select_ahs.py` geometry), gPDE, pLDDT and E_biv (`scripts/affinity_score.py`: salt bridges from RNA
   phosphate oxygens to the HBD basic patch R123/R124/K125/H126/K140/R145/R149/R156 of both protomers, plus burial
   and bivalency).
5. **Conformer split.** `scripts/cluster_armarrangement.py` kept predictions with 0 breaks, dock symmetry <= 15 A,
   A->B angle 165-195 degrees and E_biv >= 5 (106 of 310) and scored the RNA chain against PDB 8BTZ (the bare
   paranemic-crossover triangle) with `scripts/lddt_vs_8btz.py`: native if TM >= 0.60 (20), deviated if TM <= 0.45
   (80), 6 in between. Output `results/pool_tm8btz.tsv`.
   - This axis replaced a first plan, a "crossed" register (each aptamer on the opposite protomer). It was dropped
     before upload: CASP scores a symmetric dimer under the best protein-chain permutation, so crossed and uncrossed
     score the same (cross-register RNA TM 0.81, about the within-register value). The crossed probe pool
     (`fleet_outputs/`, `strategy_crossed/`) supplied no held model.
6. **Selection.** Per cluster, take models in falling E_biv (the pool value), skipping any that thread a protein
   chain through a closed RNA ring or link the two aptamer arms (`scripts/screen_pool.py`, `scripts/threadlib.py`,
   from the M1377 campaign), or sit within about 12 A arm RMSD of an earlier pick. v1 = the first five native, v2 =
   the first five deviated; bundle order = E_biv order. The ten raw paths are in `results/AIHHMI_v{1,2}_paths.json`.
   - PARTIAL: this step ran in the agent session, with the selection logic of the M1377 campaign; no script applies
     it, and no table records why each model was skipped. Rechecked here: native cond_b_msa s505/4, cond_a_msa
     s101/1 and cond_b_msa s101/1 thread. Four threading-free natives with higher E_biv than v1 model 4 (cond_b_msa
     s202/0 and s404/3, cond_a_msa s303/3 and s202/2) were skipped too, presumably by the arm-link or diversity
     screen. The record says 8 of the 20 natives thread.
7. **Relax.** `scripts/run_openmm_variant.py` on `strategy_armarr/AIHHMI_v{1,2}/staging/rank_0N_raw.pdb` (copies of
   the raw predictions, checked by coordinates): amber14-all unrestrained minimisation of the full protein + RNA system.
   PARTIAL: the command line is not logged; the output names and the script defaults point to
   `--variant openmm_only` with 100 iterations (`model_family` v1).
8. **Formatting.** `scripts/build_casp_armarr.py AIHHMI_v{1,2} <code> AI_HHMI_SRV M2377v{1,2} <method file>`:
   - per model, a topology guard: use the relaxed file only if it is still threading-free and arm-unlinked, else the
     raw. All ten used the relaxed file (each held model matches its `openmm/rank_0N_raw.openmm.pdb`);
   - coordinates from the relaxed file, pLDDT B-factors and any atom missing after relax (5' P/OP1/OP2/OP3, OXT)
     from the raw prediction; atom order and residue names from the official CASP template; chains `A`, `B`
     (VEGF) and `0` (RNA);
   - output `submissions/v{1,2}/M2377v{1,2}_DASLAB_AI_HHMI_SRV.pdb`. Its atom and TER lines equal
     `submission/M2377v{1,2}TS859_1..5` line for line (checked). Not copied here: multi-model, with the
     registration code in its header.
   - In the copied script the registration code and the template path (a local paste cache no longer on disk) are
     replaced by placeholders.
9. **QC before upload.** `casp_format_check.py` passed, 0/5 threaded per bundle, and Phenix clashscore 0.4-3.8 on
   the shipped coordinates (`review_package/metrics.tsv`). A five-part review workflow
   (`scripts/presubmission_qc.workflow.js` in the campaign, not copied) found no blocking issue.

Provenance of models.tsv values: `plddt_raw` / `gpde_raw` from each prediction's summary JSON; `E_biv_raw` and
`tm_8BTZ` from `results/pool_tm8btz.tsv`; `E_biv_shipped` and `clashscore_shipped` from `review_package/metrics.tsv`.

## Also held as TS820: the 2026-07-08 recut

CASP holds TS820 (DASLAB_AI_HHMI) for M2377v1 and M2377v2, and chain `0` of each model as R2377v1 / R2377v2. It is a
re-partition of the ten TS859 models above, made at the human deadline (2026-07-08) after expert review. No model was
re-predicted, re-relaxed or edited: each MODEL block of the 2026-06-27 upload was copied verbatim, and the ten were
split again so that each bundle covers both RNA folds and both HBD spacings. The held TS820 files have the same ATOM
records as the TS859 files below (checked); only the TARGET / MODEL header lines differ. They are not duplicated in
this record, so there is no `expert/` folder; `models.tsv` gives each model's TS820 name (`also_held_as`).

| TS820 | TS859 source | | TS820 | TS859 source |
|---|---|---|---|---|
| M2377v1TS820_1 | M2377v1TS859_1 (native) | | M2377v2TS820_1 | M2377v1TS859_4 (native) |
| M2377v1TS820_2 | M2377v1TS859_3 (native) | | M2377v2TS820_2 | M2377v1TS859_2 (native) |
| M2377v1TS820_3 | M2377v2TS859_1 (deviated) | | M2377v2TS820_3 | M2377v2TS859_2 (deviated) |
| M2377v1TS820_4 | M2377v2TS859_5 (deviated) | | M2377v2TS820_4 | M2377v2TS859_3 (deviated) |
| M2377v1TS820_5 | M2377v1TS859_5 (native) | | M2377v2TS820_5 | M2377v2TS859_4 (deviated) |

R2377v{1,2}TS820_k follow the same mapping (chain `0` of the M2377 model). The two most confident natives (TS859
v1-1 and v1-4) anchor one bundle each.

Record corrections (the download wins):
- The recut METHOD says the models in each bundle were "ranked by an affinity-aware basic-patch interface score"
  and that the HBD used a 1VGH template. The order is the fixed list in `scripts/build_recut.py`, described there as
  "by confidence"; v1 follows gPDE, v2 models 4 and 5 do not (gPDE 1.252, 1.231). Four TS820 models (v1 models 4-5,
  v2 models 4-5) are mode-a predictions without the 1VGH template.
- The recut PROVENANCE says M2377 has no R counterpart. CASP made R2377v1 / R2377v2 from chain `0` of these uploads.
- The 2026-06-27 TS820 upload (same coordinates and split as TS859) is not held; this recut replaced it.

Steps (2026-07-07..08, CPU only, project scripts; PARTIAL: no git state saved; committed on 2026-07-16 in
`dev:21`; environment `nucleo` with numpy, gemmi, USalign):
1. **Expert review.** The reviewer questioned the split (see `../README.md`). We re-read the CASP16 two-state scoring
   (Dube et al. 2025, PMC12901538, Methods): the set holding the single best of the four set-vs-reference maxima is
   assigned to that reference, the other set to the other reference, and the score is the sum of the two best-of-5
   values. There is no distinctness penalty.
2. **Pool analysis.** Campaign scripts not copied (analysis only): `pool_folddiv.py` (exactly two global folds in the
   106-model engaged pool, native n=20 and deviated n=85, inter-fold RNA TM 0.35), `abd_axis.py` (the aptamer-arm
   pose after protein superposition is a second, largely independent axis, about 20 A RMSD within a fold),
   `state_menu.py` (39 of 106 models have a compact HBD-HBD spacing under 4 nm), `current10_analyze.py` (the uploaded
   v1 was native + extended, v2 deviated + compact: the two axes were confounded).
3. **Partition choice.** `scripts/score_sim.py` simulated the scoring over every pair of pool models taken as the two
   unknown references (5565 pairs), with RNA-chain TM as the metric, alone and weighted by an interface-quality term.
   Over all 126 ways to split the ten models 5/5, the uploaded split ranked last (mean S* 1.392 / 1.326); the chosen
   split tied for best (1.660 / 1.569). A variant with one duplicated anchor and one model dropped did no better, so
   all ten distinct models were kept.
4. **Build.** `scripts/build_recut.py` copies each MODEL block verbatim from the 2026-06-27 AI_HHMI files
   (`submissions/v{1,2}/M2377v{1,2}_DASLAB_AI_HHMI.pdb`, coordinates equal to TS859) and writes
   `recut_diversecover/submissions/v{1,2}/M2377v{1,2}_DASLAB_AI_HHMI.pdb`, whose atom and TER lines equal the held
   TS820 files line for line (checked). Not copied: multi-model, registration code in the header. In the copied
   script the code is a placeholder.
5. **QC.** `casp_format_check.py` passed for both files; every block is identical to its source (0.0000 A, B-factors
   unchanged); all ten models distinct.
