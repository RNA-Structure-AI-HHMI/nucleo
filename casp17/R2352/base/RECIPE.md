# R2352 base arm (TS488, DASLAB_HHMI_BASE): recipe

CASP holds models 1-5 (`submission/R2352TS488_1..5`). Each one has the same atoms, coordinates and B-factors as
MODEL k of our local bundle `submissions/casp_upload/R2352_DASLAB_HHMI_BASE.pdb` and as the file named for rank k
in `clash/shipped_paths.tsv` (checked again for this record). The local bundle is not copied: it is one
multi-model file, not byte-identical to the per-model files CASP holds, and its header carries our registration
line.

## Code

- Commit `dev:33` ("Add R2350/R2351/R2352 Tetrahymena ribozyme mutant prediction campaigns", 2026-05-27 17:47),
  branch `dev`. Tag `casp17-r2352-final` points at the next commit, `dev:34`, which
  only wrote the hash into the note files.
- PARTIAL: the runs (2026-05-27 15:38-16:20) used the working tree just before that commit. The inference code
  state at run time is not recorded separately.
- Env `nucleo` (CUDA 12.8, GCC 12.3) for template search, inference and OpenMM; Phenix 2.0-5936 for
  clashscore.

## Checkpoints

The calibrated fleet `release_data/checkpoints/calibrated_20260424/`: `A1_complex_no_tpl.pt`,
`A2_complex_tpl.pt`, `A3_rnaonly_no_tpl.pt`, `A3_rnaonly_no_tpl_wildcard.pt`, `A4_rnaonly_tpl.pt`.
Fleet spec `fleet_specs/calibrated_20260424.yaml` (copy in `inputs/fleet_spec/calibrated_20260424.yaml`;
`use_msa: true` on all five). No other checkpoint was used.

## Steps, in order

1. Template search. `scripts/single_predict_johntbm.sh` (job 150010014, CPU) ran the JohnTBM runner (not released) `runner/predict_rna_johntbm.py
   --n_templates 5 --temporal_cutoff 2026-05-27 --arena_mode 5 --n_workers 8`. Output
   `inputs/concat_jtbm_submission.csv` (5 templates, all 389 residues covered; `inputs/johntbm_manifest.json`).
   The first 4 slots (6WLS, 7YG9_N, 7YCI, 7XD7, all public PDB entries) were staged as `inputs/A.templates.csv`
   (checked: the same rows and values as slots 1-4 of the 5-slot file). PARTIAL: the command that cut the CSV
   to 4 slots is not recorded.
2. MSA. `inputs/R2352_A.a3m`: 4,508 sequences, byte-identical to the rMSA file `R2352.MSA.fasta` taken from the
   AWS CASP-pipeline cache (query first, 389 columns). An independent rMSA run on our cluster (job
   150010015) gave the same depth and was used only as a cross-check. `target.md` in the campaign says the
   cluster run was used; the file comparison says the AWS copy was.
3. Inference. `scripts/single_fleet_base.sh` (job 150010028, H200):
   `fleet_predict.py --input_json bare_input.json --fleet_spec calibrated_20260424.yaml --n_sample 5
   --seeds 101,202,303 --top_n 5 --rank_by plddt --max_per_ckpt 1 --timeout_per_ckpt_seconds 21600
   --postprocess none`, with `INPUT_MSA_DIR` and `INPUT_TEMPLATES_DIR` set to the folder holding `A.a3m` and
   `A.templates.csv`. Input: RNA only (`inputs/bare_input.json`). The per-checkpoint JSONs fleet_predict wrote are
   in `inputs/fleet_variant_json/base/` (paths cut to file names): all five get the MSA; A2 and A4 also get the
   4-slot template CSV (`template_max_slots 4`).
   predict_rna flags set by fleet_predict at `dev:33`: `--sample_diffusion.N_sample 5` (N_step 200 default),
   `--inference_dropout True`, `--use_msa True`, `--data.template.enable_3D` per checkpoint, contact / 2D / 1D /
   atom template off, `--load_strict False`, `--ranking.top_n 0`, `--postprocess.recipe none`.
   - `--inference_dropout True` was a no-op at the time (no dropout applied). A re-run drops the flag; it has been
     refused since 2026-10-24.
   - The checkpoint id was passed as `--model_name`, so these runs used 4 recycles (the default then), not 10.
     A re-run that should match passes `--model.N_cycle 4`.
4. Selection. 75 predictions (5 checkpoints x 3 seeds x 5 samples). fleet_predict pooled them and took the top 5
   by pLDDT, at most one per checkpoint (manifest `fleet_top_5_by_plddt/manifest.tsv`). The manifest order is
   the model order.
5. Staging. The five top-5 PDBs were copied to `openmm/base/rna_only_inputs/rank_0k_pdb.pdb` (byte-identical to
   the manifest picks, checked). PARTIAL: the copy command is not recorded.
6. Relax. `scripts/run_openmm_submission.sh` (job 150010129): `scripts/run_openmm_variant.py --variant
   openmm_only --model-family v1` (OpenMM amber14-all, unrestrained, max_iter 100). All five finished.
7. Restore. The 5'-phosphate and pLDDT B-factors were put back with `scripts/restore_pdb_atoms_and_bfactors.py`
   into `openmm/base_full/`. PARTIAL: the restore command is not recorded; the outputs match TS488 1, 3, 4, 5
   exactly.
8. Arbitration. `scripts/run_clash_arbitrate.sh` (job 150010188) ran `scripts/clash_arbitrate.py`: Phenix
   clashscore of the raw and the relaxed copy of each rank, ship the lower one (`clash/phenix_arbitration.tsv`).
   - Ranks 1, 3, 5: relaxed (clashscore 18.9 / 8.0 / 22.7 raw -> 0.00-0.08).
   - Rank 2: relaxation raised the clashscore (21.03 -> 22.23), so the raw model shipped.
   - Rank 4: a tie (19.03 both), so the "relaxed" file shipped. Its coordinates equal the raw prediction (one
     coordinate differs only as -0.000 vs 0.000), so TS488_4 is unrelaxed in practice and keeps clashscore 19.0.
9. Formatting. `scripts/build_casp_submission.py --target R2352 --inputs <the five shipped files> --method-file
   submissions/method.txt.base` wrote the 5-model bundle (PFRMAT TS, chain `0`, 8,327 atoms per model including
   the 5'-OP3, pLDDT in B-factor). The registration argument is left out here. PARTIAL: the exact build command
   line is not recorded.

## Notes

- `lsf/run_openmm_BASE.sh`, `lsf/run_phenix_*.sh`, `lsf/single_predict_kamitbm.sh` and most of `scripts/` in the
  campaign did not produce these models and are not copied.
- The METHOD text says "Ranks 1,3,4,5 ship the OpenMM-relaxed pick". Rank 4's relaxed file has the raw
  coordinates (step 8).
- The METHOD text says "rMSA + JohnTBM 3D templates"; only A2 (rank 3) and A4 (rank 4) used the templates. The
  top model (A1) is template-free.
