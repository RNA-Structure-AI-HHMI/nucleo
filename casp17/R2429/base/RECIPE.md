# R2429 base arm (TS488, DASLAB_HHMI_BASE): recipe

Submitted 2026-07-21 (server deadline 2026-07-22). The METHOD text was corrected and the file uploaded again on
2026-07-22 with the same coordinates. CASP holds models 1-5; all five match our local bundle atom for atom.

## Commit and environment

- Predictions: commit `dev:57`, branch `dev`, clean working tree
  (per-pool gitstate written at launch). Env `nucleo`, site modules `cuda/12.8 gcc/12.3`, GPU `A100`.
- Selection, relax and formatting ran from the campaign's own scripts (untracked at the time, committed unchanged
  in `dev:17` on 2026-07-23). They are copied in `scripts/`.
- `fleet_predict.py` at that commit passes `--inference_dropout True` by default. That flag was a no-op before
  2026-10-16 (no dropout applied). A re-run must drop it (refused since 2026-10-24).
- The runs passed the checkpoint id as `--model_name`, so they used 4 recycles (the default then), not 10.

## Checkpoints

`release_data/checkpoints/calibrated_20260424_re0512/`: `A2_complex_tpl.pt` (models 1-3) and
`A1_complex_no_tpl.pt` (models 4-5). The other cells of the fleet (A3_rnaonly_no_tpl, A3_rnaonly_no_tpl_wildcard,
A4_rnaonly_tpl) ran but were not picked. BASE used this fleet only (no strict_diverse members).

## Inputs

- `inputs/bare_input.json`: one RNA chain, 345 nt, no ligand.
- `inputs/msa/A.a3m`: rMSA on the construct as given, depth 4962.
- `inputs/templates/t0_A.templates.csv`: C1' token template from 9KGG, blocks `22:188 -> 9KGG 101` and
  `230:322 -> 9KGG 3` (260 rows), built by `scripts/build_9kgh_template.py` (BLOCKS as committed).
- Fleet specs `inputs/fleet_specs/fleet_specs_msaon.yaml` and `fleet_specs_msaon_tplonly.yaml`.

## Steps

1. Pools, each `scripts/prod.sh <arm> <seeds> <spec> 15 <tag>`, i.e. `fleet_predict.py --n_sample 15 --top_n 5
   --max_per_ckpt 1 --rank_by plddt --postprocess none` with `INPUT_MSA_DIR` / `INPUT_TEMPLATES_DIR` set to the arm:
   - `R2429_9kgg_msa_msaon`: spec `fleet_specs_msaon.yaml` (all 5 re0512 cells, MSA on), seeds 101,202,303,
     15 samples each (225 predictions).
   - `R2429_9kgg_msa_expand`: spec `fleet_specs_msaon_tplonly.yaml` (A2 and A4 only, MSA on), seeds 404,505,606,
     15 samples (90 predictions).
   - MSA-off pools (9KGG, 9KGH, 9KGH + family templates) were also run; they set the cell eligibility below but
     no BASE model comes from them.
2. Cell eligibility (`research/eligible_cells.json` in the campaign): a cell is eligible if its median C1' core
   RMSD to 9KGG over the 260 templated residues is below 5 A. This admits A1 and A3_wildcard with MSA on (3.65 and
   3.76 A) and the template cells, and rejects the MSA-off template-free cells (31-40 A) and A3_rnaonly_no_tpl MSA
   on (16.9 A). This cell gate came from the server workflow; BASE took it through the joint run.
   PARTIAL: the script that wrote `eligible_cells.json` is not recorded.
3. Selection, `scripts/select_base.py --pools <pool dirs>`: eligible re0512 cells only, drop `has_clash`, sort by
   pLDDT, at most 3 models per checkpoint (msaon and msaoff of one checkpoint share the cap), top 5. Writes the raw
   picks and RNA-only copies. PARTIAL: the exact `--pools` list is not logged; the picks come from the `msaon` and
   `expand` pools.
4. Relax, `scripts/run_openmm_variant.py --variant openmm_only --input-dir picks/base/rna_only_inputs
   --out-dir picks/base/openmm` (OpenMM amber14, unrestrained, through `runner/postprocess._run_openmm`).
   PARTIAL: `--openmm-iter` is not recorded; the default for this model family is 100.
5. Finalise, `scripts/finalize_bundle.py --raw picks/base/rna_only_inputs --relaxed picks/base/openmm
   --out picks/base_final`: pLDDT restored to the B-factor column and the 5'-phosphate (P, OP1, OP2) rebuilt on
   the relaxed sugar with the repo script `scripts/rebuild_5p_phosphate.py`. No OP3.
6. QC on the final files: OST stereochemistry `scripts/qc_bundle.py` (env `nucleo_ost`) 0 bad bonds / 0 bad angles
   / 0 clashes on all five; `scripts/phenix_clashscore.sh` 0.00-0.36.
7. Format, `scripts/build_casp_submission.py --target R2429 --chain-map A:0 --author <AUTHOR_CODE>
   --method-file method_base.txt`, chain `0`, 5 models; checked with the repo `scripts/casp_format_check.py`
   against a sequence-derived skeleton (the official template was not available; CASP accepted the file).
   The METHOD text as uploaded on 2026-07-22 is `scripts/method_base.txt`.

## Notes

- The METHOD text says 9KGG lacks P1. That was later shown wrong: 9KGG has a resolved P1-like hairpin at its
  5' end (called P1ext). The coordinates are not affected.
- The template row for construct 230 (mapped to 9KGG 3) was later found off by one: the models put 229 there.
  See the expert arm for the corrected maps.
- `select_base.py`'s docstring is out of date: it says template-free cells are excluded and that the bundle came
  from relaxing the top 14 and keeping the top 5 that passed QC. The code admits the eligible MSA-on A1 cells,
  and the record (5 picks, 5 relaxed outputs) matches steps 3-5 above.
- `build_casp_submission.py` is copied as it was except that a registration code in its usage example was
  replaced by `<AUTHOR_CODE>`.
