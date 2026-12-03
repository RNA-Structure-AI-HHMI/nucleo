# A2445 BASE arm (DASLAB_HHMI_BASE, TS488): recipe

48 models + `confidence.txt`, uploaded to the CASP17 ensemble gateway on 2026-07-29 and reported accepted.

PARTIAL: CASP's prediction download does not contain A2445 (ensemble targets are not in it), so what CASP holds
was not audited. `submission/A2445TS488.no_author.tgz` is our uploaded bundle with the AUTHOR line removed from each
model; it is not byte-identical to the uploaded tarball (md5 `efc234f9e60d89309e8ac8e4bc28df94`). Coordinates are
unchanged: concatenated-ATOM md5 `5988731d4fe93512e12f88e4336e5fdd`, the same as the uploaded files and the record.
PARTIAL: "accepted" comes from the operator's report at upload time; no gateway receipt is on disk.

The policy is the frozen BASE policy (two-stage fleet pooling, each checkpoint ranked by its own metric, equal
share per checkpoint) carried over to an ensemble gateway. Deviation: it reused the server arm's 2-cell MSA-off
pool instead of running the 5-checkpoint MSA-on fleet, so it is not an independent read of the target.

## Code state

- Pool (step 1): commit `dev:01` (branch `dev`, committed 2026-07-22; no commit followed until
  the evening of 07-23, so HEAD was the same when the pool ran on 07-23 13:49). PARTIAL: the pool's own gitstate
  files were overwritten at 16:29 the same day by an aborted ablation job that wrote into the same folder; they
  show the same HEAD with uncommitted edits only to skill / CLAUDE.md files.
- Selection to format (steps 3-9): commit `dev:02` (same branch, 2026-07-29), with uncommitted edits. The
  relax gitstate lists 6 changed files, among them `runner/_postprocess_openmm_worker.py` (43 lines; the OpenMM
  worker used by every relax here). The record calls it a per-pair-restraint change on a path this arm does not
  use. PARTIAL: the diff itself was not saved, only `--stat`.
- `scripts/rebuild_5p_phosphate.py` (repo `scripts/`, copied here at `dev:03`): committed and unchanged at
  `dev:02`; this is the fixed version (it drops reference atoms that lie on the rotation axis).
- PARTIAL: the campaign scripts in `scripts/` are the last on-disk versions. Some were edited on 07-29 after their
  first run here: `select_base_ensemble.py` (20:12, after the relax jobs started at 20:06),
  `reinject_5p_phosphate.py` (21:05, after the main relax jobs and the k=100 rescue ran it),
  `arbitrate_base_relax.py` (21:08). The record says `selected.tsv` re-derives exactly with the current
  `select_base_ensemble.py`.

Environments: `nucleo` (fleet, selection, relax, format), `nucleo_ost` (OST), Phenix 2.0 (`phenix.clashscore`).

## Steps

1. **Inputs** (shared with the server arm). `inputs/bare_input.json` (RNA only, one chain, 456 nt) and
   `inputs/A.templates.csv`, a 2-slot C1' template built by `scripts/build_partitioned_template.py` from public
   9C6I (slot 1: A2445 1-275 and 381-450, 345 positions) and 9FN2 (slot 2: SAMURI 320-376 minus 370, 56 positions);
   the DIII connector 276-319, 370, the GGGG linker 377-380 and 451-456 are left blank (55 positions). Per-cell
   specs `inputs/fleet_specs/A2_complex_tpl_msaoff.yaml`, `A4_rnaonly_tpl_msaoff.yaml`, split from
   `inputs/fleet_specs/calibrated_20260424_re0512.yaml` by `scripts/split_fleet_spec.py` (it drops `rank_by:`).
2. **Pool** (shared; no new GPU work for this arm). `scripts/single_cell.sh` per cell, on `H100`, 1 GPU:
   ```bash
   bsub -q <H100 queue> -gpu "num=1" -n 8 -W 360 -J a2445_A2_complex_tpl_msaoff \
     -env "all, CELL=A2_complex_tpl_msaoff" scripts/single_cell.sh     # LSF 153160173
   bsub ... -env "all, CELL=A4_rnaonly_tpl_msaoff" scripts/single_cell.sh  # LSF 153160175
   ```
   This runs `fleet_predict.py --input_json bare_input.json --fleet_spec <cell>.yaml --n_sample 20 --seeds
   101,202,303 --top_n 5 --rank_by plddt --max_per_ckpt 1 --postprocess none`; every prediction is kept.
   - Checkpoints: `calibrated_20260424_re0512/A2_complex_tpl.pt` and `calibrated_20260424_re0512/A4_rnaonly_tpl.pt`,
     both `use_msa: false`, `use_template: true` (3D template only; contact, 1D, 2D, atom template off).
     `A4_rnaonly_tpl` runs RNA-only.
   - Seeds 101, 202, 303; 20 samples each; 200 diffusion steps; bf16. 2 x 60 = 120 predictions.
   - `fleet_predict.py` passed `--inference_dropout True` (its default then). It was a no-op before 2026-10-16;
     a re-run drops the flag (refused since 2026-10-24).
   - `--model_name` was a checkpoint id, so the runs used 4 recycles (the default before 2026-10-16), not 10.
3. **Ingest** (shared). `python3 scripts/ensemble_ingest.py` superposes each model's scaffold C1' onto the 9C6I
   template coordinates and records pLDDT / gPDE / pTM / ranking score / clash / breaks / scaffold RMSD per
   prediction (`pool/pool_ensemble.tsv`) plus the guest-frame (276-380) RMSD matrix. All 120 pass the scaffold
   gate (1.60-2.09 A); this arm does not use the gate or the guest matrix for selection.
4. **Selection.** `python3 scripts/select_base_ensemble.py` (defaults: `--n-models 50 --rank-by plddt`, parent spec
   `fleet_specs/calibrated_20260424_re0512.yaml`). Stage 1: top 25 per checkpoint by that checkpoint's own
   `rank_by` from the parent spec (A2_complex_tpl by pLDDT, A4_rnaonly_tpl by pTM). Stage 2: the 50 ordered by
   global pLDDT, which fixes the numbering. `confidence = pLDDT / 100`, 2 dp. No gate, no clustering.
   A first pass ranked both checkpoints by pLDDT in stage 1; it was discarded before relax.
5. **Relax, two settings.** `scripts/run_relax_base_v.sh` on the `local` queue, 8 cores:
   `ITER=2000 ENSDIR=ensemble_base` (LSF 153231008) and `ITER=100 ENSDIR=ensemble_base_i100` (LSF 153231009).
   Each runs `scripts/relax_ensemble.py` (CIF to RNA-only PDB, OpenMM amber14 unrestrained minimisation on CPU via
   `scripts/run_openmm_variant.py` and `runner/postprocess.py`, pLDDT written back to the B-factor column), then
   `scripts/reinject_5p_phosphate.py` (residue 1 P/OP1/OP2 rebuilt on the relaxed sugar with
   `scripts/rebuild_5p_phosphate.py`).
6. **Restrained rescue** for the 3 models that failed OST in both settings (selection ranks 5, 12, 34):
   `scripts/run_relax_rescue.sh` with `K=100 ITER=200` (LSF 153231049), then `scripts/run_rescue_finish.sh`
   (LSF 153231054: reinject 5'-P, and a k = 1000 / 10000 sweep for rank 5, whose k=100 run hit NaN).
7. **QC.** `scripts/run_qc_base_v.sh` per variant (LSF 153231010, 153231011): `phenix.clashscore` on relaxed and raw
   models (`scripts/qc_ensemble_phenix.sh`) and OST bad bonds / angles / clashes (`scripts/qc_ensemble_ost.py`).
   Rescue QC re-run with `scripts/run_qc_dir.sh` (LSF 153231057, 153231056). Drift vs the source prediction:
   `python3 scripts/measure_relax_drift.py --ens-dir <dir>` (C1' RMSD and guest shift; reference read from
   `selected.tsv`).
8. **Per-model arbitration.**
   ```bash
   python3 scripts/arbitrate_base_relax.py --extra "restrained_k100:ensemble_base_rescue" \
     --extra "restrained_k1000:ensemble_base_rescue/k1000" --out-dir ensemble_base/shipped
   ```
   Per model: drop any candidate with an OST violation, drop a relax that did not move C1' (no-op), take the
   lowest clashscore, break ties within 0.05 by the smallest guest shift. Shipped winners: iter 2000 for 34
   models, iter 100 for 13, restrained k=100 for 1 (selection rank 34). Ranks 5 and 12 had no OST-clean candidate
   and were dropped. The k=10000 candidate for rank 5 was only checked after upload (LSF 153231212) and was worse.
9. **Format.**
   ```bash
   python3 scripts/format_casp_ensemble.py --group 488 --author <AUTHOR> --method "$METHOD" \
     --selected ensemble_base/selected.tsv --final-dir ensemble_base/shipped \
     --out-root submission/base --exclude 5,12
   ```
   Chain `0`, atom serials renumbered, survivors renumbered 1..48, `PARENT N/A`, one METHOD paragraph,
   `confidence.txt` with `A2445TS488_N <score>`, tarball `./A2445/`. The METHOD text is in each model's header.
10. **Validation.** `scripts/validate_ensemble_submission.py submission/base/A2445 --tarball
    submission/base/A2445TS488.tgz` (VALID) and `scripts/check_vs_official_template.py
    casp_template/A2445_official_template.pdb submission/base/A2445/A2445TS488_*` (48/48 match CASP's RNA template
    position by position: 9,793 atoms, residue 1 starts P/OP1/OP2, no OP3).

## Result as shipped

OST 0/0/0 on all 48; Phenix clashscore mean 0.077, max 0.34; guest shift from the source predictions max 0.44 A;
minimum residue-1 phosphate contact 2.62 A. Checkpoint split 23 complex / 25 RNA-only (both dropped models were
complex). Confidence takes 3 values (0.83, 0.73, 0.72).

## Record corrections

- `PROVENANCE_BASE.md` counts 35 / 13 / 2 relax winners; that is over all 50 arbitrated models. Over the 48
  shipped it is 34 / 13 / 1 (`submission/base/model_sources.tsv`; `RESULT.md` agrees).
- `PROVENANCE_BASE.md` section 6 says the server arm's pool idx 93 produced no OpenMM output. The server arm's
  NaN failure was its rank 12; idx 93 (its rank 40 after a swap) was relaxed but failed OST and was dropped.
