# A2445 server arm (DASLAB_AI_HHMI_SRV, TS859): recipe

49 models + `confidence.txt`. History at the gateway: `iteration_00` rejected (2026-07-23, bare 5'-OH);
`iteration_01` rejected twice because CASP's template was a protein skeleton, then accepted unchanged once CASP
fixed the template; `iteration_02`, a corrected re-upload of `iteration_01`, uploaded 2026-07-29 and reported
accepted. `iteration_02` is the bundle recorded here.

PARTIAL: CASP's prediction download does not contain A2445, so what CASP holds was not audited. It should be
`iteration_02` (the later upload), but if CASP kept `iteration_01` the coordinates differ by the 3 residue-1
phosphate atoms per model and one METHOD line. `submission/A2445TS859.no_author.tgz` is `iteration_02` with the
AUTHOR line removed from each model; not byte-identical to the uploaded tarball (md5
`f4112e7faaefe58dadfb138e95f9595c`). Concatenated-ATOM md5 `d423656caf86424e5c75c5f2da8383b5`, as recorded.
PARTIAL: "accepted" comes from the operator's report; no gateway receipt is on disk.

## Code state

- Pool (step 2): commit `dev:01`, branch `dev` (see the BASE recipe for the overwritten gitstate).
- Ingest, selection, relax, swaps, format (steps 3-8, 2026-07-23): PARTIAL: no gitstate was written. HEAD was
  still `dev:01` (the next commit on the branch is from 07-23 19:55, after the 15:58 finalize). The 5'-phosphate
  helper at that commit is the pre-fix version (`dev:04`); its output was replaced in step 9.
- Corrections (step 9, 2026-07-29): commit `dev:02` with uncommitted edits (none of them in the files used);
  `scripts/rebuild_5p_phosphate.py` is repo `scripts/` at `dev:03`, the fixed version.
- PARTIAL: the campaign scripts in `scripts/` are the last on-disk versions. `relax_ensemble.py` (07-29 19:44) and
  `reinject_5p_phosphate.py` (07-29 21:05) were edited after this arm's 07-23 run; `runner/_postprocess_openmm_worker.py`
  also changed between `dev:01` and `dev:02` (79 lines). Earlier versions were not kept.

## Steps

1. **Inputs.** As in the BASE recipe step 1: `inputs/bare_input.json`, `inputs/A.templates.csv` (2-slot C1':
   9C6I scaffold at 345 positions, 9FN2 SAMURI at 56, 55 blank), per-cell specs in `inputs/fleet_specs/`.
2. **Pool.** `scripts/single_cell.sh`, cells `A2_complex_tpl_msaoff` (LSF 153160173) and `A4_rnaonly_tpl_msaoff`
   (LSF 153160175), H100, 2026-07-23 13:49-13:59. Checkpoints `calibrated_20260424_re0512/A2_complex_tpl.pt` and
   `calibrated_20260424_re0512/A4_rnaonly_tpl.pt`, MSA off, 3D template on; seeds 101, 202, 303 x 20 samples = 120
   predictions; `--postprocess none`. `--inference_dropout True` was passed by default (a no-op before 2026-10-16;
   drop it on a re-run). 4 recycles (checkpoint id as `--model_name`). The rMSA and the 5 MSA-on cells were
   never used.
3. **Ingest.** `python3 scripts/ensemble_ingest.py`: superpose scaffold C1' (1-275, 381-450) on the 9C6I template
   frame; the guest region 276-380 (105 C1') in that frame is the conformational descriptor; pairwise guest RMSD
   matrix. Gate: scaffold RMSD <= 4 A; all 120 pass (1.60-2.09 A).
4. **Selection.** PARTIAL: the invocation was not recorded; it was recovered later by re-derivation:
   ```bash
   python3 scripts/ensemble_select.py --n-models 50 --max-per-cluster 50 --out-dir <scratch>
   # other defaults: --guest-clust 7.0 --conf-floor 0.20 --conf-ceil 0.90 --min-cluster-pop 2
   ```
   Greedy clustering on guest-frame RMSD at 7 A, seeded in pLDDT order: 6 clusters of 85, 26, 5, 2, 1, 1. One slot
   per cluster, the rest by population share: allocation 33, 11, 3, 1, 1, 1; within a cluster the top members by
   pLDDT. Confidence = `0.20 + 0.70 * (0.55 * pop_frac / max_pop_frac + 0.45 * pLDDT_norm)`, pLDDT normalised
   between the 5th and 95th percentile of the selected set; 3 dp in `selected.tsv`, 2 dp in `confidence.txt`.
   With the default `--max-per-cluster 12` the script returns 33 models, not 50.
5. **Relax.** `python3 scripts/relax_ensemble.py --iter 100` (OpenMM amber14 unrestrained, CPU, pLDDT to B-factor),
   then `python3 scripts/reinject_5p_phosphate.py` (residue 1 P/OP1/OP2 rebuilt on the relaxed sugar). Rank 12 hit a
   NaN in OpenMM and fell back to the raw input.
6. **QC and targeted re-relax.** OST (`scripts/qc_ensemble_ost.py`) and Phenix (`scripts/qc_ensemble_phenix.sh`) on
   `ensemble/final/`. Ranks 4, 5, 12, 16 failed OST and were re-relaxed with `python3 scripts/rerelax_subset.py
   --ranks 4,5,12,16`, which overwrites `ensemble/final/model_NN.pdb`. Shipped models 4 and 16 come from this step.
   PARTIAL: the `--iter` used was not recorded (default 500).
7. **Swaps.** `scripts/swap_bad_models.py --bad-ranks ...` replaced ranks 5, 12, 40, 41, 42, 44, 50 with the
   highest-pLDDT unselected member of the same guest cluster, relaxed them with OpenMM, and rewrote
   `ensemble/selected.tsv` in place (confidence of the rank kept). PARTIAL: it ran at least twice (ranks 5 and 12
   first, then 40-50; the swap folders keep only the last run), and the `--iter` used was not recorded (default
   600). Rank 40 (now pool idx 93) relaxed but was nearly a no-op and still failed OST (32 bad bonds, 31 bad angles,
   14 clashes), so it was dropped at format time.
8. **Format (`iteration_01`).**
   ```bash
   python3 scripts/format_casp_ensemble.py --group 859 --author <AUTHOR> --method "<one-line METHOD>" \
     --exclude 40 --out-root submission/iteration_01
   ```
   Chain `0`, serials renumbered, survivors renumbered 1..49, `PARENT N/A`, `confidence.txt`, tarball `./A2445/`.
9. **Corrections (`iteration_02`).**
   ```bash
   python3 scripts/copy_ensemble_arm.py --src submission/iteration_01/A2445 --src-group 859 --dst-group 859 \
     --author <AUTHOR> --out-root submission/iteration_02 --method-sub "times pLDDT" "combined with pLDDT"
   python3 scripts/fix_5p_in_ts_bundle.py --bundle submission/iteration_02/A2445 --ens ensemble
   # then re-tar ./A2445 as A2445TS859.tgz
   ```
   (a) The METHOD line said confidence = population "times" pLDDT; the code computes a weighted blend, so the
   line was corrected. (b) The pre-fix phosphate rebuild left residue 1's OP2 1.59 A from its own base N3 in 14 of
   49 models, unseen by OST; residue 1 P/OP1/OP2 were rebuilt with the fixed helper (3 ATOM lines per model;
   minimum contact 2.62 A). `copy_ensemble_arm.py` asserts the ATOM records are unchanged and the METHOD edit
   hits once per file; `fix_5p_in_ts_bundle.py` asserts at most 3 changed lines per file and >= 2.2 A after.
   PARTIAL: their printed assertions were not logged.
10. **Validation.** MODEL-stripped copies of the shipped files (`verify5p/final/`, made by an ad-hoc strip, not a
    script) QC'd with `scripts/run_qc_verify5p.sh` (LSF 153231034): OST 0/0/0 on all 49, Phenix mean 0.143, max
    0.41. `scripts/validate_ensemble_submission.py` VALID; `scripts/check_vs_official_template.py` 49/49.

## Record corrections

- `PROVENANCE_AI_HHMI_SRV.md` section 7 and `PROVENANCE.md` say pool idx 93 (rank 40) produced no OpenMM output.
  The on-disk results show the NaN failure was rank 12; rank 40 was relaxed but failed OST (as section 5 of the
  same file says).
