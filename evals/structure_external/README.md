# structure_external: accuracy on eval_external (27 targets)

The external targets of the evaluation set: PDB entries released between 1 July 2025 and 1 October 2026 that share no
MMseqs2 cluster with the pre-cutoff training pool at 30% identity, one entry per 90% cluster. Every reference ships
(`benchmark/data/gt/external/`, `benchmark/data/gt_public/`). The four targets deposited as two crystallographic copies
(9G4Q, 9HRD, 9M6C, 9M6D) are predicted and scored as monomers: `targets.tsv` names them `<id>mono` with the deposit in
`deposit`, and their references hold one copy.

## Method

- **Targets:** `targets.tsv` (target, deposit, reference, reference_sha256), pinned by the protocol's
  `targets_sha256`. A changed reference stops the run; a target without a reference is predicted when its inputs
  exist and left out of every table (`integrity.json` `not_scored`).
- **Inputs:** the loader cell `eval_external` (`configs/configs_data.py`) under `$NUCLEO_DATA_ROOT`. Single-atom
  ions and crystallisation additives are dropped from inputs and references; biological ligands stay.
- **Checkpoint route** (`../scoring/pipeline.py`): `runner/inference_rna.py`, one job per seed, seeds 101-115 x 5
  samples = 75 structures per target. The card gives its conditioning, its input type and its template source
  (default the loader's MMseqs2 templates; `john_tbm` where the protocol has loader-format JohnTBM templates).
- **Fleet route** (`../scoring/fleet.py`): `fleet_predict.py`, one job per target, 5 members x seeds 101-103 x 5
  samples = 75 structures per target, on the target's input folder with its JohnTBM template CSVs.
- **Relax:** every structure, OpenMM (`runner/postprocess.py`, Amber14, 100 iterations, no Phenix). An OpenMM failure
  keeps the raw structure, scored as relaxed (`n_relax_fallback`): an outcome. On the checkpoint route four targets
  never relax (`n_relax_fallback` 75 of 75 in the published rows): 9ebp, 9g4p, 9g4qmono and 9g4r, whose RNA chains
  hold a residue Amber14 has no template for (`docs/postprocessing.md`, section 1). Elsewhere 0-5 of 75 fail.
- **Ship rule** on the raw pLDDT, ties by (seed, sample): a checkpoint ships its top five; a fleet each member's top
  structure, then the five with the highest pLDDT.
- **Metrics** (`benchmark/scoring` through `evals.scoring`), every one after relax: `best5_tm`, `best5_lddt`,
  `best5_gdtts`, `best5_rmsd` (lower is better) over the shipped five, and `top1_tm`; `best5_tm_raw` before relax.
- **Cost:** Nucleo post-CASP, 15 GPU tasks of about 16 minutes each on one A100: about 4 A100-hours, plus the CPU
  scoring array (fresh-install runs, 2026-12-03).
- **9nbh:** a few single structures score stereochecked lDDT under 0.05 at a normal TM-score (0.42-0.44; 5 of 75 in
  the published rows), different structures from run to run. This moves 9nbh's best-of-5 lDDT by up to about 0.02
  between runs; the cause has not been traced.
- **Required scores:** raw TM and the four relaxed metrics of every scored structure; a failure is refused (the
  failure policy, `../README.md`).

## Failure modes

| failure | what happens |
|---|---|
| a reference missing or changed | the run stops before any GPU work (`../lib/targets.py`) |
| a structure count short of `expected.json` (a target with no structure included) | `integrity.json` not ok; `run --stage rerun` |
| a structure file rewritten after collect | `integrity.json` not ok; collect and score again |
| a failed score or relax | `aggregate` refuses; `run --stage rerun` once, then the run is void |
| JSON pLDDT different from the mean B-factor | `integrity.json` not ok (a file / JSON mis-pairing) |
| a task on another GPU than its queue's | `integrity.json` not ok |

## Published numbers

`python -m evals compare structure_external --card C` sets a run beside the published per-target rows of the same system
(`../paper_results/per_target.tsv`) on the targets both hold. The paper reports the 60 targets as one set
(`../README.md`).
