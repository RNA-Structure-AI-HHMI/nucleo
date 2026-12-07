# evals: the evaluation harness

The harness predicts the evaluation set with a checkpoint or a fleet, scores every structure against its reference,
and compares the result with the published numbers in `paper_results/`. It runs Nucleo post-CASP and the Nucleo CASP
fleet as the paper ran them, and any other checkpoint through a card of the same kind.

Three evals ship:

| eval | data | what it reports |
|---|---|---|
| [structure_internal](structure_internal/README.md) | `eval_internal` (33 targets) | best-of-5 TM-score, lDDT, GDT-TS and RMSD after relax, top-1 TM-score |
| [structure_external](structure_external/README.md) | `eval_external` (27 targets) | the same |
| [calibration](calibration/README.md) | the structures of both structure evals | Spearman of confidence with accuracy, biases |

The union of the two cells is the paper's evaluation set of 60 targets. Every external reference ships, and five
internal ones, built from their released PDB entries (`benchmark/data/gt/internal/`). The references of the other
internal targets are not released, and the harness reports those targets as "reference not available".

## Published results

Every number below comes from `paper_results/` (`python -m evals render` writes these tables;
`python -m evals summary --check` recomputes them from the shipped per-target and per-structure tables). Each value is
the mean over targets of the best of the five shipped structures, taken per metric, with a 95% target-bootstrap
interval (10,000 resamples, seed 0). Differences are paired by target; "better / worse" counts targets, and for RMSD
lower is better.

<!-- ACCURACY:BEGIN -->
All 60 targets:

| Metric | Nucleo post-CASP | Nucleo CASP fleet | Post-CASP minus fleet | Better / worse |
|---|---|---|---|---|
| TM-score | 0.621 [0.568, 0.673] | 0.592 [0.540, 0.645] | +0.029 [+0.001, +0.060] | 32 / 28 |
| lDDT | 0.730 [0.702, 0.757] | 0.717 [0.691, 0.742] | +0.0136 [+0.0003, +0.0270] | 34 / 24 |
| GDT-TS | 0.602 [0.551, 0.652] | 0.577 [0.527, 0.626] | +0.025 [+0.002, +0.050] | 33 / 25 |
| RMSD (A) | 8.84 [6.72, 11.25] | 8.28 [6.72, 9.98] | +0.56 [-1.13, +2.46] | 28 / 32 |

Natural (35) and synthetic (25) targets:

| Metric | Group | Nucleo post-CASP | Nucleo CASP fleet | Post-CASP minus fleet | Better / worse |
|---|---|---|---|---|---|
| TM-score | natural | 0.724 [0.667, 0.777] | 0.684 [0.619, 0.747] | +0.040 [+0.005, +0.079] | 19 / 16 |
| TM-score | synthetic | 0.476 [0.411, 0.544] | 0.462 [0.410, 0.520] | +0.014 [-0.032, +0.061] | 13 / 12 |
| lDDT | natural | 0.763 [0.739, 0.787] | 0.744 [0.717, 0.771] | +0.0192 [+0.0070, +0.0321] | 23 / 12 |
| lDDT | synthetic | 0.684 [0.631, 0.736] | 0.678 [0.635, 0.722] | +0.0058 [-0.0209, +0.0329] | 11 / 12 |
| GDT-TS | natural | 0.618 [0.564, 0.672] | 0.584 [0.520, 0.644] | +0.034 [+0.007, +0.065] | 22 / 12 |
| GDT-TS | synthetic | 0.580 [0.486, 0.673] | 0.568 [0.488, 0.647] | +0.012 [-0.028, +0.054] | 11 / 13 |
| RMSD (A) | natural | 7.89 [5.80, 10.17] | 8.79 [6.49, 11.25] | -0.90 [-2.69, +0.46] | 17 / 18 |
| RMSD (A) | synthetic | 10.16 [6.11, 14.96] | 7.56 [5.62, 9.70] | +2.60 [-0.48, +6.40] | 11 / 14 |
<!-- ACCURACY:END -->

Spearman correlation of confidence with accuracy over structures, with an interval that resamples targets with all
their structures. Post-CASP uses its 15 structures per target from seeds 101-103 (900); the fleet all 75 per target
(4,500). Confidence is read from the raw structure, accuracy from the relaxed one.

<!-- CONFIDENCE:BEGIN -->
| Confidence vs accuracy | Nucleo post-CASP | Nucleo CASP fleet |
|---|---|---|
| RNA pTM vs TM-score | 0.811 [0.688, 0.879] | 0.545 [0.412, 0.630] |
| pTM (all chains) vs TM-score | 0.547 [0.316, 0.706] | 0.498 [0.409, 0.560] |
| pLDDT vs lDDT | 0.449 [0.228, 0.625] | 0.516 [0.371, 0.630] |
<!-- CONFIDENCE:END -->

`report/index.html` shows the same numbers and the per-target best-of-5 TM-score of both systems;
`categories/README.md` splits them by the origin of the RNA (natural, selected in vitro, designed).

## What a user can reproduce

1. **The published numbers, from the shipped tables.** `paper_results/` holds the per-target and per-structure rows of
   all 60 targets. `python -m evals summary --check` recomputes every mean, interval and structure-level correlation
   from them, with no references and no GPU. The rows built from per-residue data are listed as not recomputable.
2. **New predictions, scored.** `structure_external` on its 27 targets and `structure_internal` on the targets whose
   references resolve. Calibration then covers the same targets: a fresh calibration reads n = 32 (27 external, 5
   internal) and `compare` sets it beside the published structures recomputed on those 32 targets, never beside the
   60-target numbers. Every summary carries its n.

## Setup

```bash
mamba activate nucleo
export PYTHONPATH=$PWD                       # from the repository root
export NUCLEO_DATA_ROOT=/path/to/data        # the eval cells' inputs (docs/data.md)
bash scripts/fetch_eval_data.sh              # the inputs of the 32 public targets, into $NUCLEO_DATA_ROOT
export NUCLEO_EVALS_ROOT=/path/to/runs       # where runs write; unset: evals/runs/ (gitignored)
export NUCLEO_USALIGN=/path/to/USalign NUCLEO_OST=/path/to/ost   # the scorer's tools (benchmark/scoring/README.md)
```

- `NUCLEO_INTERNAL_EVAL_DIR` (optional) names a folder with `references.tsv` (`target, file, sha256`) for the internal
  references that do not ship. Each file must match the sha256 in `structure_internal/targets.tsv`; a missing or
  changed file stops the run.
- For the LSF executor: `NUCLEO_GPU_QUEUE` and `NUCLEO_CPU_QUEUE` (your site's queues), optionally
  `NUCLEO_LSF_GPU_NAME` (what `nvidia-smi` reports on that GPU queue, for the GPU census) and `NUCLEO_LSF_PROJECT`
  (the `-P` of every job). Jobs inherit the submitting shell's environment, so activate the env before submitting.
- The weights: `scripts/fetch_weights.sh` puts the release files under `release_data/checkpoints/`.

## Running a card

A card names the weights and how to run them (`cards/`): `nucleo_post_casp.yaml` (a checkpoint, through
`runner/inference_rna.py`), `nucleo_casp_fleet.yaml` (the fleet, through `fleet_predict.py`, one task per target).
For another checkpoint, copy `evals/cards/_template.yaml`, fill every TODO and validate it with
`python -m evals card evals/cards/<id>.yaml --eval structure_internal`.

The commands run from the repository root. This is the LSF form (set `NUCLEO_GPU_QUEUE` and `NUCLEO_CPU_QUEUE`
first); on one GPU host, add `--executor local` to `plan` and `submit`, and the later stages follow it.

```bash
python -m evals plan structure_external --card evals/cards/nucleo_post_casp.yaml        # writes nothing
python -m evals run structure_external --card evals/cards/nucleo_post_casp.yaml --stage submit
python -m evals run structure_external --card evals/cards/nucleo_post_casp.yaml --stage collect
python -m evals run structure_external --card evals/cards/nucleo_post_casp.yaml --stage score
python -m evals run structure_external --card evals/cards/nucleo_post_casp.yaml --stage aggregate
python -m evals compare structure_external --card evals/cards/nucleo_post_casp.yaml
```

Run each stage after the previous one finished. Calibration runs no GPU work: after both structure evals aggregated,
run its `submit`, `collect` and `aggregate` stages and `compare`.

- **Executors.** `--executor lsf` (the default) submits one LSF array per eval part and a CPU array for scoring;
  slots and walltimes are the protocol's `executors.lsf` block, the queues your site's (`--queue` picks another GPU
  queue).
  `--executor local` runs every task in order on this host's GPU, in the same run layout; later stages follow the
  executor recorded in `run.json`. A failed task or score shard makes the command exit non-zero (the outputs stay for
  `--stage rerun`). `--stage aggregate` runs in the calling shell under either executor (it submits nothing) and
  reads every structure: under LSF, submit it yourself as a CPU job, e.g. `bsub -q $NUCLEO_CPU_QUEUE -n 4 -W 2:00
  python -m evals run ... --stage aggregate`.
- **Expected structures.** `submit` writes `expected.json` before any GPU work: per GPU task its targets, members and
  seeds (5 samples each), and the targets declared unavailable before submission (`no_input`: the route has no input
  for them; `no_reference`: predicted, never scored). A checkpoint task covers the targets in its test set's indices
  CSV (within the token cap), a fleet task its target. `plan` prints the targets without input.
- **The fleet route** reads each target's input folder, `$NUCLEO_DATA_ROOT/<cell>/fleet_inputs/<target>/input.json`
  with its per-chain MSAs and JohnTBM template CSVs beside it ([data.md](../docs/data.md)). Each attempt of a target
  writes a new `attempt_<n>/` folder, and collect reads the one with the most structures (the latest on a tie).
- **compare** reads the run's `per_target.tsv` and the published per-target rows of the same system (`--against`
  picks one) on the targets both hold, and writes `compare.tsv`: means, paired difference with its target-bootstrap
  interval, better / worse counts and the n label. The shipped references of mol9, mol13 and mol14 were rebuilt from
  the released PDB entries and scores against them differ slightly, so compare reads those three targets from
  `compare_baseline/` (the published structures rescored against the shipped references) and names them in the
  `rescored` column.

## Failure policy

| step | what | where |
|---|---|---|
| refuse | `aggregate` refuses a run with any failed required score (raw TM, relaxed TM / lDDT / GDT-TS / RMSD) or a relax that wrote no structure | `scoring/pipeline.py` |
| rerun once | `run --stage rerun` resubmits, with the same job scripts, every GPU element without a clean `provenance.json` or with fewer structures than `expected.json` asks for, and every score shard holding a failed structure; `reruns.json` records each attempt | `__main__.rerun`, `lib/lsf.py` |
| refuse again | an element that already had its rerun and fails again is listed `VOID` | `lib/lsf.plan_rerun` |
| outcome, not failure | OpenMM failed and the raw structure was kept (`relax_status openmm_failed`): scored as relaxed, counted in `n_relax_fallback` | `scoring/pipeline.py` |

`aggregate` also checks the structure counts against `expected.json` (an expected target without structures is a
problem, a target declared there without input is listed in `not_predicted`), the structure files (the sha256 collect
recorded, no NaN coordinate, JSON pLDDT equal to the mean B-factor), that every GPU task's last attempt exited 0, and
the GPU census (every task logged its GPU; one GPU type per part, and under LSF the `NUCLEO_LSF_GPU_NAME` GPU when it
is set). Any problem marks `integrity.json` not ok, `aggregate` exits non-zero and `compare` refuses the run. Score
rows carry the sha256 of the structure and of the reference and the scoring key; a row counts only for the files and
key it names, so a retry that rewrites a structure is scored again. `integrity.json` also records the code at submit
and at aggregate (`code.changed`).

## The run

One run (card x eval) lives in `<runs root>/<eval>/<card id>/`: `run.json` (eval sha, the code's `git rev-parse HEAD`
and whether tracked files had changes, the card, the executor and queues), `expected.json`, `preflight.json`,
`tasks/`, `jobs/`, `logs/`, the predictions (a fleet target's in `attempt_<n>/` folders), `scores/`, `relaxed/`,
`structures.tsv`, `scored_structures.tsv`, `per_target.tsv`, `integrity.json`, `provenance.tar.gz` (one record per
task), `compare.tsv` and a `RESULTS_README.md` that describes every file and column.

## Protocol

`protocol.yaml` holds everything that moves a number: the runners' base flags, seeds, samples and ship rule per
route, the relax recipe, the metrics and the bootstrap. Its blocks are hashed into one sha per eval (`executors` and
`paths` are not); a run records the sha, and `compare` refuses a run made under another one. Metrics (best of the five
shipped structures, after relax):

- TM-score: US-align on C1' atoms, normalised by the reference, the larger of its two residue-paired modes
  (`benchmark/scoring`).
- lDDT: OpenStructure 2.11.1 with stereochemistry checks, 15 A inclusion radius.
- GDT-TS: OpenStructure.
- RMSD: all-atom, after a Kabsch superposition on the scorer's residue correspondence.

The ship rule ranks by the raw pLDDT: a checkpoint ships its five structures with the highest pLDDT of 75 (seeds
101-115 x 5 samples); a fleet ships each member's top structure, then the five with the highest pLDDT (5 members x
seeds 101-103 x 5 samples).

## Contract for an eval folder

```
evals/<eval>/
  __init__.py
  README.md        method and failure table
  run.py           tasks, collect, score, aggregate (and expected, incomplete, exports, failed_models, score_shard_of,
                   published, comparison)
  targets.tsv      target, deposit, reference, reference_sha256 (structure evals; lib/targets.py)
  baseline.py      the published per-target rows of the eval's cell and the rows compare reads (structure evals;
                   lib/baseline.py)
```

`ctx` is `lib/context.Ctx` (`eval_name, card, protocol, executor, queues, cfg, run_dir, log_dir`):

| function | returns / does |
|---|---|
| `tasks(card, protocol, ctx)` | list of `lib/lsf.Task(id, group, cmd, out_dir, gpu=True, env={}, inputs={}, attempts="")`; `group` = the protocol part |
| `expected(card, protocol, ctx, tasks)` | the `expected.json` record, written by `submit` before any GPU work |
| `collect(card, protocol, ctx)` | DataFrame, one row per structure: `part, target, member, seed, sample, model, reference`, the confidences and the sha256 of the structure and its confidence JSON |
| `score(card, protocol, ctx, shard, n_shards)` | scores its share into `run_dir/scores/shard_<i>.tsv` (each metric with its `__status`, a failure never 0.0; each row with the sha256 of its structure and reference and the scoring key) |
| `aggregate(card, protocol, ctx)` | the per-target DataFrame (calibration: its rows); refuses (SystemExit) a failed required score |
| `exports(card, protocol, ctx, per)` | the run's result files, written by `aggregate` |

## Library and tests

`lib/card.py` (cards), `lib/protocol.py`, `lib/targets.py` (targets adapter), `lib/context.py`, `lib/lsf.py` (tasks,
the LSF executor, the shared task body), `lib/local.py` (the local executor), `lib/preflight.py`,
`lib/integrity.py`, `lib/provenance.py`, `lib/stats.py` (target bootstrap, compare), `lib/summary.py` (the published
summaries and calibration's statistics), `lib/baseline.py` (reads `paper_results/` and `compare_baseline/`),
`lib/render.py`, `lib/results.py`, `lib/vendor/` (`benchmark/scoring`, copied by `lib/vendor/sync.py`);
`scoring/pipeline.py` (the structure evals), `scoring/fleet.py` (the fleet route). `scoring/reference_experiment.tsv`
records each reference's experimental method and resolution.

The tests run on CPU (`python -m pytest evals/tests`). The full recomputation of the published confidence rows,
10,000 bootstrap resamples each, is `python -m evals summary --check`, a few minutes on one CPU.
