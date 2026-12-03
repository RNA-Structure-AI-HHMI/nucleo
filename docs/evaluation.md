# Evaluation

How to measure a checkpoint, and how the published numbers were made. Three levels, each built on the one before:

| Level | Runs | Use it for |
|---|---|---|
| In-training eval (`runner/train_rna.py`) | every `eval_interval` steps, 5 samples per target | training curves, a shortlist of steps |
| `tutorial/launchers/eval_checkpoint.sh` (`runner/inference_rna.py`) | one checkpoint of a training run, 15 seeds x 5 samples per target | the number you report for a checkpoint of your own |
| The evals harness (`python -m evals`) | a card (a release checkpoint or the CASP fleet) through the structure and calibration evals, compared with `evals/paper_results/` | reproducing the paper's numbers; any checkpoint under the same protocol |

`benchmark/scoring` (section 4) scores every number you quote. Training: [training.md](training.md); the checkpoints:
[checkpoints.md](checkpoints.md).

## 1. Set up

```bash
source tutorial/launchers/nucleo_env.sh          # nucleo, or nucleo_bw on B300 / RTX PRO 6000
export NUCLEO_DATA_ROOT=/path/to/data            # the eval cells' inputs (docs/data.md)
export NUCLEO_USALIGN=/path/to/USalign NUCLEO_OST=/path/to/ost
```

| Variable | Read by | Holds |
|---|---|---|
| `NUCLEO_DATA_ROOT` | loaders, the harness | the eval cells' inputs (`eval_internal/`, `eval_external/`), the eval-written ground truth (`groundtruth/`) |
| `NUCLEO_USALIGN`, `NUCLEO_OST` | `benchmark/scoring` | the USalign 20241108 and OpenStructure 2.11.1 `ost` binaries; unset, `USalign` / `ost` on `PATH` |
| `NUCLEO_GT_ROOT` | the in-training `tmscore_casp` | the root of the benchmark references; unset, `benchmark/data/gt/` (section 2) |
| `NUCLEO_EVAL_GT_ROOT` | the eval runners | where an eval writes a target's ground truth when it cannot write under the data root; default `<run_dir>/groundtruth` |
| `NUCLEO_EVALS_ROOT` | the harness | the run root; unset, `evals/runs/` (gitignored) |
| `NUCLEO_INTERNAL_EVAL_DIR` | the harness | optional: a folder with `references.tsv` for internal references that do not ship (section 5) |

## 2. The evaluation set

The paper's evaluation set: 60 RNA-containing structures determined after the training cutoff, in two cells defined
in `configs/configs_data.py` (members in `configs/resources/`). The default `data.test_sets` validates on
`eval_external`, and on `eval_internal` too when its data are present under `$NUCLEO_DATA_ROOT`. The inputs of the
32 public targets are in the `nucleo-eval` dataset repository on Hugging Face:
`bash scripts/fetch_eval_data.sh --dest $NUCLEO_DATA_ROOT` downloads them and checks them against
`release_data/eval_inputs.SHA256SUMS`.

| Cell | Targets | References | Inputs |
|---|---|---|---|
| `eval_internal` | 33 | five ship in `benchmark/data/gt/internal/`, built from their released PDB entries; the other 28 are not released | the five public targets: `scripts/fetch_eval_data.sh`; the other 28 are not released |
| `eval_external` | 27 PDB entries | all ship (`benchmark/data/gt/external/`, `benchmark/data/gt_public/`) | `scripts/fetch_eval_data.sh` |

- **Crystal copies as monomers.** 9M6C, 9M6D, 9G4Q and 9HRD are deposited as two crystal copies of one RNA. The
  external cell holds their one-chain variants `9m6cmono`, `9m6dmono`, `9g4qmono`, `9hrdmono`, and every run predicts
  and scores them as monomers. Never score a two-copy prediction of these targets on its best chain.
- **No crystallisation additives.** Both cells drop every code of `configs/resources/ligand_strip_codes.tsv`
  (single-atom ions such as Mg, K, Na; crystallisation aids such as PO4, SO4, GOL; additives) from input and ground
  truth. Biological ligands stay.
- **Templates:** MMseqs2 eval templates with a per-target cutoff (the target's release date), under the eval identity
  gate (local identity >= 0.9 over >= 25 aligned residues, or 80% of a short chain) and its homolog fallback; only
  `eval_internal` deduplicates identical template copies. The CASP fleet's reference row read JohnTBM templates.
- **Size limit.** Eval sets skip every target above `--test_max_n_token` (default 1024 tokens).
- **The overlap check.** Every training run writes `<run_dir>/overlap_check.tsv`, the test targets whose PDB id or RNA
  chain sequence (identical, or contained at >= 20 nt) appears in a training cell with an indices table.
  `data.overlap_check` is `warn` by default; `error` stops the run on an overlap the run has not accepted, `off` skips
  the check.
- **Categories.** `benchmark/data/target_rna_type.tsv` gives each target's group (natural or synthetic) and origin
  (natural, selected, designed); `evals/categories/` splits the results by them.

### References

The in-training `tmscore_casp` (`nucleo/metrics/tmscore_casp_metrics.py`, `reference_for`) picks the folders of the
test set's name and looks the target up there by name (`<target>.pdb` or `.cif`; a `.pdb` wins), so it scores every
shipped reference the harness scores. A target the folders do not hold is scored against the eval-written ground
truth.

| Test set | Folder looked up | Otherwise |
|---|---|---|
| `eval_internal` | `$NUCLEO_GT_ROOT/internal/` (unset: `benchmark/data/gt/internal/`) | the eval-written ground truth |
| `eval_external` | `benchmark/data/gt/external/`, `gt_public/external/`, `gt_public/crystal_monomer/` | the eval-written ground truth |
| any other test set | none | every target |

The eval-written ground truth is `$NUCLEO_DATA_ROOT/groundtruth/<test set>/<target>/seed_0/predictions/<target>_seed_0_sample_0.cif`,
or under `$NUCLEO_EVAL_GT_ROOT` when the run cannot write there. Each per-sample JSON records the file it was scored
against (`tmscore_casp_reference`). The eval writes a target's ground truth once per test-set name and never
refreshes it (Rules).

The harness resolves references its own way: each target's `reference` and `reference_sha256` in
`evals/structure_{internal,external}/targets.tsv`, every hash checked (section 5).

## 3. The in-training eval

`runner/train_rna.py` evaluates every `eval_interval` steps (500 in the default recipe) and before the first step
when `--eval_first true`. Each eval:

1. predicts every target of each `data.test_sets` entry with 5 samples (`sample_diffusion.N_sample`). The step labels
   the output directory (`seed_<step>`); it does not reseed the generator. With `--eval_fixed_seed true` (default
   false) each target is seeded from sha256 of `<test set>:<target>`;
2. runs the raw weights, then the EMA weights (`--eval_ema_only true` skips the raw pass);
3. saves the structures (`save_eval_structures`, default on) and scores them;
4. computes the fixed validation loss (below).

### Metric names

wandb key = `<test set>/<ema prefix><metric>.avg`, the mean over targets. The EMA prefix is `ema0.999_`; raw weights
have none. Example: `eval_external/ema0.999_tmscore_casp/rna/best.avg`. The same dict is printed to the log as
`Step <step>, eval <test set>: {...}` (values print as `np.float64(...)`).

| Metric | What it is |
|---|---|
| `tmscore_casp/rna/best` | the benchmark's TM-score (section 4), best of the 5 samples |
| `tmscore_casp/rna/{worst,random,mean,median}` | the other per-target statistics over the 5 samples (`random` = sample 0) |
| `tmscore_casp/rna/{plddt,gpde,ptm}.rank1` | TM of the sample ranked first by that confidence |
| `tmscore_casp/rna/passrate@0.45` | fraction of targets whose best TM is >= 0.45 |
| `tmscore_casp/rna/frac_scored` | fraction of samples that scored; failed scores are NaN and skipped by the other keys |
| `lddt/<bucket>/*` | in-house distance lDDT, buckets `complex`, `rna`, `dna`, `protein`; for curves only |
| `rmsd/<bucket>/*` | in-house RMSD |
| `clash/*` | graded clash counts |
| `fixed_val/<component>` | fixed validation loss: `distogram_loss`, `loss`, `mse_loss`, `smooth_lddt_loss`, `n_targets`, `n_dropped` (no `.avg`) |

- **Fixed validation loss** (`fixed_val_loss.enable`, default on): the training forward and loss on the targets of
  `fixed_val_loss.test_sets`, `fixed_val_loss.n_seeds` (4) seeds each, every random generator seeded from (target,
  seed), the loader's RNG fixed per test set and the recycle count fixed, so the inputs repeat exactly from one
  evaluation to the next. A target with any out-of-memory seed is dropped from every component. Per-target rows:
  `<run_dir>/fixed_val_loss.tsv`.
- **Category panels** (by target origin: `natural`, `selected`, `designed`): `<test set>_<origin>/...` for
  `eval_internal` (the only cell that declares a `category_map`), and `eval_combined_<origin>/...` pooled over
  both sets (`data.category_combined`), only when both are evaluated.
- **Confidence correlations** (`corr/<test set>/...`) are logged only by a confidence-only run
  (`train_confidence_only`).

### Files

- Structures: `<run_dir>/predictions/<test set>/step_<step>_<test set>_<ema prefix><target>/seed_<step>/predictions/`,
  each `..._sample_<i>.cif` with its `..._summary_confidence_sample_<i>.json` (scores, `tmscore_casp_reference`,
  confidences; `inference_rna.py` adds `lddt_<bucket>` / `rmsd_<bucket>`: aggregate `lddt_rna` across checkpoints).
- `<run_dir>/overlap_check.tsv` and `<run_dir>/fixed_val_loss.tsv`.

Choosing a step from these curves: [training.md](training.md), section 8.

## 4. Scoring: `benchmark/scoring`

The scoring authority; the in-training `tmscore_casp` is its TM. Its README holds the flags, the correspondence and
the failure policy.

```bash
cd benchmark
python -m scoring.score pair --model pred.cif --reference gt.cif          # table
python -m scoring.score pair --model pred.cif --reference gt.cif --json   # one JSON record
python -m scoring.score selftest                                          # every check, a few minutes
python3 -m scoring.exclusions                                             # targets dropped from every table
```

- **Model first, reference second.** Every value is normalised by the reference.
- **Binaries:** `NUCLEO_USALIGN` (USalign 20241108) and `NUCLEO_OST`; unset, `USalign` / `ost` from `PATH`.
- **In Python:** `from scoring.score import score_pair` (with `benchmark/` on `sys.path`);
  `score_pair(model, ref, stereo_channel="always")` also fills `lddt_ost_nostereo`. Many models:
  `python -m scoring.score batch --list LIST.tsv --out DIR` (a TSV of id, model, reference; sharded over an LSF array,
  or by `LSB_JOBINDEX`).
- **Failures are explicit.** Each metric is a number or `None` with a status; `0.0` never stands for a failure. A model
  covering less than 85% of the reference fails every metric with `COVERAGE_BELOW_THRESHOLD`; below 85% identity,
  with `IDENTITY_BELOW_THRESHOLD`. Treat an empty value as absent whatever its status.
- **RNA only.** Protein, ligands and DNA are removed from both structures before scoring; there is no protein-RNA
  interface metric. A low TM on a protein-RNA target says the RNA is misplaced, nothing about the protein.
- **One state per structure.** The first model of an ensemble is scored (`EXTRA_STATES_DROPPED_*`).

| Column | Meaning | Use |
|---|---|---|
| `tm` | TM-score over the on-register correspondence, `max(-TMscore 6, -TMscore 2)` over the modes whose `Seq_ID` is 1.000, C1' atoms; withheld only when neither mode passes ([known_issues.md](known_issues.md), section 2) | headline TM |
| `lddt_ost` | OST lDDT with stereochemistry checks, RNA only, 15 A inclusion | lDDT for every claim |
| `lddt_ost_nostereo` | the same without checks (with `stereo_channel="always"`) | fold error vs geometry error |
| `rmsd_c1p_kabsch`, `rmsd_allatom_kabsch` | Kabsch RMSD over the same correspondence, A | absolute deviation |
| `gdtts_ost`, `rmsd_ost` | OST rigid-superposition scores | GDT-TS; cross-check |
| `ilddt_ost`, `dockq`, `irmsd`, `lrmsd`, `fnat` | RNA-RNA interface scores (multimers; `dockq` is the first interface only) | dimers |
| `tm_mm_seqindep` | sequence-independent MM-align TM | upper bound only, never a headline |
| `frac_within_2A`, `frac_within_4A` | fraction of C1' within the cutoff | what an RMSD mean hides |
| `model_clashes`, `model_bad_bonds` | OST stereochemistry counts | diagnostics |

`benchmark/scoring/exclusions.py` lists the targets dropped from every table, with the reason: 9ZCC, in which every U
is a modified base the input cannot express.

## 5. The evals harness

`evals/` predicts the evaluation set with a card, scores every structure, and compares the result with the published
numbers in `evals/paper_results/`. It runs Nucleo post-CASP and the Nucleo CASP fleet as the paper ran them, and any
other checkpoint through a card of the same kind. Full reference: `evals/README.md`.

| Eval | Data | Reports |
|---|---|---|
| `structure_internal` | `eval_internal` | best-of-5 TM-score, lDDT, GDT-TS and RMSD after relax; top-1 TM-score |
| `structure_external` | `eval_external` | the same |
| `calibration` | the structures of both structure evals | Spearman of confidence with accuracy, biases |

**The protocol** (`evals/protocol.yaml`, hashed into one sha per eval; a run records the sha and `compare` refuses a
run made under another one):

- a checkpoint (card `nucleo_post_casp`, through `runner/inference_rna.py`): 15 seeds (101-115) x 5 samples, the five
  structures with the highest raw pLDDT of 75;
- a fleet (card `nucleo_casp_fleet`, through `fleet_predict.py`): each member 3 seeds (101-103) x 5 samples, each
  member's top structure, then the five with the highest pLDDT;
- every structure relaxed by OpenMM (100 iterations); every metric read after the relax, the best of the five shipped
  structures, mean over targets, with a 95% target-bootstrap interval (10,000 resamples, seed 0).

### The published results

`evals/paper_results/` holds the paper's per-target and per-structure rows for Nucleo post-CASP and the Nucleo CASP
fleet on all 60 targets, and the summaries the paper reports. `evals/README.md` renders the headline tables from it.
Two ways to reproduce them:

1. **From the shipped tables, no GPU and no references:** `python -m evals summary --check` recomputes every mean,
   interval and structure-level correlation and checks it against the published summary (a few minutes on one CPU).
   The rows built from per-residue data are listed as not recomputable.
2. **New predictions, scored:** `structure_external` on its 27 targets and `structure_internal` on the targets whose
   references resolve (the five public ones, or more with `NUCLEO_INTERNAL_EVAL_DIR`). Targets without a reference
   read "reference not available": they are predicted when their inputs exist and left out of the tables. A fresh
   calibration covers the same targets (n = 32: 27 external and 5 internal), and `compare` sets it beside the
   published structures recomputed on those 32 targets, never beside the 60-target numbers. Every summary carries its
   n. The shipped references of mol9, mol13 and mol14 were rebuilt from the released PDB entries, and scores against
   them differ slightly from the published ones; `compare` reads those three from `evals/compare_baseline/` (the
   published structures rescored against the shipped references) and names them in its `rescored` column.
   `evals/paper_results/` stays as published.

### Run a card

The block is the LSF form (set `NUCLEO_GPU_QUEUE` and `NUCLEO_CPU_QUEUE` first, [lsf.md](lsf.md)); on one GPU host,
add `--executor local` to `plan` and `submit`, and the later stages follow it.

```bash
export NUCLEO_EVALS_ROOT=/path/to/runs
python -m evals plan structure_external --card evals/cards/nucleo_post_casp.yaml        # writes nothing
python -m evals run structure_external --card evals/cards/nucleo_post_casp.yaml --stage submit
python -m evals run structure_external --card evals/cards/nucleo_post_casp.yaml --stage collect
python -m evals run structure_external --card evals/cards/nucleo_post_casp.yaml --stage score
python -m evals run structure_external --card evals/cards/nucleo_post_casp.yaml --stage aggregate
python -m evals compare structure_external --card evals/cards/nucleo_post_casp.yaml
```

Run each stage after the previous one finished; `--stage rerun` resubmits, once, every task that failed or left
fewer structures than `expected.json` asks for. Calibration
runs no GPU work: after both structure evals aggregated, run its `submit`, `collect` and `aggregate` stages and
`compare`. This holds for the fleet card too: `calibration --card evals/cards/nucleo_casp_fleet.yaml` reads the fleet's
`structure_external` and `structure_internal` runs, and its `collect` exits 1 while either is missing. For another checkpoint, copy `evals/cards/_template.yaml`, fill every TODO and validate it with
`python -m evals card evals/cards/<id>.yaml --eval structure_internal`.

- **Executors.** `--executor lsf` (the default) submits one LSF array per eval part and a CPU array for scoring, on
  the queues in `NUCLEO_GPU_QUEUE` and `NUCLEO_CPU_QUEUE` ([lsf.md](lsf.md)). `--executor local` runs every
  task in order on this host's GPU, with the same run layout and task records; later stages follow the executor that
  `run.json` records, and a failed task or score shard makes the command exit non-zero. A full structure eval on one
  GPU takes many hours. `structure_external` runs from `nucleo-eval` alone; `structure_internal` predicts only the
  targets whose inputs you hold. Tasks run with the harness's own environment: the runners skip the checkout's
  `.env` there, so export `NUCLEO_DATA_ROOT` in the shell that runs `python -m evals`.
- **The fleet card** reads each target's input folder, `$NUCLEO_DATA_ROOT/<cell>/fleet_inputs/<target>/input.json`,
  with its per-chain MSAs and JohnTBM template CSVs beside it ([data.md](data.md)). `plan` lists the targets without
  one. Each attempt of a target writes a new `attempt_<n>/` folder; collect reads the one with the most structures.
- **Integrity.** `submit` records the expected structures in `expected.json` before any GPU work (per task its
  targets, members and seeds; the targets without input or without a reference). `aggregate` refuses a run with any
  failed required score and checks the structure counts against `expected.json` (an expected target without
  structures fails), each structure file against the sha256 collect recorded, every GPU task's exit status and the
  GPU census (one GPU type per part); `integrity.json` records any problem and the code at submit and at aggregate
  (`git rev-parse HEAD` and the diff; in a tree without git metadata, `$NUCLEO_CODE_REV` or `.nucleo_rev`, else
  `unknown`), `aggregate` exits non-zero when it is not ok, and `compare` refuses such a run. A score row counts only
  for the structure file, reference and scoring settings it names.
- **compare** reads the run's `per_target.tsv` and the published rows of the same system on the targets both hold
  (mol9, mol13 and mol14 from `evals/compare_baseline/`), and writes `compare.tsv`: means, paired difference with its
  target-bootstrap interval, better / worse counts, the n label and the rescored targets.

## 6. Evaluate a checkpoint of your own training run: `eval_checkpoint.sh`

The launcher runs `inference_rna.py` on the validation sets for one checkpoint of a training run (`<step>.pt` /
`<step>_ema_0.999.pt`). One job is one seed; the reported cell is 15 seeds (101-115) x 5 samples = 75 structures per
target, ship the top 5 by pLDDT, and report the best of those 5 (step 4). For the release checkpoints use the harness
(section 5).

1. Read the options it will run:
   ```bash
   PRINT_OPTIONS=1 CKPT_DIR=<run_dir>/checkpoints STEP=14499 SEED=101 bash tutorial/launchers/eval_checkpoint.sh
   ```
2. Submit the 15 seeds (`-P` and `-q` replace the launcher's placeholder `#BSUB` lines; [lsf.md](lsf.md)):
   ```bash
   mkdir -p output
   C=<run_dir>/checkpoints EXP=my_eval
   for s in $(seq 101 115); do
     CKPT_DIR=$C STEP=14499 SEED=$s EXP=$EXP bsub -P <your_project> -q <gpu_queue> < tutorial/launchers/eval_checkpoint.sh
   done
   ```
3. Read the outputs: `output/$EXP/<tag>_s<seed>/<tag>_s<seed>_<timestamp>/predictions/...` (structures and per-sample
   JSONs as in section 3; the directory reads `seed_<STEP>` in every job) and the log line per set.
4. Score the shipped structures: per target, the top 5 of the 75 by pLDDT, each scored by `benchmark/scoring` against
   the reference its JSON names; the target's number is the best of the 5. The pool is keyed on the run tag as well,
   so several steps in one `EXP` stay apart. Run it on a CPU node:
   ```bash
   cat > output/$EXP/best5.py <<'EOF'
   import collections, glob, json, re, sys
   sys.path.insert(0, "benchmark")
   from scoring.score import score_pair
   pool = collections.defaultdict(list)          # (tag, test set, target) -> [(plddt, structure, reference)]
   for j in glob.glob(f"{sys.argv[1]}/*/*/predictions/*/*/seed_*/predictions/*_summary_confidence_sample_*.json"):
       d, parts = json.load(open(j)), j.split("/")
       tag = re.sub(r"_s[0-9]+$", "", parts[-8])
       test, target = parts[-5], re.sub(r"^ema[0-9.]+_", "", parts[-4].split(parts[-5] + "_", 1)[1])
       cif = j.replace("_summary_confidence_sample_", "_sample_")[:-len(".json")] + ".cif"
       pool[(tag, test, target)].append((d["plddt"], cif, d.get("tmscore_casp_reference")))
   print("tag\ttest_set\ttarget\tn\tbest5_tm\tbest5_lddt_ost")
   for (tag, test, target), rows in sorted(pool.items()):
       recs = [score_pair(c, r) for _, c, r in sorted(rows, key=lambda x: -x[0])[:5] if r]
       tm = [x.tm.value for x in recs if x.tm.value is not None]
       ld = [x.lddt_ost.value for x in recs if x.lddt_ost.value is not None]
       print(tag, test, target, len(rows), max(tm, default="NA"), max(ld, default="NA"), sep="\t")
   EOF
   python output/$EXP/best5.py output/$EXP > output/$EXP/best5.tsv
   ```
   Check that `n` is 75 on every row. Report the mean over targets of `best5_tm` and `best5_lddt_ost`, and say how
   many targets scored. `NA` means every shipped structure failed to score, or the JSONs name no reference (the
   in-loop metrics failed, for example out of memory): score that target's structures against its reference
   (section 2) by hand.

| Variable | Default | Meaning |
|---|---|---|
| `CKPT_DIR`, `STEP` | required | the run's `checkpoints/` directory and the step |
| `SEED` | 101 | one seed per job |
| `EMA` | 0.999 | reads `<STEP>_ema_0.999.pt`; `none` evaluates the raw `<STEP>.pt` |
| `CHEM` | 1 | 1 if the checkpoint trained with chemical mapping input (the default recipe) |
| `ARCH_OPTS` | contact map module on, `empty_returns_zero true`, atom templates off | the architecture flags of the training run |
| `TEST_SETS` | the `configs_data.py` default | any test-set names, comma-separated |
| `EXP`, `TAG`, `PROJECT`, `USE_WANDB` | `<date>_eval`, `<run>_<step>`, `Nucleo_${EXP#*_}`, false | naming and wandb |

- **Architecture flags.** A training run's checkpoints carry no checkpoint config, and a checkpoint sweep
  (`--eval_checkpoint_dir`) reads only `--ckpt_config`. The launcher reproduces the conditioning architecture of the
  default recipe (its defaults match `configs/ckpt_profiles/conditioning_arch.yaml`); for any other family, run
  `inference_rna.py` directly with `--ckpt_config configs/ckpt_profiles/<family>.yaml` and without the launcher's
  template and chemical mapping flags ([checkpoints.md](checkpoints.md), section 4).
- **Files.** The sweep finds the step by the raw `<STEP>.pt`. With `EMA` set the launcher checks `<STEP>_ema_<EMA>.pt`
  and stops when it is missing. When the raw `<STEP>.pt` is missing, the job logs `No checkpoints found matching the
  specified filters.` and exits 0 with no predictions.
- **GPU:** A100, H100, H200, RTX PRO 6000 and B300 work (`nucleo_env.sh` picks the env). An L4 predicts every target
  but skips the in-loop metrics of the largest internal target (out of memory).
- **Precision.** `inference_rna.py` ignores `--dtype`: it evaluates in fp32, and in bf16 only for a target above
  2,560 tokens or 20,000 atoms, or for every target with `NUCLEO_BF16_EVAL=1`.

## 7. Your own targets: `blind_eval/`

To evaluate the CASP fleet, Nucleo post-CASP, any checkpoint or Agentic Folding on targets outside the evaluation
set, with your own reference structures: [blind_eval/README.md](../blind_eval/README.md). It stages the inputs (yours,
or rMSA and MMseqs2 templates computed with a release cutoff), runs each arm as the evals do (75 structures, top 5,
OpenMM relax), scores with `benchmark/scoring` and writes a per-arm report.

## 8. Metric conventions

| Question | Metric |
|---|---|
| TM-score, anywhere | `tm` of `benchmark/scoring` = `tmscore_casp` in training and inference |
| Compare checkpoints during training | `tmscore_casp/rna/best.avg` on both validation sets for the trend; the selection rule of [training.md](training.md), section 8, to rank candidates |
| lDDT in a claim, a table or a decision | OST stereochecked lDDT (`lddt_ost`) through `benchmark/scoring` |
| lDDT on a training curve | in-house `lddt/rna/*` (the bucket comparable between RNA-only and complex checkpoints) |
| Report a checkpoint | best of the 5 shipped structures (top 5 by pLDDT of 15 seeds x 5 samples), per target, mean over targets |
| Raw or relaxed | say which; the harness scores OpenMM-relaxed structures; compare like with like |

- The in-house lDDT has no stereochemistry checks and reads about 0.10 higher than OST's. Never quote it as
  CASP-equivalent.
- Our TM uses C1'; CASP uses USalign's RNA default C3'. Ours reads 0.002-0.027 higher, most on short RNAs: do not set
  it beside a published CASP TM without saying so.

## Rules and pitfalls

- **Score every quoted number with `benchmark/scoring`.** Never call USalign or OST by hand: USalign's `-ter` default
  scores the first chain only, and residue-number modes collapse on references renumbered over resolved residues.
- **Ground truth is written once per test-set name.** If a set's targets or reference rules change, remove the stale
  `groundtruth/<set>/<target>/` directories under `$NUCLEO_DATA_ROOT`, or rename the set; otherwise the eval keeps
  scoring against the old files.
- **Keep `--warmup_steps` at 1 or more in eval-only runs.** The learning-rate scheduler divides by it at start-up, so
  0 crashes before the eval.
- **Compare like with like:** the same input type (complex or RNA-only; use `lddt_rna` across them), the same
  template source, raw or relaxed (section 8), the same runner and its triangle kernels
  ([troubleshooting.md](troubleshooting.md), section 3), and one GPU type.
- **Score against the eval's references** (`benchmark/data/gt`, `NUCLEO_GT_ROOT`, the eval-written ground truth),
  never a fresh CIF extraction: model 1 of a crystal CIF can include crystal-packing copies.
- **Relaxation repairs geometry, not folds.** OpenMM raises stereochecked lDDT while TM, RMSD and the no-checks lDDT
  stay flat; report both lDDT channels when you claim a relaxation gain.
- **Never pass `--inference_dropout True`.** It applies training-rate dropout at inference; the runners refuse it.
