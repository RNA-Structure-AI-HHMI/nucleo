# Blind-set evaluation

Evaluate the Nucleo CASP fleet, Nucleo post-CASP, any checkpoint or Agentic Folding on your own targets: structures
you hold that are not in the evaluation set (`evals/`), for example new depositions or unpublished structures. Each
prediction is scored against its target's experimental structure (best-of-5 TM and OST lDDT, `benchmark/scoring`), as
the structure evals do.

`evals/` runs the paper's evaluation: fixed targets, a fixed protocol and the paper's numbers to compare with.
`blind_eval/` runs the same predictions and scores on targets you choose.

## Before you start

- The install, [docs/install.md](../docs/install.md): the `nucleo` env, the weights (`scripts/fetch_weights.sh`), the
  CCD data and the smoke test. Run the smoke test before staging anything.
- An LSF cluster. The scripts submit their own jobs with `bsub` and read these variables from your shell (the jobs
  inherit them; [.env.example](../.env.example) lists the rest):

  | variable | used for |
  |---|---|
  | `NUCLEO_GPU_QUEUE` | the prediction jobs (`predict.sh`; `GPU=<queue>` overrides it for one call) |
  | `NUCLEO_CPU_QUEUE` | template searches, rMSA and scoring jobs; unset, LSF's default queue (rMSA requires it) |
  | `NUCLEO_LSF_PROJECT` | `bsub -P`, passed only when set |
  | `NUCLEO_MMSEQS_TEMPLATE_DB` | the MMseqs template database (`scripts/templates/mmseqs_one.py --db`) |
  | `NUCLEO_RMSA_CACHE`, `NUCLEO_RMSA_JOB` | rMSA for RNA chains without a supplied MSA (`scripts/msa/rmsa_one.sh`) |
  | `NUCLEO_USALIGN`, `NUCLEO_OST` | the scorer's binaries (default: `USalign` and `ost` on `PATH`) |

- For the agentic arms: Claude Code (`claude`) or the Codex CLI (`codex`) on your `PATH` and logged in, and
  `$NUCLEO_AGENTIC_ROOT` pointing at a folder of your own.
- Keep the reference structures outside the repository and the prediction folders; only `summarize.py` reads them.

## A blinded assessment, start to finish

For targets nobody on the Nucleo side has seen (unpublished structures, held by the assessor):

1. Write `$S/targets.tsv` (section 1). `cutoff`: the day you stage (nothing about these targets is public, so every
   template released before then is legitimate). `description`: one line per target, what the RNA is (family,
   organism or design origin, ligand, partner chains); the agentic arms need it and refuse a set without it.
2. Stage (section 2) and wait for every target to be `ready`. rMSA takes from under an hour to several hours per
   chain; supplying MSAs you trust is faster.
3. Run the automated arms (section 3): `fleet` (the Nucleo CASP fleet) and `nucleo_post_casp` (Nucleo post-CASP).
4. Run Agentic Folding in both modes (the last section): `benchmark` (comparable with the published agentic numbers)
   and `real` (the workflow as on a new target). A run takes a few hours per target, about 0.4 H100-hour of GPU and,
   at API list prices, about $9-11 per target for Claude Code (Opus 5.5, medium or high) or about $3 for Codex
   (Sol 6.1, medium) (`agentic/benchmark/results/*/usage.tsv`).
5. Score everything and write the report (section 4 and the last section), then read `$S/report/summary.md`.
6. Share the report (`summary.md`, `per_target.tsv`), not the references; the predicted structures are yours to share
   or not.

An agent can run all of this for you from this README: give it the set's folder and tell it which arms to run. It
should stop and ask before each GPU submission and whenever a harness run stops (the last section).

## Four commands

Run them from the repository root, with `nucleo` active and the variables above exported, on a login node, in an LSF
CPU job or in an interactive session. They submit the heavy work to LSF themselves.

```bash
S=/path/to/my_set                                       # the set's folder, outside the repository
mkdir -p $S && cp my_targets.tsv $S/targets.tsv

python blind_eval/stage.py submit $S                    # 1. stage inputs; compute missing MSAs / templates
python blind_eval/stage.py status $S                    #    repeat until every target is "ready"
bash blind_eval/predict.sh $S fleet                     # 2. one arm per call, one GPU job per target
bash blind_eval/predict.sh $S nucleo_post_casp
bash blind_eval/predict.sh $S my_ckpt --spec fleet_specs/my_ckpt.yaml
python blind_eval/summarize.py $S score                 # 3. score every arm's top 5 (LSF), then the report
cat $S/report/summary.md                                # 4. read it; per target: $S/report/per_target.tsv
```

`example/targets.tsv` is a five-target set built from the tutorial's public examples (`tutorial/examples/`) that
exercises every staging path: an RNA monomer and a ligand target with their MSAs supplied and their templates computed
(9OBM, 9HRO), an RNA-protein complex whose protein MSA and templates are computed (9RVP), a homodimer whose two copies
share one supplied MSA and get one template search each (9G4Q), and a ligand target with its MSA and MMseqs templates
supplied (9M6C, the one-copy example of tutorial 05). The five structures are public: the example checks the plumbing, not accuracy. The `description` column reaches the agent: keep it to what the
RNA is, never a result.

## 1. The targets table: `$S/targets.tsv`

Tab-separated, with a header:

| column | required | meaning |
|---|---|---|
| `target` | yes | name (letters, digits, `_`, `-`) |
| `input_json` or `sequence` | one of them | an input JSON ([docs/input_json.md](../docs/input_json.md); any chains, ligands) or one RNA sequence |
| `reference` | yes | the experimental structure (CIF or PDB); RNA chains are scored, protein and ligands removed |
| `cutoff` | yes | release cutoff for the template search, `YYYY-MM-DD`: set it before the target's release, or a search can return the target itself |
| `description` | for agentic runs | one line, what the RNA is; only Agentic Folding reads it, and `new_campaign.sh` refuses a set with an empty one (`stage.py` warns) |
| `msa_dir` | no | your MSAs: `<L>.a3m` per RNA chain, `<L>.protein.unpaired.a3m` per protein chain |
| `templates_dir` | no | your template CSVs: `<L>.templates.csv[.gz]` per RNA chain, then used by every arm. A template CIF in the input JSON (`conditioning.template_cif` and its mapping keys) is kept the same way, as the target's user template |

`<L>` is the chain letter the pipeline assigns: every physical chain in listing order, `count` copies and ligands
included (a protein-first complex starts its RNA at B). Paths may hold `${VARS}` and be absolute or relative to
the set's folder, the working directory or the repository root. An RNA entry's `unpairedMsaPath` and the JSON's
`conditioning.template_csv_files` count as supplied; every copy of an entry with `count` above 1 gets its MSA.

## 2. Staging: `stage.py`

`submit` writes `$S/inputs/<T>/` and starts, as LSF jobs, whatever you did not supply:

| piece | computed with | notes |
|---|---|---|
| RNA MSA | `scripts/msa/rmsa_one.sh` (rMSA) | cached by sequence in your `$NUCLEO_RMSA_CACHE`; slow: over 40 min for a 35-nt chain, hours for long ones. Supply MSAs you already have (`msa_dir`), or `--no-msa` |
| protein MSA | `scripts/msa/protein_msa_one.sh` | sends the sequence to the public ColabFold server |
| templates | MMseqs (`scripts/templates/mmseqs_one.py` on `$NUCLEO_MMSEQS_TEMPLATE_DB`) | keeps structures released strictly before the cutoff |

`--no-msa` / `--no-templates` skip the computation: the RNA chain then runs MSA-free (a query-only MSA), the arm
template-free, and a protein chain without an MSA with `--allow_missing_protein_msa`; the report flags the target.
Each computed piece leaves a `.done` or `.failed` marker in `$S/stage/<T>/`. `status` stages finished rMSA outputs,
wires protein MSAs into the input JSON, reports a failed job with its log (a failed template search leaves the target
template-free; rerun `submit` to try again), and writes each ready target's `MANIFEST.tsv` (where each file came from)
and `$S/inputs/targets.tsv` (the ready targets).

## 3. Arms: `predict.sh`

An arm is any fleet spec, run as the evals run it: 75 structures per target, the top 5 by pLDDT, relaxed with OpenMM
(the evals score relaxed structures; `--no-relax` skips it).

| arm | spec | structures per target |
|---|---|---|
| `fleet` | `nucleo_casp_fleet.yaml` (the Nucleo CASP fleet) | 5 members x 3 seeds x 5 samples, one pick per member |
| `nucleo_post_casp` | `nucleo_post_casp.yaml` (Nucleo post-CASP) | 15 seeds x 5 samples |
| any name, `--spec X.yaml` | your spec ([fleet_specs/README.md](../fleet_specs/README.md)); a new checkpoint is a one-member spec | ceil(15 / members) seeds x 5 samples |

- Templates: a target staged with `templates_user/` uses yours; otherwise every arm reads `templates_mmseqs/`.
  `--templates mmseqs|user|none` overrides the source. Each member's template gate comes from its spec, never from the
  staged folder. The CASP fleet's members (`template_gate: none`) take each CSV's first templates in column order. The
  paper evaluates the fleet with JohnTBM template CSVs; to run it that way, supply JohnTBM CSVs through
  `templates_dir`. Nucleo post-CASP's `template_gate: eval` passes nothing from a CSV without the identity columns
  (`local_identity_k`, `n_aligned_k`), so give it MMseqs CSVs or `none`.
- The settings land in `$S/arms/<arm>/arm.env` (spec sha256, commit, seeds); predictions in `$S/arms/<arm>/<T>/`.
- `predict.sh` skips a target that is done (a top-5 manifest of 5 rows, or members x `max_per_ckpt` when fewer,
  whose structures exist) or has a job pending or running, and refuses a target folder left by a failed member or a
  failed or killed run (move it aside to rerun): two jobs writing one folder would mix their predictions.
- One GPU type per arm (`$NUCLEO_GPU_QUEUE`, or `GPU=<queue>` for one call): coordinates differ between GPU types.
- A new checkpoint needs its config beside it (a sidecar `<stem>.nucleo_config.yaml`) or in its spec's flags:
  [docs/checkpoints.md](../docs/checkpoints.md). Never pass `--inference_dropout True`.

## 4. Report: `summarize.py`

`score` lists every arm's top 5 not yet scored, or scored from another model or reference file (by path or sha256)
or with an error (the relaxed copy; a relax whose `refinement_stats.json` status is not `ok` counts as a fallback);
`report` shows only scores of the current files. It scores them with
`python -m scoring.score batch` as an LSF array, then runs `report`, which writes `$S/report/per_target.tsv` and
`$S/report/summary.md`: per arm the mean and median best-of-5 TM, the mean top-1 TM and best-of-5 lDDT over the
targets every arm has complete (5 picks, all scored; an incomplete one is listed), and paired differences against the
baseline arm (`--baseline`, default `fleet`).

**Small sets are noisy.** Two runs of the same arm differ by up to a few hundredths of TM on a target; read a mean
difference near 0.01 as no difference and look at the per-target table. Quote `benchmark/scoring`'s `tm` and
`lddt_ost` when you report a result.

## Agentic Folding on the same set

The staged inputs are in the agentic benchmark's format, so a campaign runs on them directly, and the report takes it
as an arm. The harness, its options and how to handle a stopped run:
[agentic/benchmark/README.md](../agentic/benchmark/README.md).

```bash
# create one campaign per mode (in an LSF CPU job: it clones the repository and copies the inputs)
bsub -q <cpu_queue> -P <your_project> -n 2 -W 1:00 -o new_campaign.%J.out \
  bash agentic/benchmark/harness/new_campaign.sh claude medium --inputs $S/inputs --name my_set_claude_medium
bsub -q <cpu_queue> -P <your_project> -n 2 -W 1:00 -o new_campaign.%J.out \
  bash agentic/benchmark/harness/new_campaign.sh claude medium --inputs $S/inputs --name my_set_claude_medium --mode real

# in each campaign folder, from a shell that outlives your session (tmux, or an LSF CPU job):
cd $NUCLEO_AGENTIC_ROOT/my_set_claude_medium
MAX=8 bash harness/supervise.sh      # starts one agent session per target, at most MAX at a time
bash harness/stopped.sh              # when supervise.sh exits: the runs that ended without a five-model bundle
bash harness/resume.sh T R02 "usage limit reset"   # resume a stopped run with a canned reply (harness/replies/)
bash harness/retry.sh T "no bundle shipped"        # or one fresh session from scratch (one retry per run)
MAX=8 bash harness/supervise.sh      # again, until it prints ALL_DONE
bash harness/score.sh                # three chained LSF jobs: scores/summary.tsv, scores/usage.tsv

python blind_eval/summarize.py $S report --agentic claude_medium=$NUCLEO_AGENTIC_ROOT/my_set_claude_medium \
  --agentic claude_medium_real=$NUCLEO_AGENTIC_ROOT/my_set_claude_medium_real
```

Pick `MAX` from free GPU capacity: each session submits its own pool of about 75 predictions. A run that ships no
EXPERT bundle is scored by its BASE bundle; one with no bundle at all is listed as incomplete in the report and left
out of the arm's means.

Run the workflow in both modes:

- **benchmark** (the default): what the published agentic numbers measure. Web research only before the set's
  cutoff, the target's own archive entries dropped, escalation off, the de novo contact arm on when its trigger
  fires. Comparable with the reference cells in `agentic/benchmark/results/`.
- **real** (`--mode real`, campaign name `..._real`): the workflow as it runs on a new target. No web date limit,
  exact archive hits usable, escalation and the de novo contact arm per the PLAYBOOK. Valid only when the set's
  structures are not public anywhere (unreleased structures, a blinded assessment); on a released structure the agent
  can find the answer, so the numbers would mean nothing.

Either way the prompt bars the folders of the set's reference structures (from `targets.tsv`, added by
`new_campaign.sh --inputs`); still keep the references outside the repository and the prediction roots. The agent
sends each target's sequence and description to its model provider (Anthropic or OpenAI) and runs web searches: an
assessor whose sequences must not leave the site should run the fleet and checkpoint arms only.

Give each target a `description` (what the RNA is: family, organism or design origin, ligand, partner chains): the
workflow's research step starts from it, and a vague one costs accuracy. `new_campaign.sh` refuses a set in which a
target has none.
