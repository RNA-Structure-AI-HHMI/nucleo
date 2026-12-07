# Agentic Folding benchmark

Runs an Agentic Folding skill (default predict-and-select,
[../skills/predict-and-select/](../skills/predict-and-select/),
which drives the Nucleo CASP fleet) unattended, one headless agent session per target, on a staged input set, scores
each shipped five-model bundle against the target's reference and compares it with the published Nucleo CASP fleet
and Nucleo post-CASP rows. One **campaign** is one **cell**: a workflow commit x an agent CLI x a model x an effort
level. The eight cells of the paper's effort study are in [results/](results/), the figure in
[effort_study/](effort_study/).

## Two modes

**Reproduction mode** runs the workflow as close to the benchmark cells as this release allows: the skill and
playbook in this repository, the prompt in `harness/prompt_template.md`, the agent models and flags in
`harness/harness.env`, and per target a staged input folder (input JSON, one rMSA per RNA chain, the JohnTBM and
MMseqs template candidates) with a
template cutoff and a one-line description. It runs on targets whose inputs ship: the 27 external evaluation targets
and the five internal targets whose structures are public (Mol9, Mol13, Mol14, Mol11BamHIdimer, tC19Z). The inputs
and references of the other 28 internal targets are not released, so their rows in `results/` can be read but not
re-run. Three differences from the benchmark runs:

- The agents could run the JohnTBM template search themselves; that tool is not part of this release. The staged
  JohnTBM CSVs are the search's output for each target. CSVs without `template_id_k` columns cannot be dated or
  curated slot by slot (PLAYBOOK TPL-20); curated slots come from the MMseqs hit tables and the research instead.
- The comparators are the published rows (`evals/paper_results/`), not a fresh fleet run.
- The prompt's blind-run list names this repository's folders and variables in place of the original site paths.

The PLAYBOOK cites outcomes measured on nine of these targets during development (23VW, 9CFN, 9HRD, 9JFO, 9K2Z, 9K9J,
9LEC, 9LIQ, 9Y4J). The benchmark cells ran with those citations in the documents, so a reproduction run reads them
too: do not bar the PLAYBOOK or the skills from an agent to keep a run blind.

**Reproduction mode: stage from the evaluation inputs** with `stage_public.py`, which reads
[targets_public.tsv](targets_public.tsv) (the 32 targets: cutoff and description as the cells ran them, and per chain
the evaluation-input files their staged folders held) and the input JSONs in [inputs_public/](inputs_public/):

```bash
export NUCLEO_DATA_ROOT=<data root>             # with nucleo-eval fetched (docs/data.md)
python agentic/benchmark/stage_public.py --data-root "$NUCLEO_DATA_ROOT" --out <set> [--targets 9CFN,MOL9]
bash agentic/benchmark/harness/new_campaign.sh claude medium --inputs <set>
```

It copies each target's input JSON, RNA and protein MSAs, JohnTBM CSVs and MMseqs CSVs with their hit tables
(`templates_mmseqs/<TARGET>_<chain>.hits.tsv`) into the layout below, writes `<set>/targets.tsv`, and checks every
staged target against `inputs_sha256`, the identity of the paper cells' staged folder (`harness/score_files.py
--inputs-identity`). Exit 0 means the set is byte for byte the one the cells read; 1 names the targets that differ or
the files that are missing. The cells' input JSONs differ from the fleet input folders' (`fleet_inputs/`): the ions and
crystallization aids of `configs/resources/ligand_strip_codes.tsv` are dropped, chains can come in another order and
each copy of a homodimer is its own entry. So they ship with this harness.

**New-target mode** runs the same skills on your own targets: stage them with `blind_eval/stage.py` (MSAs from the
rMSA job, MMseqs template candidates from `scripts/templates/mmseqs_one.py`, your own template CSVs where you have
them) and pass the set with `--inputs`. This mode is available and has not been benchmarked. `--mode real` (no web
date limit, archive hits usable) is for structures that are not public anywhere; its cells stay off the effort study
(the plot skips them).

## Staged input set

A folder with `targets.tsv` (tab-separated, header; columns `target`, `cutoff` (template legality date) and
`description` required; `reference` optional, a path the scorer reads instead of the evals' tables) and one folder per
target:

```
<target>/input.json             the input JSON (docs/input_json.md), no MSA or template paths
<target>/msa/<L>.a3m            one per RNA chain letter L
<target>/templates_johntbm/     <L>.templates.csv per RNA chain (JohnTBM format)
<target>/templates_mmseqs/      <L>.templates.csv.gz and <L>.hits.tsv per RNA chain (mmseqs_one.py)
<target>/README.md              what was staged, from where
```

`blind_eval/stage.py` writes exactly this layout (`SET/inputs/`), and so does `stage_public.py` (reproduction mode).
Set `NUCLEO_AGENTIC_INPUTS` to the folder.

## Run a cell

Install first (`docs/install.md`), with the weights under `release_data/checkpoints/`. Claude Code (`claude`) or the
Codex CLI (`codex`) must be on your PATH and logged in; Codex reads `~/.codex/auth.json` (copied into one private
`CODEX_HOME` per run). Edit `harness/harness.env` for your site: the campaigns root, the input set, the scheduler
queues and project, the GPU queues the agents may use and their H100 runtime ratios. The harness runs on LSF; another
scheduler needs its `bsub` / `bjobs` lines changed.

1. **Create the campaign** (on a compute node: it clones the repository and copies the inputs):

   ```bash
   bash agentic/benchmark/harness/new_campaign.sh claude medium [--ref <branch>] [--targets 9CFN,9LEC] \
     [--inputs <set>] [--skill <name>] [--mode real]
   ```

   It writes `$NUCLEO_AGENTIC_ROOT/<YYYYMMDD>_<agent>_<model>_<effort>/` with `checkout/` (a clone of the workflow at
   `--ref`, default HEAD, its `.env` and links to the weights, checked against `SHA256SUMS`, to the CCD files of
   `release_data/ccd_cache/` and to the prebuilt layer-norm kernel `nucleo/model/layer_norm/*.so`, the untracked files
   the predictions read; `docs/install.md` sections 3 to 5), `inputs/` (the staged
   targets), `harness/` (a frozen copy of these scripts; never edit it while jobs run: bash reads scripts as it goes),
   `config/harness.env` + `config/site.env` (your `.env`; the checkout gets a copy without the evaluation roots) +
   `config/campaign.env` + `config/grid.yaml` (the frozen design), `approvals/`, `logs/`,
   `runs/<T>/rep<k>/`, `scores/`, `figures/`. It stops (exit 2) when neither `release_data/ccd_cache/` nor
   `$NUCLEO_DATA_ROOT/ccd_cache/` holds the CCD, since every prediction of the campaign would fail.
2. **Launch and supervise**, in a shell that outlives your session (tmux, or an LSF CPU job):
   `cd <campaign> && MAX=12 bash harness/supervise.sh`. Every 2 min it starts the next target while fewer than MAX
   sessions run (pick MAX from free GPU capacity: every session submits its own prediction pool), and it exits when a
   run's latest segment ends without a full EXPERT bundle, printing it, or when all are done (`ALL_DONE`).
   `harness/stopped.sh` lists the runs that ended without one.
3. **Answer each stop with a canned reply or a retry**, then start `supervise.sh` again. Read the run's last message
   (`runs/<T>/rep<k>/_harness/segment_<n>.jsonl`, its end) and either:
   - `bash harness/resume.sh T R0x "<why it matched>"`: resume the same session with one of `harness/replies/`
     (R01 service error, R02 usage limit, R03 content flag, R04 source unavailable, R05 shape over budget, R06 a gate
     empties the pool, R99 other), logged in `approvals/`. Any other reply would make the run unlike the others. A
     canned reply never overrides the workflow's own stop or do-not-ship rules; the replies cover the campaign shape
     and service failures only. Until its LSF job starts the run carries `_harness/segment_<n>.queued`, so `score.py`
     counts it as pending and `stopped.sh` / `supervise.sh` skip it.
   - `bash harness/retry.sh T "<why>"`: one fresh session from scratch (`rep2`) for a run that shipped no EXPERT
     bundle (a gate closed, a refusal). One retry per run, the rule the benchmark cells used.
   - accept it: a run that follows its workflow's do-not-ship rule ends without an EXPERT bundle (the skill moves it
     to `bundle/expert_not_shipped/` and writes `bundle/DO_NOT_SHIP.md`; `supervise.sh` and `stopped.sh` print
     `do_not_ship`) and is scored by its BASE bundle, else by the fleet.
4. **Score**: `bash harness/score.sh` submits three chained jobs: list the unscored models, score them with the
   checkout's `benchmark/scoring` (best-of-5 TM and OST lDDT against each target's reference; the one-copy targets
   9G4Q, 9HRD, 9M6C and 9M6D against their monomer references), then `scores/summary.tsv`, `scores/usage.tsv` and
   `figures/scatter.png`. The summary prints agent minus the published fleet and post-CASP rows. Re-run it after late
   retries; scored models are kept. The references of the 28 unreleased internal targets resolve only through
   `$NUCLEO_INTERNAL_EVAL_DIR`; without it `score.py list` stops on those targets, so stage only targets you can score.
5. **Add the cell to the effort study**: copy `scores/summary.tsv` and `scores/usage.tsv` into
   `results/<agent>_<effort>/` (a workflow variant or another model gets a suffix,
   `results/<agent>_<effort>_<variant>/`,
   and its own line once `plot_effort_study.py` learns it), then `python effort_study/plot_effort_study.py` and
   `--shipped`. The plot accepts only cells with all 60 evaluation targets scored.

Which run counts: per target the latest rep with a full EXPERT bundle (not under `bundle/DO_NOT_SHIP.md`), else the
latest with a full BASE bundle, else the latest (`src` fleet: scored by the fleet's prediction). Cost, tokens and
GPU-hours come from that same run. The fleet stands in only for an attempt that ended without a usable bundle: a target
with no rep yet or with a rep still running is `pending` and stays out of every mean; `score.py summary` then exits 1
and says the summary is partial, as it does when a bundle is not fully scored, so wait for both before copying it into
`results/`. `agent_lddt_n` counts the shipped models with an OST lDDT; with fewer than 5, `agent_lddt` stays empty and
the target is left out of the lDDT means and the effort-study figure, and the next `score.sh` scores those models again.
Every reference is checked against its pinned sha256 before scoring. A score row carries its model file's sha256, its
reference file's sha256 and the scorer's identity (`score_files.py` `scorer_identity()`, the code of the checkout's
`benchmark/scoring`, or of `$BENCH` when you set it for the whole `score.sh`), and counts only while all three match: a
model whose file changed since (a resume that rewrote the bundle), whose reference or scorer changed, whose reference
could not be found or whose TM was withheld is scored again on the next `score.sh`.

## Usage accounting (`harness/usage.py`)

- **Claude Code**: its own `total_cost_usd` at list prices, each session's last value (the counters are cumulative
  over a session, across `--resume`), summed over the run's sessions; `modelUsage` tokens x list price reproduce it
  to 0.5%. Part of it can be **Opus 5**: when Opus 5.5 declines a request, Claude Code falls back to Opus 5 and
  rewrites its cache at Opus 5 rates (`fallback_cost_usd`). It counts, and the figure names the series
  "Opus 5.5 / Opus 5 fallback".
- **Codex** reports no cost. `usage.py` prices every model request from the run's session rollouts
  (`$CODEX_HOME/sessions`, `token_count` events), the `--approve-for-me` guardian subagent included, at the model's
  list prices, with the higher price for a request over the long-context threshold. A new model needs its prices in
  `PRICE`.
- **GPU-hours**: the LSF run time of the run's GPU jobs (one GPU each), in H100 equivalents (A100 / 1.12, H200 / 1.00,
  measured on paired smoke jobs; `GPU_H100_FACTORS` in `harness.env`). A new queue type needs its factor measured
  before cells that use it are compared.
- **Wall time**: `wall_h`, the agent session segments' start-to-end time, summed; a separate column, not part of the
  cost or GPU accounting. The tables in `results/` predate it.

## Operating notes

- The prompt is filled by `render_prompt.py` (plain text replacement), so a description with `|`, `&` or `\` stays
  intact; the replies get `MAX_PREDICTIONS` the same way.
- A job killed by `bkill` or its wall time writes `end ... rc killed` (a trap), and one lost with its node counts as
  ended once its LSF job is gone, so neither is scored as a silent fleet fallback; `stopped.sh` lists it.
- `claude -p --resume <id> "<msg>"` drops the message: the runner puts it right after `-p`.
- Concurrent Codex sessions sharing `~/.codex` delete each other's sandbox helper: one `CODEX_HOME` per run. LSF
  commands cannot authenticate inside the Codex sandbox; the prompt tells it to escalate them.
- A service-side refusal that is resumed can recur at once; retry such a run from scratch.
- An account usage limit stops every session at once; resume each with R02 after it resets. Agents that poll in short
  loops for hours run up cost; R02 asks for `bwait` or one long check.
- CPU jobs keep processes x threads within the job's slots; the agent jobs run with `AGENT_SLOTS` (4).
- Two runs of the same cell differ: one run per target has no noise floor of its own. Replicate a cell before reading
  a small difference.
