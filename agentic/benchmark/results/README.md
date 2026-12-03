# Agentic Folding benchmark cells

Per-target scores of Agentic Folding (the predict-and-select skill driving the Nucleo CASP fleet) on the 60
evaluation targets, one folder per cell, `<agent>_<effort>/`:

| cell | agent CLI | model | effort |
|---|---|---|---|
| `claude_low`, `claude_medium`, `claude_high`, `claude_xhigh` | Claude Code | Opus 5.5 (Opus 5 serves the requests Opus 5.5 declines) | low, medium, high, xhigh |
| `codex_low`, `codex_medium`, `codex_high`, `codex_xhigh` | Codex CLI | Sol 6.1 | low, medium, high, xhigh |

Each folder holds two tables, in the columns `harness/score.py summary` and `harness/usage.py` write:

- `summary.tsv`, per target: `eval` (the evaluation cell, internal or external), `run` (the scored run, `rep1` or the
  retry `rep2`), `src` (`expert`, `base` or `fleet`: the bundle that was scored), `agent_tm` and `agent_lddt`
  (best of the five shipped models), `fleet_tm` and `fleet_lddt` (the Nucleo CASP fleet without an agent on the same
  target, the row each cell was scored against).
- `usage.tsv`, per target, of the same run: `cost_usd` (API-equivalent cost at list prices), `fallback_cost_usd` (the
  part served by Opus 5), `tok_output` (agent output tokens), `gpu_h` (scheduler run time of the run's GPU jobs, one GPU
  each) and `gpu_h100eq_h` (the same in H100 equivalents: A100 time / 1.12, H200 time / 1.00).

Target names are the paper's evaluation targets. No input, prediction or reference structure of an unreleased target
ships here.

## How a target is scored

Each cell is one run per target, with one retry from scratch for a run that shipped no EXPERT bundle. The scored run
is the latest with a full EXPERT bundle, else the latest with a full BASE bundle; a target with neither is scored by
the fleet's prediction (`src` `fleet`). TM-score and lDDT come from `benchmark/scoring` (TM-score: US-align, C1',
reference-normalised; lDDT: OpenStructure with stereochemistry checks), best of five per target, averaged over
targets. The Codex cells' fleet-scored targets are service refusals on viral targets and runs whose gates closed.

## Means over the 60 targets

| cell | best-of-5 TM | best-of-5 lDDT | agent - fleet TM [95% CI] | agent - fleet lDDT [95% CI] | runs scored by BASE / fleet | cost per target (USD) |
|---|---|---|---|---|---|---|
| fleet, no agent | 0.597 | 0.717 | | | | |
| `claude_low` | 0.609 | 0.722 | +0.012 [-0.008, +0.035] | +0.005 [-0.004, +0.014] | 0 / 0 | 2.34 |
| `claude_medium` | 0.615 | 0.724 | +0.018 [-0.005, +0.045] | +0.007 [-0.004, +0.018] | 0 / 0 | 9.67 |
| `claude_high` | 0.614 | 0.724 | +0.017 [-0.005, +0.044] | +0.007 [-0.003, +0.017] | 1 / 0 | 11.01 |
| `claude_xhigh` | 0.623 | 0.728 | +0.026 [+0.004, +0.052] | +0.010 [+0.001, +0.021] | 0 / 0 | 19.59 |
| `codex_low` | 0.605 | 0.721 | +0.008 [-0.011, +0.032] | +0.004 [-0.003, +0.011] | 0 / 5 | 3.22 |
| `codex_medium` | 0.616 | 0.728 | +0.020 [-0.002, +0.044] | +0.010 [+0.000, +0.021] | 0 / 3 | 3.21 |
| `codex_high` | 0.616 | 0.728 | +0.019 [-0.002, +0.043] | +0.011 [+0.001, +0.022] | 0 / 4 | 3.88 |
| `codex_xhigh` | 0.623 | 0.729 | +0.026 [+0.005, +0.051] | +0.012 [+0.001, +0.023] | 0 / 2 | 4.21 |

Intervals: 95% percentile bootstrap over targets (10,000 resamples, seed 0). Cost per target is the mean over the
targets the agent shipped; fleet-scored targets are left out of it. The fleet row and every difference pair each cell
with the fleet row it was scored against. The paper's headline comparison pairs `claude_xhigh` with the fleet
predictions of the evaluation suite (`evals/paper_results/`) instead, which gives +0.031 TM [+0.008, +0.058].

The figures `../effort_study/effort_study.png` (all 60 targets) and `../effort_study/effort_study_shipped.png` (the
53 targets every cell's agent shipped) plot these means against effort, cost, output tokens and GPU-hours;
`../effort_study/plot_effort_study.py` regenerates both from the tables here.

## Workflow version

All eight cells ran the predict-and-select skill on the Nucleo CASP fleet in benchmark mode on staged inputs (input
JSON, one rMSA per RNA chain, JohnTBM and MMseqs template candidates, a one-line description and a template cutoff per
target), unattended. `../README.md` lists where reproduction mode differs from what the agents could do ("Two
modes").

Two runs of the same cell differ: one run per target has no noise floor of its own, and the gaps between neighbouring
effort levels (0.001 to 0.009 TM) are within run-to-run variation. Replicate a cell before reading a small
difference.
