# compare_baseline: the comparison rows of mol9, mol13 and mol14

`python -m evals compare` sets a fresh run beside the published rows of the same system, target by target. The
references of mol9, mol13 and mol14 that this repository ships (`benchmark/data/gt/internal/`) were rebuilt from the
released PDB entries, and scores against them differ slightly from the published ones. So `compare` reads these three
targets from this folder: the published structures of both systems, rescored against the shipped references with the
same scorer. For the other targets, `compare` reads the published rows from `paper_results/`. `paper_results/` stays
as published: `summary`, `render`, the README tables and the report read only it.

| File | Rows | Content |
|---|---|---|
| `structures.tsv` | 450 | the rows of `paper_results/structures.tsv` for the three targets (75 per system and target), with the `raw_*` and `relaxed_*` TM-score, lDDT, GDT-TS and RMSD of `benchmark/scoring` against the shipped reference; every other column as published |
| `per_target.tsv` | 6 | the rows of `paper_results/per_target.tsv` for the three targets, with `best5_*`, `top1_tm` and `best5_tm_raw` recomputed from `structures.tsv` on the published shipped five (`selected`); `n_structures`, `mean_plddt` and `n_relax_fallback` as published |
| `SHA256SUMS` | 2 | `lib/baseline.py` checks it on every read |

Version 1. `compare.tsv` names the targets it read from here (`rescored`).
