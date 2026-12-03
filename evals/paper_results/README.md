# paper_results: the published numbers

The evaluation numbers of the paper for Nucleo post-CASP and the Nucleo CASP fleet (with its five members) on the 60
targets of the evaluation set. Every table, README table and `report/index.html` in `evals/` that shows a published
number reads these files, and `python -m evals summary --check` recomputes the summaries from the per-target and
per-structure rows. `SHA256SUMS` lists every file; `lib/baseline.py` checks it on every read.

| File | Rows | Content |
|---|---|---|
| `targets.tsv` | 60 | `target`, `paper_name`, `cell` (`eval_internal` 33, `eval_external` 27), `group` (natural 35, synthetic 25), `origin` (natural 35, selected 12, designed 13), `basis`, `input_form` (`complex`, or `monomer` for the four targets deposited as two crystallographic copies), `deposit` |
| `models.tsv` | 2 | the two systems: name, kind, fleet members, weights (paths under `release_data/checkpoints/`), templates, the structures per target and the ship rule, the calibration budget |
| `per_target.tsv` | 120 | per system and target: `n_structures`, best-of-5 `best5_tm`, `best5_lddt`, `best5_gdtts`, the lowest `best5_rmsd`, `top1_tm`, `best5_tm_raw` (before relax), `mean_plddt`, `n_relax_fallback`; four decimals |
| `structures.tsv` | 9,000 | every structure the paper used: `structure_id` (opaque), `model`, `target`, `member` (PDB-1 ... Distilled-3 for the fleet), `seed`, `sample`, `selected` (one of the shipped five), `ship_rank`, `in_calibration` (seeds 101-103), the raw structure's `plddt`, `gpde`, `ptm`, `ptm_rna`, and `raw_*` / `relaxed_*` TM-score, lDDT, GDT-TS and RMSD, `relax_status`, `n_ref_res` |
| `summary.tsv` | 215 | the summaries: `analysis` (`accuracy`, `confidence`, `fleet_calibration`, `agentic`), `model`, `group` (`all`, `natural`, `synthetic`), `quantity`, `n` (structures or targets), `n_targets`, `value`, `lo`, `hi` (95% interval), `better` / `worse` (paired rows), `interval` (how the interval was drawn) |

## How the numbers were made

- **Structures:** Nucleo post-CASP, seeds 101-115 x 5 samples = 75 per target; the Nucleo CASP fleet, 5 members x
  seeds 101-103 x 5 samples = 75 per target. The ship rule ranks by the raw pLDDT: post-CASP ships its five with the
  highest pLDDT, the fleet each member's top structure, then the five with the highest pLDDT.
- **Relax and scoring:** OpenMM relaxes every structure; TM-score (US-align, C1', normalised by the reference), lDDT
  (OpenStructure 2.11.1, stereochemistry checks) and GDT-TS from `benchmark/scoring`, all-atom RMSD after a Kabsch
  superposition. Per target, each metric is the best of the five shipped structures.
- **Accuracy summaries:** the mean over targets with a 95% percentile bootstrap over targets (values sorted, 10,000
  resamples, seed 0); paired differences post-CASP minus fleet, with better / worse target counts (for RMSD lower is
  better).
- **Confidence summaries:** Spearman correlation over structures (confidence of the raw structure, accuracy of the
  relaxed one), with a bootstrap that resamples targets with all their structures. Post-CASP: its 900 structures of
  seeds 101-103; the fleet: its 4,500, and each member's 900. The member differences use one joint target resample for
  all members.
- **Agentic summaries:** per Agentic Folding cell (`agentic/benchmark/results/`), the paired difference of best-of-5
  TM-score and lDDT, the agent minus the fleet row the cell was scored against, with the same target bootstrap;
  `summary --check` recomputes them from the cells' per-target tables.
- **Per-residue rows** (quantities marked "residue") come from per-residue pLDDT and lDDT, which these tables do not
  hold: `summary --check` lists them as not recomputable.
- **Two analyses, two input precisions:** `confidence` and `fleet_calibration` compute some PDB-2 quantities twice, from
  inputs rounded differently; the two agree to five decimals.
