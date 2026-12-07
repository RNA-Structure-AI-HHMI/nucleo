# 03: Output files and picking the best predictions

Keep the 5 most confident predictions while predicting:

```bash
python runner/predict_rna.py ... --ranking.top_n 5 --ranking.rank_by plddt
```

They land in `{dump_dir}/{name}/top_5_by_plddt/`, ranked, with a `manifest.tsv`.

## Where things land

`--dump_dir <path>` sets the output directory (created if missing). `run_tutorial.sh` uses
`tutorial/outputs/<archetype>/<variant>/`, which git ignores.

```
{dump_dir}/
  {name}/                                     # "name" from the input JSON
    seed_{S}/predictions/
      {name}_seed_{S}_sample_{R}.cif          # the structure (also .pdb)
      {name}_seed_{S}_summary_confidence_sample_{R}.json
    top_{N}_by_{rank_by}/                     # only with --ranking.top_n > 0
      rank_01_cif.cif  rank_01_pdb.pdb  rank_01_summary.json   # absolute symlinks
      ...
      manifest.tsv                            # rank, seed, sample_idx, <rank_by>, cif, pdb, summary
  ERR/                                        # per-sample error logs
```

**The sample number `R` is not a quality order.** Samples are numbered by `ranking_score` (`R = 0` is the highest),
which carries a -100 penalty for any inter-chain clash and is not the evaluated ranker. Pick from `top_N_by_plddt/`
instead.

## The confidence JSON

```json
{
  "plddt": 81.43,            // 0-100, higher = more confident
  "gpde": 0.642,             // predicted distance error, lower = more confident
  "ptm": 0.532, "ptm_rna": 0.568, "iptm": 0.401,
  "chain_plddt": [0.821, 0.807],   // per chain, 0-1 (not 0-100 like plddt)
  "chain_gpde": [0.6, 0.7], "chain_ptm": [...], "chain_iptm": [...],
  "chain_pair_plddt": [[...]],     // 0-1, as chain_plddt
  "chain_pair_gpde": [[...]], "chain_pair_iptm": [[...]], "chain_pair_iptm_global": [[...]],
  "has_clash": false,
  "disorder": 0.03,          // fraction of tokens with low pLDDT
  "ranking_score": 0.621,
  "num_recycles": 10         // 10 for every released checkpoint
}
```

Two quick sanity checks:
- `plddt` is a number, not NaN. A NaN run still writes valid-looking files, with `has_clash: false`.
- `num_recycles` is 10.

## Which score to rank by

- **pLDDT: use this one.** It is the ranker of both evaluated protocols: Nucleo post-CASP keeps the top 5 by pLDDT of
  its 75 structures, and the Nucleo CASP fleet keeps each checkpoint's structure with the highest pLDDT, five per
  target.
- **GPDE:** a reasonable second opinion within one checkpoint.
- **pTM / ipTM / ranking_score: do not rank by these across checkpoints.** Their scale differs between checkpoints,
  so a pooled sort keeps picking one checkpoint; `ranking_score` also carries the -100 clash penalty.
- **ptm_rna:** pTM over the RNA tokens only, with the RNA d0 of the benchmark TM. Use it, not `ptm`, to judge how good
  a prediction is and to compare predictions across targets or inputs of one checkpoint: on Nucleo post-CASP it tracks
  TM-score much better than `ptm`, most on complexes (the model card's confidence table). Within one target's samples
  it ranks no better than pLDDT, so keep pLDDT for the top 5 (`--ranking.rank_by` has no `ptm_rna` option).

Confidence picks a good structure only weakly: drawing more samples raises the best one much more than it raises the
one confidence picks. Keep several picks (top 5), not one.

## Ranking flags

| Flag | Default | Values |
|---|---|---|
| `--ranking.top_n` | 0 (off) | any positive integer |
| `--ranking.rank_by` | `plddt` | `plddt`, `gpde`, `ptm`, `ranking_score`, `random` |
| `--ranking.random_seed` | 101 | used only by `random` |

Sort direction is built in: `gpde` ascending, the rest descending. `random` is reproducible for a given seed: a
floor for ablations.

## Re-rank without predicting again

```bash
python runner/rank_predictions.py --dump_dir tutorial/outputs/01_monomer_9OBM/msa_on_tpl_off --top_n 3 --rank_by gpde
```

This re-ranks the chapter 01 run. Writes `top_3_by_gpde/` next to the existing directory; nothing is overwritten. `--sample_name <name>` limits it to
one target. From Python:

```python
from runner.rank_predictions import rank_and_symlink
rank_and_symlink(dump_dir="tutorial/outputs/01_monomer_9OBM/msa_on_tpl_off", sample_name="9OBM", top_n=5, rank_by="plddt")
```

Returns the manifest path, or `None` when the target has no predictions.

## Score against the ground truth

```bash
cd benchmark && python -m scoring.score pair --model <pred.cif> --reference ../tutorial/examples/01_monomer_9OBM/groundtruth.cif
```

`benchmark/scoring` is the CASP16-validated scorer (TM-score, OpenStructure stereochecked lDDT, GDT-TS, RMSD).
