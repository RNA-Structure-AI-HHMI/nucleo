# calibration: confidence against accuracy

Does a card's confidence track the accuracy of its own structures? Calibration runs no model and no relax: it reads
the scored structures of the card's two structure-eval runs (`structure_internal`, `structure_external`), each
aggregated with integrity ok under the protocol's current eval sha.

## Method

- **Structures:** a checkpoint contributes its seeds 101-103 (15 structures per target); a fleet all 75 per target,
  and each member its 15 as an arm of its own. Confidence comes from the raw structure (pLDDT, pTM, RNA pTM, gPDE),
  accuracy from the relaxed one (TM-score, lDDT).
- **Statistics** (`../lib/summary.py` `confidence_arm`, the code that recomputes the published numbers): per arm, the
  Spearman correlation over structures pooled across targets, of RNA pTM, pTM and pLDDT against TM-score and of pLDDT
  against lDDT; its length-partialled form (ranks residualised on the rank of the reference's residue count); the
  median within-target Spearman; and the mean biases RNA pTM - TM-score and pLDDT/100 - lDDT. Pooled and mean rows
  carry a 95% interval that resamples targets with all their structures (10,000 resamples, seed 0).
- **RNA pTM** (`rna_ptm.py`): pTM over the RNA tokens only, read from each structure's confidence JSON. An arm with RNA
  pTM on some structures only is refused.
- **n:** every row carries its structure and target counts. A fresh run covers the targets whose references resolve:
  32 (27 external, 5 internal) without a private reference folder. `compare` recomputes the published structures of
  the same system on exactly those targets and sets the two side by side, labelled "fresh calibration, n = 32 (27
  external, 5 internal), not the paper's 60". For mol9, mol13 and mol14 it reads the published structures rescored
  against the shipped references (`../compare_baseline/`; the `rescored` column names them), which were rebuilt from
  the released PDB entries.

## Published numbers

The paper's calibration covers the 60 targets (`../paper_results/summary.tsv`, analyses `confidence` and
`fleet_calibration`, with the fleet's per-member rows):

<!-- CONFIDENCE:BEGIN -->
| Confidence vs accuracy | Nucleo post-CASP | Nucleo CASP fleet |
|---|---|---|
| RNA pTM vs TM-score | 0.811 [0.688, 0.879] | 0.545 [0.412, 0.630] |
| pTM (all chains) vs TM-score | 0.547 [0.316, 0.706] | 0.498 [0.409, 0.560] |
| pLDDT vs lDDT | 0.449 [0.228, 0.625] | 0.516 [0.371, 0.630] |
<!-- CONFIDENCE:END -->

`python -m evals summary --check` recomputes them from `../paper_results/structures.tsv`.
