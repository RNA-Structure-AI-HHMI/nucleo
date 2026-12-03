# Per-category view

The published structure results of Nucleo post-CASP and the Nucleo CASP fleet on the 60 targets, by the origin of
the RNA: natural (35), selected in vitro (12) and designed (13). Internal and external targets are read together.
Report only, from `evals/paper_results/per_target.tsv`; no GPU.

- Categories: `target_origin.tsv` (cell, target, deposit, basis, origin). `basis` refines the origin: natural
  organism or viral, in vitro selected, designed.
- Each value is the mean over the category's targets of the best of the five shipped structures, with a 95%
  target-bootstrap interval (10,000 resamples, seed 0). The difference is post-CASP minus the fleet, paired by target;
  "better / worse" counts targets, and for RMSD lower is better.
- Categories are small (12 and 13 targets for selected and designed): read a difference against its interval.

Rebuild: `python -m evals.categories.build` (writes `categories.tsv` and the table below).

<!-- CATEGORIES:BEGIN -->
| Metric | Category | n | Nucleo post-CASP | Nucleo CASP fleet | Post-CASP minus fleet | Better / worse |
|---|---|---|---|---|---|---|
| best5_tm | natural | 35 | 0.724 [0.667, 0.777] | 0.684 [0.619, 0.747] | +0.040 [+0.005, +0.079] | 19 / 16 |
| best5_tm | selected | 12 | 0.485 [0.407, 0.563] | 0.419 [0.380, 0.452] | +0.066 [+0.010, +0.133] | 8 / 4 |
| best5_tm | designed | 13 | 0.468 [0.365, 0.577] | 0.503 [0.409, 0.600] | -0.034 [-0.095, +0.020] | 5 / 8 |
| best5_lddt | natural | 35 | 0.763 [0.739, 0.787] | 0.744 [0.717, 0.771] | +0.019 [+0.007, +0.032] | 23 / 12 |
| best5_lddt | selected | 12 | 0.700 [0.609, 0.779] | 0.690 [0.635, 0.742] | +0.009 [-0.039, +0.057] | 5 / 5 |
| best5_lddt | designed | 13 | 0.669 [0.608, 0.733] | 0.667 [0.603, 0.734] | +0.002 [-0.023, +0.030] | 6 / 7 |
| best5_gdtts | natural | 35 | 0.618 [0.564, 0.672] | 0.584 [0.520, 0.644] | +0.034 [+0.007, +0.065] | 22 / 12 |
| best5_gdtts | selected | 12 | 0.701 [0.570, 0.817] | 0.658 [0.558, 0.753] | +0.043 [-0.021, +0.109] | 7 / 4 |
| best5_gdtts | designed | 13 | 0.468 [0.357, 0.577] | 0.484 [0.380, 0.590] | -0.016 [-0.062, +0.027] | 4 / 9 |
| best5_rmsd | natural | 35 | 7.89 [5.80, 10.17] | 8.79 [6.49, 11.25] | -0.90 [-2.69, +0.46] | 17 / 18 |
| best5_rmsd | selected | 12 | 6.40 [2.90, 10.77] | 6.21 [3.69, 9.46] | +0.19 [-1.66, +2.53] | 7 / 5 |
| best5_rmsd | designed | 13 | 13.63 [7.03, 21.43] | 8.81 [6.27, 11.59] | +4.82 [-0.63, +11.61] | 4 / 9 |
<!-- CATEGORIES:END -->
