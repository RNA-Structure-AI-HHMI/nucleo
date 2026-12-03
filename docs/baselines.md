# Baselines

The paper compares Nucleo with stock Protenix and AlphaFold 3. Neither runs from this repository.

- **Protenix.** Upstream Protenix, code v1.0.5, with its v1.0.0 weights (`protenix_base_20250630_v1.0.0`, training
  cutoff 30 June 2025), at its default settings and with RNA alignments from its own nhmmer search. A second Protenix
  run with our rMSA alignments gives the comparison at shared alignments. Nucleo starts from the same v1.0.0 weights
  (`docs/checkpoints.md`).
- **AlphaFold 3.** Code version 3.0.1 with the released model parameters, the standard setup of its public code,
  default settings and its own MSA pipeline.

Each baseline ran 15 seeds of 5 samples per target, and we scored its five structures with the highest pLDDT, as for
Nucleo post-CASP. This repository ships no baseline predictions or scores: `evals/paper_results/` holds the rows of
Nucleo post-CASP and the Nucleo CASP fleet. To score structures from another model against the shipped references, use
the scorer in `benchmark/scoring` (`docs/evaluation.md`).
